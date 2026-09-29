import argparse
import os
import io
import joblib
import re
import string
import json
import datetime
import nltk
from nltk.corpus import stopwords
import numpy as np
import pandas as pd
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

import ocr_utils

# Paths must match main.py
DATASET_PATH = "CV_Dataset"
MODEL_PATH = "ocp_model.joblib"
VECTORIZER_PATH = "ocp_vectorizer.joblib"
CLASSES_PATH = "ocp_classes.joblib"
DATA_CACHE_PATH = "dataset_texts.joblib"
STATUS_PATH = "train_status.json"
PROGRESS_UPDATE_INTERVAL = 20  # percentage points


def write_status(stage: str, details: str = None, current: int = None, total: int = None, finished: bool = False, error: str = None):
    status = {
        "timestamp": datetime.datetime.now().isoformat(),
        "stage": stage,
        "details": details,
        "current": current,
        "total": total,
        "percent": int((current / total) * 100) if current is not None and total not in (None, 0) else None,
        "finished": finished,
        "error": error,
    }
    try:
        with open(STATUS_PATH, "w", encoding="utf-8") as f:
            json.dump(status, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"[train_offline] Impossible d'écrire le statut : {e}")

    if error:
        print(f"[train_offline][ERREUR] {stage} - {details} - {error}")
    elif finished:
        print(f"[train_offline][TERMINE] {stage} - {details}")
    elif current is not None and total is not None:
        print(f"[train_offline][{stage}] {details} ({current}/{total}, {status['percent']}%)")
    else:
        print(f"[train_offline][{stage}] {details}")


def reset_status():
    write_status(stage="initialisation", details="Démarrage de l'entraînement", current=0, total=0, finished=False)


def count_pdf_files(dataset_path: str) -> int:
    count = 0
    for root, _dirs, files in os.walk(dataset_path):
        for file_name in files:
            if file_name.lower().endswith('.pdf'):
                count += 1
    return count

# ---------------------------------------------------------------------
# Preprocessing helpers (same logic as main.py)
# ---------------------------------------------------------------------

def load_stopwords():
    try:
        return set(stopwords.words("french"))
    except LookupError:
        nltk.download("stopwords")
        return set(stopwords.words("french"))

STOP_WORDS_FR = load_stopwords()


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\n", " ", text)
    text = re.sub(r"[0-9]+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    words = [w for w in text.split() if w not in STOP_WORDS_FR]
    return " ".join(words)


def extract_text_from_pdf_path(path: str) -> str:
    text = ""
    try:
        reader = PdfReader(path)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    except Exception as e:
        print(f"[train_offline] Erreur lecture PDF {path}: {e}")

    if not text.strip():
        ok, msgs = ocr_utils.is_ready()
        if not ok:
            print(f"[train_offline] OCR non prêt pour {path}: {msgs}")
            return ""
        text = ocr_utils.ocr_text_from_pdf_path(path)
    return text


def build_dataset(dataset_path: str, force_rebuild: bool = False) -> pd.DataFrame:
    if os.path.exists(DATA_CACHE_PATH) and not force_rebuild:
        write_status(stage="cache", details=f"Chargement du cache de données prétraitées depuis {DATA_CACHE_PATH}")
        return joblib.load(DATA_CACHE_PATH)

    total_pdfs = count_pdf_files(dataset_path)
    processed = 0
    last_reported = 0
    records = []

    write_status(stage="construction_dataset", details=f"Extraction du texte des PDF ({total_pdfs} fichiers)", current=0, total=total_pdfs)

    for job_name in os.listdir(dataset_path):
        job_folder = os.path.join(dataset_path, job_name)
        if not os.path.isdir(job_folder):
            continue

        for root, _dirs, files in os.walk(job_folder):
            for file_name in files:
                if not file_name.lower().endswith('.pdf'):
                    continue

                pdf_path = os.path.join(root, file_name)
                text = extract_text_from_pdf_path(pdf_path)
                records.append({"filename": file_name, "job": job_name, "text": text})
                processed += 1

                if total_pdfs > 0 and processed - last_reported >= max(1, total_pdfs // PROGRESS_UPDATE_INTERVAL):
                    last_reported = processed
                    write_status(stage="construction_dataset", details="Extraction en cours", current=processed, total=total_pdfs)

    df = pd.DataFrame(records)
    joblib.dump(df, DATA_CACHE_PATH)
    write_status(stage="cache", details=f"Cache de données enregistré dans {DATA_CACHE_PATH}", current=total_pdfs, total=total_pdfs)
    return df


def train_and_save(dataset_path: str, force_rebuild: bool = False):
    reset_status()
    write_status(stage="début", details="Construction du dataset prétraité")

    df = build_dataset(dataset_path, force_rebuild=force_rebuild)
    write_status(stage="dataset", details="Dataset chargé", current=len(df), total=len(df))
    print("Enregistrements trouvés:", len(df))

    df["clean_text"] = df["text"].fillna("").apply(clean_text)
    df = df[df["clean_text"].str.strip() != ""]
    write_status(stage="nettoyage", details="Nettoyage du texte terminé", current=len(df), total=len(df))
    print("Enregistrements après nettoyage:", len(df))

    counts = df["job"].value_counts()
    valid_jobs = counts[counts >= 2].index
    df = df[df["job"].isin(valid_jobs)]
    write_status(stage="filtrage", details=f"Métiers valides ({len(valid_jobs)})", current=len(df), total=len(df))
    print("Métiers valides (>= 2 CV):", list(valid_jobs))

    if df.empty or df["job"].nunique() < 2:
        msg = "Dataset insuffisant pour l'entraînement. Vérifiez que chaque poste a au moins 2 CV lisibles."
        write_status(stage="erreur", details=msg, error=msg)
        print(msg)
        return

    X = df["clean_text"]
    y = df["job"]

    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    write_status(stage="split", details="Données de train/test créées", current=len(X_train), total=len(X))

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)
    write_status(stage="vectorisation", details="Entraînement du vectoriseur TF-IDF")
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    write_status(stage="entrainement", details="Entraînement du modèle")
    model.fit(X_train_tfidf, y_train)

    y_pred = model.predict(X_test_tfidf)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=model.classes_)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    joblib.dump(model.classes_, CLASSES_PATH)
    write_status(stage="sauvegarde", details="Modèle et artefacts sauvegardés", current=1, total=1, finished=True)

    print("Entraînement terminé. Modèle sauvegardé :")
    print(" -", MODEL_PATH)
    print(" -", VECTORIZER_PATH)
    print(" -", CLASSES_PATH)
    print("Rapport d'évaluation :")
    print(pd.DataFrame(report).transpose())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Prétraitement et entraînement hors-ligne du modèle CV.")
    parser.add_argument('--force-rebuild', action='store_true', help='Recrée le cache de texte PDF avant l entraînement.')
    parser.add_argument('--status-only', action='store_true', help='Affiche l état actuel du training dans train_status.json')
    args = parser.parse_args()

    if args.status_only:
        if os.path.exists(STATUS_PATH):
            with open(STATUS_PATH, 'r', encoding='utf-8') as f:
                print(f.read())
        else:
            print('{"stage": "inconnu", "details": "Aucun statut disponible."}')
        exit(0)

    if not os.path.isdir(DATASET_PATH):
        print(f"Dataset folder '{DATASET_PATH}' not found. Place your CV PDFs under this folder (subfolders by job).")
    else:
        train_and_save(DATASET_PATH, force_rebuild=args.force_rebuild)
