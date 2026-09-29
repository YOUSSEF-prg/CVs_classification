"""
=====================================================================

"""

import re
import string
import os
import io

import joblib
import nltk
from nltk.corpus import stopwords
import numpy as np

from pypdf import PdfReader

import ocr_utils

# ---------------------------------------------------------------------
# Chemins des artefacts du modèle (identiques à train_offline.py)
# ---------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "CV_Dataset")
MODEL_PATH = os.path.join(BASE_DIR, "ocp_model.joblib")
VECTORIZER_PATH = os.path.join(BASE_DIR, "ocp_vectorizer.joblib")
CLASSES_PATH = os.path.join(BASE_DIR, "ocp_classes.joblib")


# ---------------------------------------------------------------------
# Stopwords français
# ---------------------------------------------------------------------
def _load_stopwords():
    try:
        return set(stopwords.words("french"))
    except LookupError:
        nltk.download("stopwords")
        return set(stopwords.words("french"))


STOP_WORDS_FR = _load_stopwords()


def clean_text(text: str) -> str:
    """Nettoyage 'sac de mots' pour TF-IDF — identique à main.py."""
    text = text.lower()
    text = re.sub(r"\n", " ", text)
    text = re.sub(r"[0-9]+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    words = [w for w in text.split() if w not in STOP_WORDS_FR]
    return " ".join(words)


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extrait le texte brut d'un CV au format PDF (upload web).
    Essaie d'abord pypdf (rapide, fonctionne sur les PDF "texte").
    Si aucun texte n'est trouvé (PDF scanné = image), bascule sur l'OCR.
    """
    reader = PdfReader(io.BytesIO(file_bytes))
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    if not text.strip():
        ok, msgs = ocr_utils.is_ready()
        if not ok:
            print("[OCR] Binaires manquants:", msgs)
            return ""
        text = ocr_utils.ocr_text_from_pdf_bytes(file_bytes)

    return text


def load_saved_pipeline():
    """Charge le modèle, le vectoriseur et les classes depuis le disque.
    Toujours relu à chaque appel (pas de cache) pour refléter le modèle
    le plus récent produit par train_offline.py."""
    if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH) and os.path.exists(CLASSES_PATH):
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)
        classes = joblib.load(CLASSES_PATH)
        return {"model": model, "vectorizer": vectorizer, "classes": classes}
    return None


def predict_job(text: str, vectorizer, model, top_n: int = 3):
    """Nettoie, vectorise et prédit le poste le plus adapté — identique à main.py."""
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])

    proba = model.predict_proba(vec)[0]
    classes = model.classes_
    order = np.argsort(proba)[::-1]

    top_results = [(classes[i], float(proba[i])) for i in order[:top_n]]
    best_job, best_score = top_results[0]
    return best_job, best_score, top_results


def predict_proba_all(text: str, vectorizer, model) -> dict:
    """Retourne le score de confiance sur TOUS les postes (pas seulement le
    top_n), sous forme de dict {poste: score}. Nécessaire pour l'algorithme
    d'affectation optimale qui doit comparer chaque candidat à chaque poste."""
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    proba = model.predict_proba(vec)[0]
    classes = model.classes_
    return {classes[i]: float(proba[i]) for i in range(len(classes))}


def find_sample_pdf(dataset_path: str = DATASET_PATH):
    """Retourne le chemin du premier PDF trouvé dans le dataset (pour le
    bouton 'Tester avec un CV exemple')."""
    if not os.path.isdir(dataset_path):
        return None
    for root, _dirs, files in os.walk(dataset_path):
        for f in files:
            if f.lower().endswith(".pdf"):
                return os.path.join(root, f)
    return None
