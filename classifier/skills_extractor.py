"""
=====================================================================
 skills_extractor.py
 Extraction de compétences par mots-clés (dictionnaire par domaine).
 Complète la classification par métier en détaillant les compétences
 détectées dans chaque CV.
=====================================================================
"""

import re
import unicodedata

SKILLS_DB = {
    "Data / IA": [
        "python", "machine learning", "deep learning", "tensorflow", "pytorch",
        "scikit-learn", "pandas", "numpy", "nlp", "traitement du langage naturel",
        "computer vision", "data science", "statistiques", "power bi", "tableau",
        "sql", "big data", "spark",
    ],
    "Développement": [
        "java", "javascript", "typescript", "c++", "c#", "php", "html", "css",
        "react", "angular", "vue.js", "django", "flask", "spring", "git",
        "docker", "kubernetes", "api rest", "microservices",
    ],
    "Réseaux / Systèmes": [
        "linux", "windows server", "cisco", "réseaux", "sécurité informatique",
        "firewall", "vpn", "cloud", "aws", "azure", "gcp", "administration systeme",
    ],
    "Gestion de projet": [
        "gestion de projet", "scrum", "agile", "kanban", "pmp", "prince2",
        "cahier des charges", "planification",
    ],
    "Finance / Comptabilité": [
        "comptabilité", "finance", "audit", "fiscalité", "sage",
        "controle de gestion", "sap", "ifrs", "trésorerie",
    ],
    "RH": [
        "recrutement", "gestion des talents", "paie", "sirh", "droit du travail",
        "formation", "gpec",
    ],
    "Génie industriel / Process": [
        "lean manufacturing", "six sigma", "amdec", "gestion de production",
        "maintenance industrielle", "hse", "qhse", "supply chain", "logistique",
    ],
    "Langues": [
        "anglais", "français", "arabe", "espagnol", "allemand",
    ],
}


def _normalize(text: str) -> str:
    text = text.lower()
    text = "".join(
        c for c in unicodedata.normalize("NFD", text)
        if unicodedata.category(c) != "Mn"
    )
    return text


def extract_skills(raw_text: str, skills_db: dict = SKILLS_DB) -> dict:
    """Retourne {categorie: [competences_detectees]} pour un texte de CV."""
    normalized = _normalize(raw_text)
    found = {}

    for category, skills in skills_db.items():
        matched = []
        for skill in skills:
            pattern = r"\b" + re.escape(_normalize(skill)) + r"\b"
            if re.search(pattern, normalized):
                matched.append(skill)
        if matched:
            found[category] = matched

    return found


def flatten_skills(skills_dict: dict) -> list:
    flat = []
    for skills in skills_dict.values():
        flat.extend(skills)
    return flat
