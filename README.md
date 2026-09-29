# OCP — Assistant d'Affectation des Stagiaires (version Django déployable)

Version finale déployable de l'application, en Django + templates HTML/CSS


## Architecture

```
manage.py
ocr_utils.py            <- OCR (Tesseract + Poppler), inchangé
train_offline.py        <- Script CLI d'entraînement, inchangé
ml_utils.py              <- Logique de classification 

ocp_site/                <- Configuration du projet Django
    settings.py
    urls.py

classifier/               <- L'application web
    views.py               <- Upload, classification, compétences, affectation optimale, export CSV
    forms.py               <- Formulaire d'upload multi-fichiers
    urls.py
    skills_extractor.py    <- Extraction de compétences par dictionnaire métier
    assignment.py           <- Affectation optimale multi-candidats (algorithme hongrois)
    templates/classifier/
        base.html          <- Navbar + logo OCP + footer
        index.html          <- Page principale (statut, upload, résultats, affectation)

static/classifier/
    css/style.css          <- Charte graphique OCP (vert institutionnel)
    img/ocp_logo.png       <- Logo officiel fourni

CV_Dataset/                <- Vos CV d'entraînement (1 sous-dossier par métier)
requirements.txt
```

## Installation locale

```bash
pip install -r requirements.txt
python manage.py migrate
```

## Entraîner le modèle (inchangé)

Placez vos CV dans `CV_Dataset/<metier>/*.pdf`, puis :

```bash
python train_offline.py
```

Ceci génère `ocp_model.joblib`, `ocp_vectorizer.joblib`, `ocp_classes.joblib`
à la racine du projet — exactement comme avec la version Streamlit.

## Lancer en local (développement)

```bash
python manage.py runserver
```

Ouvrez http://127.0.0.1:8000/

## Déploiement en production

Cette version est prête pour un déploiement réel (contrairement à Streamlit,
qui n'est pas fait pour ça) :

1. **Variables d'environnement à définir en production** :
   ```bash
   export DJANGO_SECRET_KEY="une-vraie-cle-secrete-generee"
   export DJANGO_DEBUG=False
   export DJANGO_ALLOWED_HOSTS="votre-domaine.com"
   ```
   Générer une clé secrète :
   ```bash
   python -c "from django.core.management.utils import get_random_secret_key; print(get_random_secret_key())"
   ```

2. **Collecter les fichiers statiques** (logo, CSS) — servis efficacement par
   Whitenoise, déjà configuré :
   ```bash
   python manage.py collectstatic --noinput
   ```

3. **Appliquer les migrations** (nécessaire pour les sessions, utilisées pour
   le bouton d'export CSV) :
   ```bash
   python manage.py migrate
   ```

4. **Lancer avec un vrai serveur WSGI** (jamais `runserver` en production) :
   ```bash
   gunicorn ocp_site.wsgi:application --bind 0.0.0.0:8000
   ```
   Placez idéalement Gunicorn derrière un reverse proxy (Nginx/Apache) pour
   le HTTPS et la mise en cache.

5. **Le modèle entraîné** (`*.joblib`) doit être présent sur le serveur de
   production — soit en relançant `train_offline.py` sur le serveur, soit en
   copiant les fichiers `.joblib` générés en local.

## Fonctionnalités incluses dans cette version

1. **Classification automatique des CV** par poste (TF-IDF + régression logistique) — inchangée.
2. **Extraction de compétences** (`skills_extractor.py`) : détecte, pour chaque CV, les
   compétences reconnues dans un dictionnaire organisé par domaine (Data/IA, Développement,
   Gestion de projet, RH, etc.), affichées sous forme de tags sur chaque carte de résultat.
3. **Proposition d'affectation optimale** (`assignment.py`) : après avoir classifié plusieurs
   CV, un panneau permet de définir le nombre de places disponibles par poste, puis calcule
   la répartition qui **maximise le score global de compatibilité** sur l'ensemble des
   candidats (algorithme hongrois, `scipy.optimize.linear_sum_assignment`) — contrairement à
   la classification individuelle qui affecte chaque CV à son meilleur score sans tenir
   compte des autres candidats ni des places disponibles. Les candidats en surnombre sont
   explicitement signalés comme non affectés.

**Volontairement non traité** (hors périmètre demandé) : analyse des lettres de motivation,
analyse de données structurées. Seuls les CV au format PDF sont pris en charge.

## Ce qui a changé par rapport à la version Django précédente

- Interface entièrement en HTML/CSS (templates Django), stylée d'après
  l'identité visuelle OCP (vert institutionnel, logo officiel).
- Le récapitulatif des affectations est stocké en session Django (au lieu
  du `session_state` Streamlit) pour permettre le téléchargement CSV.
- Les graphiques de confiance (matplotlib côté Streamlit) sont remplacés par
  de simples barres CSS — plus léger et plus rapide à afficher côté web,
  sans dépendance à matplotlib pour le rendu des pages.
- Aucune modification de `ocr_utils.py` ni de `train_offline.py` : la partie
  entraînement/OCR reste un script CLI indépendant, exactement comme avant.

## Limite connue à corriger vous-même si besoin

Le bouton "Tester avec un CV exemple" prend toujours le **premier** PDF
trouvé dans `CV_Dataset` (recherche alphabétique) — pas un CV aléatoire.
Adaptable facilement dans `ml_utils.find_sample_pdf()` si vous préférez un
tirage aléatoire.
