# AI Assistant for Intern CV Screening and Assignment (OCP Group)

Built during my Data Science / AI internship at OCP Group (May–Aug. 2026) for the HR team. The application:

1. **reads CVs** in PDF format, including scanned ones (OCR),
2. **classifies each candidate** into one of 13 target roles, with a confidence score,
3. **extracts skills** from each CV,
4. **proposes an optimal assignment** of all candidates to roles under capacity constraints.

It started as a Streamlit prototype and was rebuilt as a deployable Django application, with changes based on feedback from HR users.

> No CVs or personal data are included in this repository. `CV_Dataset/` is empty and must be filled locally.

## Method

| Step | Approach |
|---|---|
| Text extraction | `pypdf`. If a PDF has no text layer, it is OCR'd with Tesseract + Poppler (`ocr_utils.py`) |
| Preprocessing | Lower-casing, French stop-word removal (NLTK) |
| Classification | TF-IDF (unigrams + bigrams, 5,000 features) + class-balanced logistic regression, stratified 80/20 train/test split (`train_offline.py`) |
| Confidence | Class probabilities over all 13 roles, top-3 shown for each CV |
| Skills | Dictionary-based extraction by domain: Data/AI, software development, project management, HR, etc. (`classifier/skills_extractor.py`) |
| Assignment | Hungarian algorithm (`scipy.optimize.linear_sum_assignment`) that maximises total compatibility given the number of open positions per role. Candidates left without a position are flagged (`classifier/assignment.py`) |

Classification on its own sends each CV to its best-scoring role without looking at other candidates or at capacity. The assignment step solves the problem for all candidates at once.

## Architecture

```
manage.py
ocr_utils.py             OCR (Tesseract + Poppler)
train_offline.py         offline training script (CLI)
ml_utils.py              classification logic
ocp_site/                Django project settings
classifier/
  views.py               upload, classification, skills, optimal assignment, CSV export
  forms.py               multi-file upload form
  skills_extractor.py    skill extraction
  assignment.py          optimal multi-candidate assignment
  templates/classifier/  HTML templates
static/classifier/       CSS and images
CV_Dataset/              training CVs, one subfolder per role (not committed)
```

## Run locally

Requirements: Python 3.10+, [Tesseract](https://github.com/tesseract-ocr/tesseract) and Poppler installed on your system.

```bash
pip install -r requirements.txt
python manage.py migrate

# Train: put CVs in CV_Dataset/<role>/*.pdf
python train_offline.py      # writes ocp_model.joblib, ocp_vectorizer.joblib, ocp_classes.joblib

python manage.py runserver   # http://127.0.0.1:8000/
```

Debug mode is off by default. For local development, set `DJANGO_DEBUG=True` first (`export DJANGO_DEBUG=True` on Linux/macOS, `set DJANGO_DEBUG=True` on Windows).

## Deploy

```bash
export DJANGO_SECRET_KEY="<generated-secret>"      # python -c "from django.core.management.utils import get_random_secret_key; print(get_random_secret_key())"
export DJANGO_ALLOWED_HOSTS="your-domain.com"
python manage.py collectstatic --noinput            # static files served by WhiteNoise
python manage.py migrate
gunicorn ocp_site.wsgi:application --bind 0.0.0.0:8000
```

Put Gunicorn behind a reverse proxy (Nginx) for HTTPS. The trained `*.joblib` files must be on the server.

## Scope and known limitations

- Only CVs in PDF format are supported. Cover letters are out of scope.
- The "Try with a sample CV" button always picks the first PDF in `CV_Dataset` in alphabetical order (`ml_utils.find_sample_pdf()`).
