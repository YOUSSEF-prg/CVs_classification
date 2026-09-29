"""
=====================================================================
 ocr_utils.py
 Extraction de texte par OCR pour les CV scannes (PDF = images).

=====================================================================
"""

import io
import os
import shutil
import warnings
import pytesseract
from pdf2image import convert_from_path, convert_from_bytes
from PIL import Image

# Désactive le contrôle anti-DecompressionBomb de PIL pour les CV très grands
Image.MAX_IMAGE_PIXELS = None
warnings.simplefilter('ignore', Image.DecompressionBombWarning)

# ---------------------------------------------------------------------
# Auto-detection des chemins Tesseract et Poppler (Windows)
# - On essaie la variable d'environnement, puis le PATH, puis les chemins
#   communs. Si rien n'est trouvé, on laisse `None` et on retourne des
#   messages d'erreur clairs depuis `is_ready()`.
# ---------------------------------------------------------------------

def _find_tesseract():
    # 1) variable d'environnement
    env = os.environ.get("TESSERACT_CMD")
    if env and os.path.exists(env):
        return env

    # 2) binaire dans le PATH
    which = shutil.which("tesseract")
    if which:
        return which

    # 3) chemin d'installation par défaut (Windows)
    defaults = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]
    for p in defaults:
        if os.path.exists(p):
            return p

    return None


def _find_poppler():
    # 1) variable d'environnement
    env = os.environ.get("POPPLER_PATH")
    if env and os.path.isdir(env):
        return env

    # 2) pdftoppm dans le PATH
    which = shutil.which("pdftoppm")
    if which:
        return os.path.dirname(which)

    # 3) chemins Windows communs (adaptables)
    defaults = [
        r"C:\poppler\poppler-26.02.0\Library\bin",
        r"C:\poppler\bin",
    ]
    for p in defaults:
        if os.path.isdir(p):
            return p

    return None


# Détection à l'import
TESSERACT_CMD = _find_tesseract()
POPPLER_PATH = _find_poppler()

if TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

# Langue(s) utilisee(s) par l'OCR : francais + anglais (CV parfois bilingues)
OCR_LANG = "fra+eng"


def is_ready():
    """Retourne (ok: bool, messages: list[str]) indiquant l'état des binaires."""
    msgs = []
    ok = True
    if not TESSERACT_CMD:
        msgs.append("Tesseract non trouvé. Installez Tesseract et ajoutez-le au PATH ou définissez TESSERACT_CMD.")
        ok = False
    if not POPPLER_PATH:
        msgs.append("Poppler non trouvé. Installez Poppler (pdftoppm) et ajoutez le dossier 'bin' au PATH ou définissez POPPLER_PATH.")
        ok = False
    return ok, msgs


def ocr_text_from_pdf_path(pdf_path: str, dpi: int = 200) -> str:
    """
    Convertit chaque page d'un PDF (chemin disque) en image, puis
    applique l'OCR sur chaque image et concatene le texte obtenu.
    """
    try:
        pages = convert_from_path(pdf_path, dpi=dpi, poppler_path=POPPLER_PATH)
    except Exception as e:
        print(f"[OCR] Erreur de conversion PDF->image pour {pdf_path}: {e}")
        return ""

    text = ""
    for page_image in pages:
        text += pytesseract.image_to_string(page_image, lang=OCR_LANG) + "\n"
    return text


def ocr_text_from_pdf_bytes(file_bytes: bytes, dpi: int = 200) -> str:
    """Meme chose, mais a partir de bytes (upload Streamlit)."""
    try:
        pages = convert_from_bytes(file_bytes, dpi=dpi, poppler_path=POPPLER_PATH)
    except Exception as e:
        print(f"[OCR] Erreur de conversion PDF->image (bytes): {e}")
        return ""

    text = ""
    for page_image in pages:
        text += pytesseract.image_to_string(page_image, lang=OCR_LANG) + "\n"
    return text
