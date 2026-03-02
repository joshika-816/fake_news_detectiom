from flask import Flask, render_template, request, redirect, session, jsonify
import pickle
import requests
from bs4 import BeautifulSoup
from PIL import Image, ImageOps, ImageFilter, ImageFont, ImageDraw
import io
import base64

# Optional: pytesseract for OCR. The system Tesseract engine must be installed separately on Windows
try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except Exception:
    pytesseract = None
    TESSERACT_AVAILABLE = False

# Optional: newspaper for better article extraction
try:
    from newspaper import Article
    NEWSPAPER_AVAILABLE = True
except Exception:
    Article = None
    NEWSPAPER_AVAILABLE = False

# Optional: Hugging Face transformers zero-shot pipeline
try:
    from transformers import pipeline
    ZERO_SHOT_CLASSIFIER = None
    ZERO_SHOT_AVAILABLE = True
except Exception:
    pipeline = None
    ZERO_SHOT_CLASSIFIER = None
    ZERO_SHOT_AVAILABLE = False


def preprocess_image_for_ocr(img: Image.Image) -> Image.Image:
    """Preprocess PIL Image to improve OCR quality: grayscale, resize, median filter, threshold."""
    # convert to grayscale
    img = img.convert("L")
    # increase contrast and resize to improve OCR
    max_width = 1200
    if img.width > max_width:
        ratio = max_width / float(img.width)
        new_size = (int(img.width * ratio), int(img.height * ratio))
        img = img.resize(new_size, Image.LANCZOS)
    # median filter to reduce noise
    img = img.filter(ImageFilter.MedianFilter(size=3))
    # simple threshold
    img = img.point(lambda p: 255 if p > 150 else 0)
    return img

app = Flask(__name__)
app.secret_key = "secret123"

# Load trained model & vectorizer
import os


def load_model_and_vectorizer():
    """Load model and vectorizer from disk. Called at prediction time so updated models are picked up without restarting the server."""
    model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
    vec_path = os.path.join(os.path.dirname(__file__), "vectorizer.pkl")
    try:
        model = pickle.load(open(model_path, "rb"))
        vectorizer = pickle.load(open(vec_path, "rb"))
        return model, vectorizer
    except Exception:
        # if loading fails, return None, None
        return None, None

# ---------------- LOGIN ----------------
@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        session["user"] = request.form["username"]
        return redirect("/dashboard")
    return render_template("login.html")

# ---------------- DASHBOARD ----------------
@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect("/")
    return render_template("dashboard.html")

# ---------------- PREDICTION ----------------
@app.route("/predict", methods=["POST"])
def predict():
    if "user" not in session:
        return redirect("/")
    # Three possible inputs supported (priority: image > url > pasted text)
    raw_text = (request.form.get("news") or "").strip()
    url = (request.form.get("url") or "").strip()
    image_file = request.files.get("image")

    content = ""

    # Helper: preprocess image for OCR using Pillow
    def preprocess_image_for_ocr(img: Image.Image) -> Image.Image:
        # convert to grayscale
        img = img.convert("L")
        # increase contrast and resize to improve OCR
        max_width = 1200
        if img.width > max_width:
            ratio = max_width / float(img.width)
            new_size = (int(img.width * ratio), int(img.height * ratio))
            img = img.resize(new_size, Image.LANCZOS)
        # median filter to reduce noise
        img = img.filter(ImageFilter.MedianFilter(size=3))
        # simple threshold
        img = img.point(lambda p: 255 if p > 150 else 0)
        return img

    # 1) If image uploaded, use OCR to extract text
    if image_file and getattr(image_file, 'filename', ''):
        if not TESSERACT_AVAILABLE:
            content = ""
        else:
            try:
                img_bytes = image_file.read()
                img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                proc = preprocess_image_for_ocr(img)
                content = pytesseract.image_to_string(proc)
            except Exception:
                content = ""

    # 2) Else if URL provided, fetch and extract article text (use newspaper3k if available)
    if not content and url:
        try:
            if NEWSPAPER_AVAILABLE:
                art = Article(url)
                art.download()
                art.parse()
                content = art.text
            else:
                resp = requests.get(url, timeout=6)
                soup = BeautifulSoup(resp.text, "html.parser")
                paragraphs = [p.get_text(separator=" ") for p in soup.find_all("p")]
                content = "\n".join(paragraphs)
        except Exception:
            content = ""

    # 3) Else use pasted text input
    if not content and raw_text:
        content = raw_text

    if not content:
        # No usable content found
        return render_template("result.html", result="No content provided", confidence=0)

    # Normalize
    content = content.lower()

    # Load model and vectorizer (fresh)
    model, vectorizer = load_model_and_vectorizer()
    if model is None or vectorizer is None:
        return render_template("result.html", result="Model not available", confidence=0)

    # Vectorize input
    news_vec = vectorizer.transform([content])

    # Prediction
    prediction = model.predict(news_vec)[0]

    # Confidence (display only)
    try:
        prob = model.predict_proba(news_vec)[0]
        confidence = round(max(prob) * 100, 2)
    except Exception:
        confidence = 0.0

    # Final decision (NO threshold override)
    if prediction == 1:
        result = "REAL NEWS ✅"
    else:
        result = "FAKE NEWS ❌"

    return render_template(
        "result.html",
        result=result,
        confidence=confidence
    )


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """JSON API endpoint. Accepts:
    - {"text": "..."}
    - {"url": "https://..."}
    - {"image": "<base64-encoded-image>"}
    Priority: image > url > text
    Returns JSON: {label: "REAL|FAKE", confidence: 0-100, text: extracted_text}
    """
    data = request.get_json(force=True, silent=True) or {}
    text = (data.get('text') or '').strip()
    url = (data.get('url') or '').strip()
    image_b64 = (data.get('image') or '').strip()

    content = ''

    def preprocess_image_bytes_for_ocr(img_bytes: bytes) -> str:
        if not TESSERACT_AVAILABLE:
            return ''
        try:
            img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
            proc = preprocess_image_for_ocr(img)
            return pytesseract.image_to_string(proc)
        except Exception:
            return ''

    # image base64
    if image_b64:
        try:
            b = base64.b64decode(image_b64)
            content = preprocess_image_bytes_for_ocr(b)
        except Exception:
            content = ''

    # url
    if not content and url:
        try:
            if NEWSPAPER_AVAILABLE:
                art = Article(url)
                art.download()
                art.parse()
                content = art.text
            else:
                resp = requests.get(url, timeout=6)
                soup = BeautifulSoup(resp.text, 'html.parser')
                paragraphs = [p.get_text(separator=' ') for p in soup.find_all('p')]
                content = '\n'.join(paragraphs)
        except Exception:
            content = ''

    if not content and text:
        content = text

    if not content:
        return jsonify({'error': 'no content provided', 'label': None, 'confidence': 0}), 400

    # Prefer zero-shot transformer classifier if available (no retraining required)
    if ZERO_SHOT_AVAILABLE:
        try:
            global ZERO_SHOT_CLASSIFIER
            if ZERO_SHOT_CLASSIFIER is None:
                # lazy load the model (may download weights on first run)
                ZERO_SHOT_CLASSIFIER = pipeline('zero-shot-classification', model='facebook/bart-large-mnli')
            candidate_labels = ['REAL', 'FAKE']
            # Hugging Face expects candidate labels; try to classify
            res = ZERO_SHOT_CLASSIFIER(content, candidate_labels)
            # res contains 'labels' and 'scores'
            top_label = res['labels'][0]
            confidence = round(float(res['scores'][0]) * 100, 2)
            return jsonify({'label': top_label, 'confidence': confidence, 'text': content})
        except Exception:
            # If transformers fail, fall back to sklearn model below
            pass

    # Fallback to sklearn model if zero-shot not available or failed
    model, vectorizer = load_model_and_vectorizer()
    if model is None or vectorizer is None:
        return jsonify({'error': 'model not available', 'label': None, 'confidence': 0}), 500

    content_norm = content.lower()
    vec = vectorizer.transform([content_norm])
    pred = model.predict(vec)[0]
    try:
        prob = model.predict_proba(vec)[0]
        confidence = round(max(prob) * 100, 2)
    except Exception:
        confidence = 0.0

    label = 'REAL' if pred == 1 else 'FAKE'
    return jsonify({'label': label, 'confidence': confidence, 'text': content})

# ---------------- LOGOUT ----------------
@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")

if __name__ == "__main__":
    app.run(debug=True)