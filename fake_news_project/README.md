# Fake News Project — Notes

This project is a small Flask app that classifies news text as REAL or FAKE using a trained sklearn model.

What's added in this update
- `app.py` now accepts three input types (priority order):
  1. Image upload (uses OCR via `pytesseract` to extract text from screenshots)
  2. Article URL (fetches the page and extracts text from `<p>` tags)
  3. Pasted text in the dashboard textarea

- `templates/dashboard.html` updated to include URL and image upload fields.
- `requirements.txt` added with Python package dependencies.

Important: Tesseract OCR
- The `pytesseract` Python package is a wrapper for the Tesseract engine. You must install the Tesseract binary on Windows separately.
  - Download installer: https://github.com/tesseract-ocr/tesseract#windows
  - After installing, ensure the TESSERACT executable is on your PATH or set `pytesseract.pytesseract.tesseract_cmd` to the full path.

Quick setup (Windows PowerShell):
```powershell
python -m pip install -r requirements.txt
# Install Tesseract (manual installer) and add to PATH
```

Run the app:
```powershell
python app.py
```

Notes and next steps
- For better article extraction from URLs consider using newspaper3k or readability-lxml.
- If OCR quality is poor, improve preprocessing (resize, convert to grayscale, threshold) or use a specialized screenshot-to-text pipeline.
- Consider re-training or fine-tuning on combined text+image datasets for improved accuracy on screenshots.
