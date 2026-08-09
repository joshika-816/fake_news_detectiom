# 📰 Multi-Input Fake News Detection App

An intelligent, machine-learning-powered Flask web application that classifies news articles and stories as **REAL** or **FAKE**. Unlike traditional text-only classifiers, this application supports **three distinct input methods**, enabling you to analyze pasted text, scrape live URLs, or extract text directly from screenshots using Optical Recognition (OCR).

---

## 🎯 Key Features

1. **Pasted Text Analysis** — Directly input news headlines or paragraphs into the dashboard.
2. **Live URL Web Scraping** — Provide an article link to automatically extract text (powered by `newspaper3k` and `BeautifulSoup4`).
3. **Screenshot OCR Extraction** — Upload an image/screenshot of an article or social post. The app uses `pytesseract` (Tesseract OCR) to extract the text automatically.
4. **Calibrated Confidence Scoring** — Not only does it classify news as `REAL` or `FAKE`, but it also provides a calibrated confidence bar showing the certainty of the prediction.

---

## 🏗️ System Workflow & Architecture

The workflow of the application from user input to classification is shown below:

```mermaid
graph TD
    A[User Input] --> B{Input Type}
    B -->|Pasted Text| C[Direct Classification]
    B -->|Article URL| D[Web Scraping <br> BeautifulSoup / newspaper3k]
    B -->|Screenshot Image| E[OCR Text Extraction <br> Tesseract OCR]
    D --> F[Extracted News Text]
    E --> F
    C --> G[Text Preprocessing <br> URL removal & tokenization]
    F --> G
    G --> H[TF-IDF Vectorization]
    H --> I[Calibrated Logistic Regression Classifier]
    I --> J[Result View <br> REAL / FAKE classification & Confidence Score]
```

---

## 🛠️ Tech Stack & Dependencies

* **Frontend:** HTML5, CSS3 (Modern responsive gradients and result animations)
* **Backend:** Flask (Python web framework)
* **Machine Learning:** Scikit-Learn (TF-IDF Vectorizer + Calibrated Logistic Regression)
* **Text & Data Processing:** Pandas, Pillow, PyTesseract, BeautifulSoup4, newspaper3k

---

## 🚀 Getting Started

### Prerequisites

1. **Python 3.8+** installed.
2. **Tesseract OCR Engine** installed on your system (required for screenshot upload feature).
   * **Windows:** Download the installer from the [Tesseract GitHub Page](https://github.com/UB-Mannheim/tesseract/wiki). Add the installation path (typically `C:\Program Files\Tesseract-OCR`) to your system environment variables (`PATH`), or configure it directly in Python.
   * **macOS:** Install via Homebrew: `brew install tesseract`
   * **Linux:** Install via apt: `sudo apt-get install tesseract-ocr`

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/fake-news-detector.git
   cd fake-news-detector/fake_news_project
   ```

2. **Create and activate a virtual environment (optional but recommended):**
   ```bash
   python -m venv venv
   # On Windows (PowerShell):
   .\venv\Scripts\Activate.ps1
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install python packages:**
   ```bash
   pip install -r requirements.txt
   ```

---

## ⚙️ Usage

### 1. Run the Web Server
Launch the Flask development server:
```bash
python app.py
```
By default, the application will run at `http://127.0.0.1:5000/`.

### 2. Access the Dashboard
* Navigate to `http://127.0.0.1:5000/` in your browser.
* Enter any username on the login screen (currently works with session-based dummy authorization) and click **Login**.
* Use the dashboard to test headlines, paste articles, supply website links, or upload screenshots!

---

## 🧠 Machine Learning Model Pipeline

The machine learning pipeline is located in [train_improved.py](file:///d:/Project/fake_news_detection_ml_project-main/fake_news_detection_ml_project-main/fake_news_project/train_improved.py) and operates as follows:

1. **Text Cleansing:** Cleans text by removing URLs, digits, non-alphabetic characters, and converting everything to lowercase.
2. **Vectorization:** Converts the cleaned text to numerical values using a **TF-IDF Vectorizer** (with `ngram_range=(1,3)` and up to 10,000 features).
3. **Classification & Calibration:** Employs a **Logistic Regression** classifier wrapped with **CalibratedClassifierCV** (using cross-validation folds). This calibrates the probability predictions so that confidence scores correspond to realistic probabilities.
4. **Persistence:** Saves the trained model and vectorizer as `model.pkl` and `vectorizer.pkl` respectively for real-time predictions inside Flask.
