import pandas as pd
import re
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.calibration import CalibratedClassifierCV

# Load dataset
print('Loading dataset...')
df = pd.read_csv('fake_news_dataset.csv')
df['label'] = df['label'].map({'FAKE': 0, 'REAL': 1})

# Basic cleaning function
url_re = re.compile(r'https?://\S+|www\.\S+')
non_alpha = re.compile(r'[^a-zA-Z0-9\s]')

def clean_text(s):
    if not isinstance(s, str):
        return ''
    s = s.lower()
    s = url_re.sub(' ', s)
    s = non_alpha.sub(' ', s)
    s = ' '.join(s.split())
    return s

print('Cleaning text...')
df['clean_text'] = df['text'].apply(clean_text)

X = df['clean_text']
y = df['label']

# Vectorizer: more features and trigrams
vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1,3), max_features=10000)
X_vec = vectorizer.fit_transform(X)

# Train test split
# If dataset is extremely small or an imbalanced class has <2 samples, skip stratify
try:
    class_counts = y.value_counts()
    stratify_param = y if (class_counts.min() >= 2) else None
except Exception:
    stratify_param = None

X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2, random_state=42, stratify=stratify_param)

# Classifier with balanced class weight
clf = LogisticRegression(solver='liblinear', class_weight='balanced', max_iter=1000)

# Decide whether to use probability calibration depending on dataset size
min_class_count = y_train.value_counts().min() if hasattr(y_train, 'value_counts') else None
use_calibration = False
calibrated = None
if min_class_count is not None and min_class_count >= 2:
    # choose cv folds no greater than min(5, min_class_count)
    cv_folds = min(5, int(min_class_count))
    if cv_folds >= 2:
        from sklearn.calibration import CalibratedClassifierCV
        calibrated = CalibratedClassifierCV(clf, cv=cv_folds)
        use_calibration = True

print('Training model... (calibration={})'.format(use_calibration))
# If training set contains only one class, use a DummyClassifier to avoid errors
from sklearn.dummy import DummyClassifier
if y_train.nunique() < 2:
    print('Training data contains only one class. Using DummyClassifier (most_frequent).')
    dummy = DummyClassifier(strategy='most_frequent')
    dummy.fit(X_train, y_train)
    model = dummy
else:
    if use_calibration:
        calibrated.fit(X_train, y_train)
        model = calibrated
    else:
        clf.fit(X_train, y_train)
        model = clf

# Evaluate
print('Evaluating...')
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))
print('Accuracy:', accuracy_score(y_test, y_pred))

# Save model and vectorizer
pickle.dump(model, open('model.pkl', 'wb'))
pickle.dump(vectorizer, open('vectorizer.pkl', 'wb'))
print('Saved model.pkl and vectorizer.pkl (improved).')
