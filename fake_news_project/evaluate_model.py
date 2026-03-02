import pandas as pd
import pickle
from sklearn.metrics import classification_report, confusion_matrix

print('Loading model and vectorizer...')
model = pickle.load(open('model.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

print('Loading dataset...')
df = pd.read_csv('fake_news_dataset.csv')
df['label'] = df['label'].map({'FAKE': 0, 'REAL': 1})

X = df['text'].fillna('')
y = df['label']

print('Vectorizing...')
X_vec = vectorizer.transform(X)

print('Predicting...')
y_pred = model.predict(X_vec)

print('Classification report:')
print(classification_report(y, y_pred))

print('Confusion matrix:')
print(confusion_matrix(y, y_pred))

# Show some misclassified examples
mis = df[y != y_pred]
print('\nSome misclassified samples:')
print(mis[['text', 'label']].head(10))
