print("SCRIPT STARTED")

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import joblib
import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "..", "dataset", "complaints.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODELS_DIR, exist_ok=True)

# Load dataset
df = pd.read_csv(DATASET_PATH)

X = df["complaint"]
y_category = df["category"]
y_priority = df["priority"]

vectorizer = TfidfVectorizer(stop_words="english")
X_vec = vectorizer.fit_transform(X)

# Train models
cat_model = MultinomialNB()
prio_model = MultinomialNB()

cat_model.fit(X_vec, y_category)
prio_model.fit(X_vec, y_priority)

# Save models
joblib.dump(vectorizer, os.path.join(MODELS_DIR, "vectorizer.joblib"))
joblib.dump(cat_model, os.path.join(MODELS_DIR, "category_model.joblib"))
joblib.dump(prio_model, os.path.join(MODELS_DIR, "priority_model.joblib"))

print("MODELS SAVED SUCCESSFULLY")
