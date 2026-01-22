import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

# ---------- LOAD DATA ----------
print("Loading dataset...")
df = pd.read_csv("../data/complaints.csv")

X = df["complaint"]
y_category = df["category"]
y_priority = df["priority"]

# ---------- SPLIT ----------
X_train, X_test, y_cat_train, y_cat_test = train_test_split(
    X, y_category, test_size=0.2, random_state=42
)

_, _, y_pr_train, y_pr_test = train_test_split(
    X, y_priority, test_size=0.2, random_state=42
)

# ---------- CATEGORY MODEL ----------
print("Training CATEGORY model...")

category_model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english")),
    ("clf", LinearSVC())
])

category_model.fit(X_train, y_cat_train)
cat_pred = category_model.predict(X_test)
cat_acc = accuracy_score(y_cat_test, cat_pred)

print(f"Category Model Accuracy: {cat_acc * 100:.2f}%")

# ---------- PRIORITY MODEL ----------
print("Training PRIORITY model...")

priority_model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english")),
    ("clf", LinearSVC())
])

priority_model.fit(X_train, y_pr_train)
pri_pred = priority_model.predict(X_test)
pri_acc = accuracy_score(y_pr_test, pri_pred)

print(f"Priority Model Accuracy: {pri_acc * 100:.2f}%")

# ---------- SAVE MODELS ----------
with open("category_model.pkl", "wb") as f:
    pickle.dump(category_model, f)

with open("priority_model.pkl", "wb") as f:
    pickle.dump(priority_model, f)

print("✅ Models saved successfully")
