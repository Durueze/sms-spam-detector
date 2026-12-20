"""Download the UCI SMS Spam Collection, compare text classifiers and save the best pipeline."""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import json
import urllib.request
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, accuracy_score, confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)
URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
print("Downloading the UCI SMS Spam Collection...")
request = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(request, timeout=60) as response:
    archive_bytes = response.read()
with ZipFile(BytesIO(archive_bytes)) as archive:
    member = next(name for name in archive.namelist() if name.endswith("SMSSpamCollection"))
    from io import TextIOWrapper
    df = pd.read_csv(TextIOWrapper(archive.open(member), encoding="utf-8"), sep="\t", header=None, names=["label", "message"])

print("Dataset shape:", df.shape)
print("Missing values:", int(df.isna().sum().sum()))
print("Class distribution:\n", df["label"].value_counts())
X_train, X_test, y_train, y_test = train_test_split(
    df["message"].astype(str), df["label"], test_size=0.2,
    random_state=42, stratify=df["label"]
)
models = {
    "Multinomial Naive Bayes": Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, strip_accents="unicode", ngram_range=(1, 2), stop_words="english", sublinear_tf=True)),
        ("classifier", MultinomialNB(alpha=0.5)),
    ]),
    "Logistic Regression": Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, strip_accents="unicode", ngram_range=(1, 2), stop_words="english", sublinear_tf=True)),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ]),
}
results = {}
for name, model in models.items():
    print(f"Training {name}...")
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    results[name] = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "spam_precision": float(precision_score(y_test, pred, pos_label="spam", zero_division=0)),
        "spam_recall": float(recall_score(y_test, pred, pos_label="spam", zero_division=0)),
        "confusion_matrix_labels": ["ham", "spam"],
        "confusion_matrix": confusion_matrix(y_test, pred, labels=["ham", "spam"]).tolist(),
        "classification_report": classification_report(y_test, pred, output_dict=True, zero_division=0),
    }
    print(name, {k: v for k, v in results[name].items() if k not in ("classification_report", "confusion_matrix")})

# Select the model with the best spam-class F1 score (harmonic mean of precision and recall).
def f1(result):
    p, r = result["spam_precision"], result["spam_recall"]
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)
best_name = max(results, key=lambda name: f1(results[name]))
joblib.dump(models[best_name], MODEL_DIR / "sms_spam_model.joblib")
metadata = {
    "best_model": best_name,
    "results": results,
    "selection_rule": "Highest spam-class F1 score on the stratified test set",
    "test_size": 0.2,
    "random_state": 42,
}
(MODEL_DIR / "metrics.json").write_text(json.dumps(metadata, indent=2))
print(f"Saved model: {MODEL_DIR / 'sms_spam_model.joblib'}")
print("Training complete. Commit the models/ folder before deploying.")
