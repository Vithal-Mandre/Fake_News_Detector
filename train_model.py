import re
import sys
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

# ---------- Config ----------
try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:  # running in a notebook
    BASE_DIR = Path.cwd()

FAKE_PATH = BASE_DIR / "dataset" / "Fake.csv"
REAL_PATH = BASE_DIR / "dataset" / "True.csv"
MODEL_PATH = BASE_DIR / "fake_news_model.pkl"

RUN_CROSS_VALIDATION = False  # set True for a 5-fold check (slower)
MIN_CHARS = 20

# ---------- Text cleaning (removes source-specific giveaways) ----------
DATELINE = re.compile(r"^.{0,100}?\(\s*reuters\s*\)\s*[-–—]?\s*", re.IGNORECASE)
REUTERS = re.compile(r"\breuters\b", re.IGNORECASE)
URLS = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
TWITTER = re.compile(r"pic\.twitter\.com/\S*|@\w+", re.IGNORECASE)
SOURCE_TAGS = re.compile(
    r"\b21st century wire\b|\bfeatured image\b|\bgetty images?\b|\bimage via\b",
    re.IGNORECASE,
)
SPACES = re.compile(r"\s+")


def clean_text(text) -> str:
    if not isinstance(text, str):
        return ""
    text = DATELINE.sub("", text.strip())  # must run on the raw article start
    text = REUTERS.sub(" ", text)
    text = URLS.sub(" ", text)
    text = TWITTER.sub(" ", text)
    text = SOURCE_TAGS.sub(" ", text)
    return SPACES.sub(" ", text).strip()


# ---------- Training ----------
def load_data() -> pd.DataFrame:
    for p in (FAKE_PATH, REAL_PATH):
        if not p.exists():
            raise FileNotFoundError(f"Missing dataset file: {p}")

    fake = pd.read_csv(FAKE_PATH)
    real = pd.read_csv(REAL_PATH)
    fake["label"] = 0
    real["label"] = 1

    data = pd.concat([fake, real], ignore_index=True)

    # Clean title and text separately, THEN combine
    data["content"] = (
        data["title"].fillna("").map(clean_text)
        + " "
        + data["text"].fillna("").map(clean_text)
    ).str.strip()

    data = data[data["content"].str.len() >= MIN_CHARS]
    data = data.drop_duplicates(subset="content")  # dedupe AFTER cleaning
    data = data.sample(frac=1, random_state=42).reset_index(drop=True)
    return data[["content", "label"]]


def build_model() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.8,
            sublinear_tf=True,
        )),
        ("classifier", LogisticRegression(
            max_iter=2000,
            C=1.0,
            class_weight="balanced",
        )),
    ])


def show_top_features(model: Pipeline, n: int = 20) -> None:
    names = model.named_steps["tfidf"].get_feature_names_out()
    order = model.named_steps["classifier"].coef_[0].argsort()
    print(f"\nTOP {n} FAKE indicators:", list(names[order[:n]]))
    print(f"TOP {n} REAL indicators:", list(names[order[-n:]][::-1]))


def train() -> None:
    data = load_data()

    print("\nDATASET INFORMATION")
    print("Total articles:", len(data))
    print("\nLabel distribution:")
    print(data["label"].value_counts())

    X, y = data["content"], data["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    model = build_model()
    print("\nTraining model...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("\nMODEL ACCURACY:")
    print(f"{accuracy_score(y_test, predictions) * 100:.2f}%")

    print("\nCLASSIFICATION REPORT:")
    print(classification_report(
        y_test, predictions,
        labels=[0, 1], target_names=["FAKE", "REAL"], zero_division=0,
    ))

    print("\nCONFUSION MATRIX:")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))

    show_top_features(model)

    if RUN_CROSS_VALIDATION:
        scores = cross_val_score(build_model(), X, y, cv=5, n_jobs=-1)
        print(f"\n5-fold CV accuracy: {scores.mean() * 100:.2f}% (+/- {scores.std() * 100:.2f})")

    joblib.dump({"model": model, "sklearn_version": sklearn.__version__}, MODEL_PATH)
    print(f"\nModel trained and saved to {MODEL_PATH}")


# ---------- Prediction ----------
def predict(text: str, title: str = "") -> dict:
    bundle = joblib.load(MODEL_PATH)
    if bundle["sklearn_version"] != sklearn.__version__:
        print(f"Warning: model trained with scikit-learn {bundle['sklearn_version']}, "
              f"you have {sklearn.__version__}.")
    model = bundle["model"]

    content = (clean_text(title) + " " + clean_text(text)).strip()
    proba_real = float(model.predict_proba([content])[0][1])
    return {
        "label": "REAL" if proba_real >= 0.5 else "FAKE",
        "confidence": round(max(proba_real, 1 - proba_real), 4),
    }


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "predict":
        print(predict(" ".join(sys.argv[2:])))
    else:
        train()