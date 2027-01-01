"""Emotion Analyzer. Run: py web.py  then open http://127.0.0.1:5000"""
import string
from pathlib import Path

import joblib
import nltk
import pandas as pd
from flask import Flask, jsonify, request, send_file
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

HERE = Path(__file__).parent


# ---- Cleaning steps from my notebook (sentiments_analysis.ipynb) ----
def remove_punctuation(text):
    return text.translate(str.maketrans("", "", string.punctuation))


def remove_num(txt):
    return "".join(i for i in txt if not i.isdigit())


def remove_links(txt):
    words = txt.split()
    return " ".join(w for w in words if not w.startswith("http") and not w.startswith("www."))


def remove_emojis(txt):
    return "".join(i for i in txt if i.isascii())


NLTK_DIR = str(HERE / "nltk_data")
nltk.data.path.append(NLTK_DIR)
try:
    stop_words = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", download_dir=NLTK_DIR)
    stop_words = set(stopwords.words("english"))


# Keep the "not" words, so "not happy" does not become "happy"
stop_words = set(stop_words) - {"not", "no", "nor"}


def remove_stopwords(txt):
    return " ".join(w for w in txt.split() if w not in stop_words)


def clean(text):
    text = text.lower()
    text = remove_punctuation(text)
    text = remove_num(text)
    text = remove_links(text)
    text = remove_emojis(text)
    return remove_stopwords(text)


def load(name):
    return pd.read_csv(HERE / name, sep=";", header=None, names=["text", "emotion"])


SAVED = HERE / "model.joblib"


def train_model():
    print("Training the model...")
    train, test, slang = load("train.txt"), load("test.txt"), load("slang_train.txt")
    extra = pd.DataFrame({"text": ["wohho", "wohoo", "woho", "omggg", "niceee"],
                          "emotion": ["joy", "joy", "joy", "surprise", "joy"]})
    more = load("more_train.txt")
    data = pd.concat([train] + [slang, extra, more] * 3)

    # Same steps as my notebook: TF-IDF, then Logistic Regression
    model = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000))
    model.fit(data.text.apply(clean), data.emotion)
    accuracy = model.score(test.text.apply(clean), test.emotion)
    print(f"Test accuracy: {accuracy:.1%}")
    joblib.dump((model, accuracy, len(train), len(test)), SAVED)


# Train once, then reuse the saved model so the site starts quickly.
if not SAVED.exists():
    train_model()
model, accuracy, n_train, n_test = joblib.load(SAVED)

app = Flask(__name__)


@app.get("/")
def home():
    return send_file(HERE / "index.html")


@app.get("/info")
def info():
    return jsonify(accuracy=accuracy, train=n_train, test=n_test)


@app.post("/predict")
def predict():
    text = clean((request.get_json(silent=True) or {}).get("text", ""))
    row = model[0].transform([text])
    if row.nnz == 0:
        return jsonify(error="Enter an English word or sentence."), 400
    probs = model.predict_proba([text])[0]
    scores = sorted(zip(model.classes_, probs.tolist()), key=lambda s: -s[1])

    # Which whole words pushed the model towards its top answer.
    top = list(model.classes_).index(scores[0][0])
    impact = row.multiply(model[1].coef_[top]).toarray()[0]
    vocab = model[0].get_feature_names_out()
    best = impact.argsort()[::-1][:5]
    words = [str(vocab[i]) for i in best if impact[i] > 0]
    return jsonify(scores=scores, words=words)


if __name__ == "__main__":
    app.run()
