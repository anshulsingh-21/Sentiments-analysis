import string
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

HERE = Path(__file__).parent


def clean(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(w for w in text.split() if not w.startswith(("http", "www")))


def load(name):
    return pd.read_csv(HERE / name, sep=";", header=None, names=["text", "emotion"])


@st.cache_resource(show_spinner="Training the model...")  # train once, not on every click
def train_model():
    extra = pd.DataFrame({"text": ["wohho", "wohoo", "woho", "omggg", "niceee"],
                          "emotion": ["joy", "joy", "joy", "surprise", "joy"]})
    new = [load("slang_train.txt"), extra, load("more_train.txt")]
    data = pd.concat([load("train.txt")] + new * 3)
    model = make_pipeline(
        make_union(TfidfVectorizer(), TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))),
        LogisticRegression(C=10, max_iter=2000),
    )
    return model.fit(data.text.apply(clean), data.emotion)


st.title("Emotion Analyzer")
st.write("Classifies English text into joy, sadness, anger, fear, love and surprise.")
model = train_model()

text = st.text_area("Text to analyze", placeholder="Example: im in love with her")
if st.button("Analyze text", type="primary"):
    cleaned = clean(text)
    if not cleaned:
        st.warning("Enter a sentence first.")
    else:
        probs = model.predict_proba([cleaned])[0]
        scores = sorted(zip(model.classes_, probs.tolist()), key=lambda s: -s[1])
        name, top = scores[0]
        st.subheader(name.title())
        if top < 0.5:
            st.info("Low confidence: the model is unsure about this one.")
        for emotion, p in scores:
            st.progress(p, text=f"{emotion.title()}: {p:.1%}")

st.caption("Disclaimer: predictions are automated estimates and may be wrong.")
