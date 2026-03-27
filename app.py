import requests

API_KEY = "954a023f956d4deaa337b1db96928700"

def check_real_news(query):
    url = f"https://newsapi.org/v2/everything?q={query}&apiKey={API_KEY}"
    response = requests.get(url)
    data = response.json()

    if data["totalResults"] > 0:
        return True
    else:
        return False
import streamlit as st
import pandas as pd
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

def clean_text(text):
    text = str(text).lower()
    text = "".join([c for c in text if c not in string.punctuation])
    return text

@st.cache_resource
def load_model():
    fake = pd.read_csv("Fake.csv")
    real = pd.read_csv("True.csv")

    fake["label"] = 0
    real["label"] = 1

    data = pd.concat([fake, real])
    data = data.sample(frac=1)

    data["text"] = data["text"].apply(clean_text)

    X = data["text"]
    y = data["label"]

    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(X)

    model = LogisticRegression()
    model.fit(X, y)

    return model, vectorizer

model, vectorizer = load_model()

st.title("📰 Fake News Detection System")
st.write("Enter news text below:")

news = st.text_area("News Input")

if st.button("Predict"):
    if news.strip() == "":
        st.warning("Enter some news")
    else:
        news_clean = clean_text(news)
        news_vector = vectorizer.transform([news_clean])
        pred = model.predict(news_vector)

        real_check = check_real_news(news)

        if pred[0] == 1 and real_check:
            st.success("🟩 Likely Real (Verified by Live News)")
        elif pred[0] == 0 and not real_check:
            st.error("🟥 Likely Fake (No live evidence)")
        else:
            st.warning("⚠️ Uncertain (Mixed signals)")