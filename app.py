import streamlit as st
import joblib
import matplotlib.pyplot as plt
from wordcloud import WordCloud

st.title("😊 Mood Analyzer")
st.write("Enter text and find out if it's Positive, Negative, or Neutral.")

model = joblib.load("models/sentiment.pkl")

comment = st.text_area("Enter text:")
if st.button("Predict"):
    prediction = model.predict([comment])[0]
    if prediction == "positive":
        st.success("😃 Positive Mood")
    elif prediction == "negative":
        st.error("😞 Negative Mood")
    else:
        st.warning("😐 Neutral Mood")

# Extra: Example WordClouds
sample_texts = {
    "positive": "love happy joy good fantastic amazing wonderful",
    "negative": "hate bad terrible worst horrible awful angry"
}

for label, text in sample_texts.items():
    wc = WordCloud(width=400, height=200, background_color="white").generate(text)
    st.subheader(f"{label.capitalize()} Word Cloud")
    st.image(wc.to_array())
