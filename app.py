import streamlit as st
import pickle

# Load model and vectorizer
model = pickle.load(open("model.pkl","rb"))
vectorizer = pickle.load(open("vectorizer.pkl","rb"))

st.title("📰 Fake News Detection System")

st.write("Enter news text to check whether it is Fake or Real")

input_news = st.text_area("News Text")

if st.button("Predict"):

    news_vec = vectorizer.transform([input_news])

    prediction = model.predict(news_vec)
    proba = model.predict_proba(news_vec)

    confidence = max(proba[0]) * 100

    if prediction[0] == 1:
        st.success("✅ Real News")
    else:
        st.error("❌ Fake News")

    st.write(f"Confidence: {confidence:.2f}%")