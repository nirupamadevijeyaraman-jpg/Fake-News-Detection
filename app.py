import streamlit as st
import re
from model import train_demo_model, clean_text

st.set_page_config(page_title="Fake News Detector", page_icon="📰")
st.title("📰 Fake News Detector")
st.write("A beginner NLP project that classifies text using a demo machine-learning dataset.")
st.warning("Educational prototype only. It cannot verify whether a real-world news story is true.")

model, vectorizer, accuracy = train_demo_model()
st.caption(f"Demo test accuracy: {accuracy:.0%} (synthetic illustrative dataset)")

news = st.text_area("Paste a news headline or short text:", height=150,
                    placeholder="Enter a sample news statement...")
if st.button("Analyze text", type="primary", disabled=not news.strip()):
    features = vectorizer.transform([clean_text(news)])
    prediction = model.predict(features)[0]
    confidence = max(model.predict_proba(features)[0])
    if prediction == "Likely Reliable":
        st.success(f"Model prediction: {prediction}")
    else:
        st.error(f"Model prediction: {prediction}")
    st.write(f"Model confidence: {confidence:.0%}")
    st.info("Always verify claims with multiple trustworthy sources. Confidence is not proof.")
