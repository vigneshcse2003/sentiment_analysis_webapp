import streamlit as st
import pickle
import os
from utils import clean_text # Assuming you copied the clean_text function
import re

# --- 1. Load Model and Vectorizer ---
# Define paths relative to the app.py file
MODEL_PATH = os.path.join('model', 'sentiment_model.pkl')
VECTORIZER_PATH = os.path.join('model', 'vectorizer.pkl')

try:
    # Load the model
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    
    # Load the vectorizer
    with open(VECTORIZER_PATH, 'rb') as f:
        vectorizer = pickle.load(f)
    
    st.sidebar.success("Model and Vectorizer loaded successfully!")

except FileNotFoundError:
    st.error("Model files not found. Please ensure 'sentiment_model.pkl' and 'tfidf_vectorizer.pkl' are in the 'model/' directory.")
    st.stop()
    
# --- 2. Define Prediction Function ---
def predict_sentiment(text):
    # 1. Clean the input text using the same function used during training
    cleaned_input = clean_text(text)
    
    # 2. Vectorize the cleaned text using the SAVED vectorizer
    vectorized_input = vectorizer.transform([cleaned_input])
    
    # 3. Predict the sentiment
    prediction = model.predict(vectorized_input)[0]
    
    # 4. Predict the probability (optional, but nice for visualization)
    probability = model.predict_proba(vectorized_input).max()
    
    return prediction, probability

# --- 3. Streamlit Interface ---
st.title("Sentiment Analyzer for Customer Reviews 🧐")
st.markdown("Enter a customer review below to classify its sentiment.")

# Text input widget
user_input = st.text_area("Review Text:", height=150)

if st.button("Analyze Sentiment"):
    if user_input:
        # Get prediction
        sentiment, prob = predict_sentiment(user_input)
        
        # Display results
        st.subheader("Analysis Result:")
        print(int(sentiment))
        # Use emojis and color based on sentiment
        if str(int(sentiment)) == '1':
            st.success(f"**Sentiment:** Positive 👍")
        elif str(int(sentiment)) == '0':
            st.error(f"**Sentiment:** Negative 👎")
            
        st.markdown(f"**Confidence:** {prob:.2%}")
        
        # Optional: Display the cleaned text to show the pre-processing effect
        st.markdown(f"---")
        st.caption(f"Cleaned Text Used for Prediction: {clean_text(user_input)}")