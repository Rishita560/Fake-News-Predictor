# -*- coding: utf-8 -*-
"""
Created on Wed Nov 26 22:26:06 2025

@author: sahur
"""

import streamlit as st
import pickle
import re
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer

port_stem = PorterStemmer()

def stemming (text) :
    stemmed_title = re.sub('[^a-zA-Z]', ' ', text)
    stemmed_title = stemmed_title.lower()
    stemmed_title = stemmed_title.split()
    stemmed_title = [port_stem.stem(word) for word in stemmed_title if not word in stopwords.words('english')]
    stemmed_title = ' '.join(stemmed_title)
    return stemmed_title

@st.cache_resource
def load_resources():
    try:
        model = pickle.load(open("C:/Users/sahur/Fake News Prediction/news_detection_trained_model.sav", 'rb'))
        vectorizer = pickle.load(open("C:/Users/sahur/Fake News Prediction/news_detection_tfidf_vectorizer.sav", 'rb')) 
        return model, vectorizer, None 
    
    except FileNotFoundError:
        error_msg = "Error: Could not find 'news_detection_trained_model.sav' or 'news_detection_tfidf_vectorizer.sav'."
        return None, None, error_msg

model, vectorizer, load_error = load_resources()

def main():
    st.title("Fake News Detector")
    st.markdown("---")

    if load_error:
        st.error(load_error)
        st.warning("Please ensure both `.sav` files are in the same directory and try again.")
        return

    st.subheader("Enter the News Article Title")
    
    news_content = st.text_area("News Title:", height=100, placeholder="Paste the title of the news article here...")
    
    if st.button("Analyze Title"):
        if not news_content:
            st.warning("Please enter a news title to analyze.")
            return

        with st.spinner('Processing and predicting...'):
            try:
                preprocessed_text = stemming(news_content)
                X_new = vectorizer.transform([preprocessed_text])
                prediction = model.predict(X_new)
                st.markdown("## Prediction Result")

                if prediction[0] == 0:
                    st.error("Prediction: **FAKE NEWS**")
                else:
                    st.success("Prediction: **REAL NEWS**")

            except Exception as e:
                st.error(f"An error occurred during prediction. Check your input and files.")
                st.exception(e)

if __name__ == '__main__':
    main()