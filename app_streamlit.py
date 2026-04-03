import streamlit as st
import pickle
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# -------- SETUP --------
ps = PorterStemmer()

# (Run once if needed)
# nltk.download('punkt')
# nltk.download('stopwords')

# -------- TEXT PROCESSING --------
def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    y = []

    for i in text:
        if i.isalnum():
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)

# -------- LOAD MODEL --------
tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
model = pickle.load(open('model.pkl', 'rb'))

# -------- UI --------
st.title("Email / SMS Spam Classifier")

message = st.text_area("Enter your message")

# -------- PREDICT --------
if st.button("Predict"):
    if message.strip() == "":
        st.warning("Enter a message")
    else:
        transformed_sms = transform_text(message)
        vector_input = tfidf.transform([transformed_sms])
        result = model.predict(vector_input)[0]

        if result == 1:
            st.error("Spam")
        else:
            st.success("Not Spam")