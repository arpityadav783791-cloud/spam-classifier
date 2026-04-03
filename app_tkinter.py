import tkinter as tk
import pickle
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

ps = PorterStemmer()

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

tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
model = pickle.load(open('model.pkl', 'rb'))

def predict_spam():
    msg = text_input.get("1.0", tk.END)

    if msg.strip() == "":
        result_label.config(text="Enter a message")
        return

    transformed_sms = transform_text(msg)
    vector_input = tfidf.transform([transformed_sms])
    result = model.predict(vector_input)[0]

    if result == 1:
        result_label.config(text="Spam", fg="red")
    else:
        result_label.config(text="Not Spam", fg="green")

root = tk.Tk()
root.title("Spam Classifier")
root.geometry("400x400")

tk.Label(root, text="Email/SMS Spam Classifier", font=("Arial", 14)).pack(pady=10)

text_input = tk.Text(root, height=10, width=40)
text_input.pack(pady=10)

tk.Button(root, text="Predict", command=predict_spam).pack(pady=10)

result_label = tk.Label(root, text="", font=("Arial", 12))
result_label.pack(pady=10)

root.mainloop()