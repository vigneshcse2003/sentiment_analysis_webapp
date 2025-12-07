import pandas as pd
import re
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt
import pickle
import os

try:
    data =pd.read_csv("../data/raw/ratings.csv")
except FileNotFoundError:
    print("file Not Found")

def label(score):
    if (score>=4):
        return 1
    elif (score<=2):
        return 0
    else:
        return None
    
data['sentiment'] = data['Score'].apply(label)
data.dropna(subset='sentiment', inplace=True)

def clean(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]','',text)
    tokens = [word for word in text.split() if word not in stopwords.words("english")]
    return " ".join(tokens)
datasample = data

datasample['cleantext'] = datasample['Text'].apply(clean)

datasample.to_csv("preprocessed.csv",index=True)

x = datasample['cleantext']
y = datasample['sentiment']
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)

vectorizer = TfidfVectorizer(max_features=5000)
x_train_tfidf = vectorizer.fit_transform(x_train)

x_test_tfidf = vectorizer.transform(x_test)


log = LogisticRegression(max_iter = 200,class_weight='balanced')
log.fit(x_train_tfidf,y_train)

y_pred = log.predict(x_test_tfidf)


model_dir = "..\model"

if not os.path.exists(model_dir):
    os.makedirs(model_dir)
    print(f"created Successfully: {model_dir}")

model_filename = os.path.join(model_dir,'sentiment_model.pkl')

try:
    with open(model_filename,'wb') as file:
        pickle.dump(log,file)
    print(f"model saved successfully to {model_filename}")

except Exception as e:
    print(f"error: {e}")


vectorizer_filename = os.path.join(model_dir,'vectorizer.pkl')

try:
    with open(vectorizer_filename,'wb') as file:
        pickle.dump(vectorizer,file)
    print(f"model created successfuly to {vectorizer_filename}")
except Exception as e:
    print(f"error: {e}")