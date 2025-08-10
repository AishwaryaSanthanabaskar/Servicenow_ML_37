import pandas as pd
from sklearn.feature_extraction.text import  TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import joblib

df=pd.read_csv('incident_data.csv')
X = df['Short_Description'].str.lower()
y=df['Category']

model=Pipeline([
    ('tfidf',TfidfVectorizer()),
    ('clf',MultinomialNB())
])

model.fit(X,y)
print(df['Category'].value_counts())
print(model.predict(["Wi-Fi slow in conference room"]))
joblib.dump(model,'incident_model.pkl')