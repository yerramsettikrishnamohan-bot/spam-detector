import io, zipfile, urllib.request
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"

@st.cache_resource
def train():
    raw = urllib.request.urlopen(URL).read()
    file = zipfile.ZipFile(io.BytesIO(raw)).open("SMSSpamCollection")
    data = pd.read_csv(file, sep="\t", names=["label", "message"], quoting=3)
    model = make_pipeline(CountVectorizer(), MultinomialNB())
    return model.fit(data["message"], data["label"])

st.title("SMS Spam Detector")
text = st.text_area("Paste a message")

if st.button("Check") and text:
    if train().predict([text])[0] == "spam":
        st.error("This looks like spam")
    else:
        st.success("This looks safe")
