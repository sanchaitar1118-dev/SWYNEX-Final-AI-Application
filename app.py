import io
import zipfile
import requests
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"

st.set_page_config(page_title="SMS Spam Detector", page_icon="📩", layout="centered")
st.title("📩 AI-Based SMS Spam Detector")
st.write("Enter an SMS message to check whether it is **Spam** or **Ham (Not Spam)**.")

@st.cache_data(show_spinner="Downloading the public SMS dataset...")
def load_data():
    response = requests.get(DATA_URL, timeout=30)
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        filename = next(n for n in archive.namelist() if n.endswith("SMSSpamCollection"))
        with archive.open(filename) as f:
            data = pd.read_csv(f, sep="\\t", header=None, names=["label", "message"], encoding="utf-8")
    data = data[data["label"].isin(["ham", "spam"])].dropna()
    return data

@st.cache_resource(show_spinner="Training the machine-learning model...")
def train_model():
    data = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        data["message"], data["label"], test_size=0.20, random_state=42, stratify=data["label"]
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english")),
        ("classifier", MultinomialNB())
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Spam precision": precision_score(y_test, predictions, pos_label="spam", zero_division=0),
        "Spam recall": recall_score(y_test, predictions, pos_label="spam", zero_division=0),
        "Spam F1-score": f1_score(y_test, predictions, pos_label="spam", zero_division=0),
        "Confusion matrix": confusion_matrix(y_test, predictions, labels=["ham", "spam"])
    }
    return model, metrics, len(data)

try:
    model, metrics, total_rows = train_model()
except Exception as error:
    st.error("The dataset could not be downloaded or the model could not be trained.")
    st.write("Check your internet connection and try again.")
    st.caption(f"Technical detail: {error}")
    st.stop()

st.success(f"Model trained successfully using {total_rows:,} labelled SMS messages.")
st.subheader("Try the detector")
message = st.text_area("Enter your SMS message", placeholder="Example: Congratulations! You have won a prize...")
if st.button("Check message", type="primary", use_container_width=True):
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        prediction = model.predict([message])[0]
        probabilities = model.predict_proba([message])[0]
        spam_index = list(model.classes_).index("spam")
        spam_probability = float(probabilities[spam_index])
        if prediction == "spam":
            st.error("Result: SPAM MESSAGE")
        else:
            st.success("Result: HAM (NOT SPAM)")
        st.write(f"Estimated spam probability: **{spam_probability:.1%}**")
        st.caption("This is a model estimate, not a guarantee. Check suspicious messages carefully.")

with st.expander("Model evaluation"):
    st.write("The model is evaluated on a held-out 20% test split.")
    cols = st.columns(4)
    for col, key in zip(cols, ["Accuracy", "Spam precision", "Spam recall", "Spam F1-score"]):
        col.metric(key, f"{metrics[key]:.3f}")
    st.write("Confusion matrix (rows = actual; columns = predicted; order: Ham, Spam)")
    st.dataframe(pd.DataFrame(metrics["Confusion matrix"],
                              index=["Actual Ham", "Actual Spam"],
                              columns=["Predicted Ham", "Predicted Spam"]))

with st.expander("How this application works"):
    st.markdown("""
    1. Downloads the UCI SMS Spam Collection dataset.
    2. Splits the labelled messages into training and test sets.
    3. Converts message text into TF-IDF numerical features.
    4. Trains a Multinomial Naive Bayes classifier.
    5. Predicts whether a new message is spam or ham.
    """)

st.subheader("Limitations and responsible use")
st.markdown("""
- The dataset mainly represents historical English SMS messages; performance may differ on new languages, slang, or scam styles.
- A prediction can be wrong. Do not use this prototype as the only basis for blocking messages or making financial decisions.
- Do not paste passwords, OTPs, bank details, or other private information into the demo.
- The displayed probability is a model estimate and may not be perfectly calibrated.
""")
st.caption("Educational internship project | SWYNEX Technologies | Task 4 – Final AI Application")
