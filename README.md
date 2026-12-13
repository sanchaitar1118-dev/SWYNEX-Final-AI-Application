# SWYNEX Final AI Application – SMS Spam Detector

## 1. Project overview
This beginner-friendly AI application classifies an SMS message as **Spam** or **Ham (Not Spam)**. It uses Natural Language Processing (NLP), TF-IDF text features, and a Multinomial Naive Bayes machine-learning classifier.

**Important:** This is an educational prototype. It does not guarantee that a message is safe or dangerous.

## 2. Intended users and problem
People receive unwanted promotional and fraudulent SMS messages. This application provides a simple demonstration of how machine learning can help identify potentially spam messages.

## 3. Dataset
- **Source:** UCI Machine Learning Repository – SMS Spam Collection
- **Dataset page:** https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- The app downloads the dataset ZIP from the UCI repository when it first runs. An internet connection is required.
- The dataset contains labelled messages: `spam` and `ham`.

## 4. Method
1. Load the labelled SMS messages.
2. Split data into training and test sets (80% / 20%), using stratification.
3. Convert text into TF-IDF features.
4. Train a Multinomial Naive Bayes classifier.
5. Predict a user-entered message and show an estimated spam probability.
6. Report accuracy, spam precision, spam recall, spam F1-score, and a confusion matrix on the held-out test set.

The app computes evaluation results at runtime. **No performance score is claimed in advance.**

## 5. Demo
The Streamlit interface has a text box and a **Check message** button. Enter an SMS and the app displays either `SPAM MESSAGE` or `HAM (NOT SPAM)`, along with the model's estimated spam probability.

Example test inputs:
- `Congratulations! You have won a free prize. Call now to claim.` 
- `Hi, are we still meeting at 5 pm today?`

These are examples for trying the interface, not pre-verified model outputs.

## 6. Run locally
You need Python 3.9 or newer and an internet connection.

### Windows
```bash
# 1. Open Command Prompt in this project folder
# 2. Create a virtual environment
python -m venv .venv

# 3. Activate it
.venv\Scripts\activate

# 4. Install dependencies
pip install -r requirements.txt

# 5. Start the app
streamlit run app.py
```

A browser tab should open with the application. If it does not, copy the local URL printed in the terminal (usually http://localhost:8501).

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## 7. Project structure
```text
SWYNEX-Final-AI-Application/
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 8. Limitations
- The dataset is historical and mainly contains English SMS messages.
- New scam techniques, regional languages, spelling variations, and context may reduce accuracy.
- False positives and false negatives are possible.
- A model probability is an estimate, not certainty.
- The application needs internet access to download the dataset on first run.

## 9. Ethics and privacy
- Do not enter passwords, OTPs, bank details, or sensitive personal messages.
- Use the public dataset for this educational demonstration.
- Do not automatically block, delete, or report messages based only on this model.
- Inform users that predictions can be wrong and provide human judgment for important decisions.

## 10. Future improvements
- Add support for more languages and newer spam examples.
- Compare multiple models and tune thresholds.
- Add a safe way to collect user feedback with consent.
- Deploy the app with clear privacy and usage notices.

## 11. Credits
Dataset: UCI Machine Learning Repository, SMS Spam Collection.
Model and application: Python, scikit-learn, Streamlit.
Internship task: SWYNEX Technologies – Task 4, Final AI Application.
