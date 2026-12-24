"""
AI-Driven Phishing Email Detection Using NLP
Streamlit application based on the uploaded Phishing_Email_Detection.ipynb.

Run:
    pip install -r requirements.txt
    streamlit run app.py

Upload CEAS_08.csv or CEAS_08_small.csv in the app, or place one of those
files in the same folder as app.py.
"""

import io
import re
import warnings

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="AI Phishing Email Detection",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ AI-Driven Phishing Email Detection")
st.caption("Developed by Ishwari Takalkar | Natural Language Processing (NLP) + Machine Learning | IICT Summer Internship Project")

# -------------------------------------------------------------------
# NLP preprocessing: follows the notebook's lowercase, URL removal,
# non-alphabetic removal, stopword removal, and Porter stemming steps.
# -------------------------------------------------------------------
stemmer = PorterStemmer()

try:
    from nltk.corpus import stopwords
    STOP_WORDS = set(stopwords.words("english"))
except LookupError:
    # Offline-safe fallback if the NLTK stopwords corpus is not installed.
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    STOP_WORDS = set(ENGLISH_STOP_WORDS)
except Exception:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    STOP_WORDS = set(ENGLISH_STOP_WORDS)


def clean_text(text):
    """Clean one email using the preprocessing steps in the notebook."""
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z]", " ", text)
    words = text.split()
    words = [stemmer.stem(word) for word in words if word not in STOP_WORDS]
    return " ".join(words)


def prepare_dataset(df):
    """Validate the notebook's expected columns and create combined email text."""
    required = {"subject", "body", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            "Dataset is missing required column(s): "
            + ", ".join(sorted(missing))
            + ". Required columns are subject, body, and label."
        )

    df = df.copy()
    df["subject"] = df["subject"].fillna("").astype(str)
    df["body"] = df["body"].fillna("").astype(str)
    df["email"] = df["subject"] + " " + df["body"]
    df["clean_email"] = df["email"].apply(clean_text)

    # The notebook uses 0 = Legitimate and 1 = Phishing.
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)

    valid_labels = set(df["label"].unique())
    if not valid_labels.issubset({0, 1}) or len(valid_labels) != 2:
        raise ValueError(
            "The label column must contain both classes encoded as 0 "
            "(Legitimate) and 1 (Phishing)."
        )
    if len(df) < 20:
        raise ValueError("The dataset is too small. Please provide at least 20 labelled emails.")

    return df


@st.cache_resource(show_spinner="Training the Random Forest model...")
def train_model(csv_bytes):
    """Train and cache TF-IDF + Random Forest from the uploaded CSV bytes."""
    raw_df = pd.read_csv(io.BytesIO(csv_bytes))
    df = prepare_dataset(raw_df)

    # Split raw text first, then fit TF-IDF on training text only.
    # This avoids fitting the vectorizer on the test set.
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["clean_email"],
        df["label"],
        test_size=0.2,
        random_state=42,
    )

    vectorizer = TfidfVectorizer(max_features=5000)
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "confusion": confusion_matrix(y_test, predictions, labels=[0, 1]),
        "report": classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Legitimate", "Phishing"],
            output_dict=True,
            zero_division=0,
        ),
    }
    return df, vectorizer, model, metrics


def classify_email(email_text, vectorizer, model):
    cleaned = clean_text(email_text)
    features = vectorizer.transform([cleaned])
    prediction = int(model.predict(features)[0])

    confidence = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
        class_to_probability = dict(zip(model.classes_, probabilities))
        confidence = float(class_to_probability.get(prediction, 0.0))

    return prediction, confidence, cleaned


# -------------------------------------------------------------------
# Dataset selection
# -------------------------------------------------------------------
st.sidebar.header("📂 Dataset")
st.sidebar.write(
    "Upload the CEAS 2008 dataset, or place `CEAS_08.csv` / "
    "`CEAS_08_small.csv` beside `app.py`."
)
uploaded_file = st.sidebar.file_uploader("Upload dataset CSV", type=["csv"])

csv_bytes = None
dataset_name = None

if uploaded_file is not None:
    csv_bytes = uploaded_file.getvalue()
    dataset_name = uploaded_file.name
else:
    for candidate in ("CEAS_08.csv", "CEAS_08_small.csv"):
        try:
            with open(candidate, "rb") as file:
                csv_bytes = file.read()
            dataset_name = candidate
            break
        except FileNotFoundError:
            pass

if csv_bytes is None:
    st.info(
        "To start, upload `CEAS_08.csv` or `CEAS_08_small.csv` using the "
        "Dataset uploader in the left sidebar. The app needs labelled data "
        "to train the model."
    )
    st.markdown(
        """
        **Expected dataset columns**
        - `subject`
        - `body`
        - `label` (`0` = Legitimate, `1` = Phishing)

        The notebook also contains `sender`, `receiver`, `date`, and `urls`;
        this app follows the notebook's text-based approach and uses the
        subject, body, and label columns.
        """
    )
    st.stop()

try:
    with st.spinner("Preparing the dataset and training the model. This may take a few minutes..."):
        df, tfidf, model_rf, metrics = train_model(csv_bytes)
except Exception as exc:
    st.error(f"Could not load or train from this dataset: {exc}")
    st.stop()

st.sidebar.success(f"Loaded: {dataset_name}")
st.sidebar.caption(f"{len(df):,} valid labelled emails")

# -------------------------------------------------------------------
# Dashboard metrics
# -------------------------------------------------------------------
st.subheader("📊 Model Overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Dataset Emails", f"{len(df):,}")
c2.metric("Model Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
c3.metric("Precision", f"{metrics['precision']:.4f}")
c4.metric("Recall", f"{metrics['recall']:.4f}")

st.caption(
    "Model: Random Forest (100 trees) | Features: TF-IDF (maximum 5,000) | "
    "Train/test split: 80% / 20% | Random state: 42"
)

tab_predict, tab_results, tab_data, tab_about = st.tabs(
    ["📩 Email Prediction", "📈 Model Evaluation", "📂 Dataset Overview", "ℹ️ About"]
)

with tab_predict:
    st.subheader("Check an Email")
    st.write("Paste an email subject and body below. The app applies the same text-cleaning process before prediction.")

    subject_input = st.text_input("Email Subject", placeholder="Example: Urgent: Verify your account")
    body_input = st.text_area(
        "Email Body",
        height=190,
        placeholder="Paste the email message here...",
    )

    if st.button("🔍 Detect Phishing", type="primary", use_container_width=False):
        email_text = (subject_input or "") + " " + (body_input or "")
        if not email_text.strip():
            st.warning("Please enter an email subject or body.")
        else:
            prediction, confidence, cleaned = classify_email(email_text, tfidf, model_rf)
            if prediction == 1:
                st.error("🚨 Prediction: PHISHING EMAIL")
            else:
                st.success("✅ Prediction: LEGITIMATE EMAIL")

            if confidence is not None:
                st.write(f"Model confidence for the predicted class: **{confidence * 100:.2f}%**")
            with st.expander("View cleaned text used by the model"):
                st.write(cleaned if cleaned else "No alphabetic text remained after preprocessing.")

    st.divider()
    st.markdown("**Try an example**")
    example_col1, example_col2 = st.columns(2)
    with example_col1:
        if st.button("Load phishing example"):
            st.session_state["example_subject"] = "Congratulations! You have won a prize"
            st.session_state["example_body"] = (
                "You have won a cash prize. Click the link immediately to claim your reward. "
                "http://claim-prize-now.com"
            )
    with example_col2:
        if st.button("Load legitimate example"):
            st.session_state["example_subject"] = "Team meeting reminder"
            st.session_state["example_body"] = (
                "Hi Team, the meeting is scheduled for tomorrow at 10 AM. "
                "Please join the conference room. Regards, Manager."
            )

    # Show loaded examples in a convenient way; user can copy them into fields above.
    if st.session_state.get("example_subject") or st.session_state.get("example_body"):
        st.text_input("Example subject (copy into the fields above)", value=st.session_state.get("example_subject", ""), disabled=True)
        st.text_area("Example body (copy into the fields above)", value=st.session_state.get("example_body", ""), disabled=True)

with tab_results:
    st.subheader("Evaluation on the Test Set")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
    m2.metric("Precision", f"{metrics['precision']:.4f}")
    m3.metric("Recall", f"{metrics['recall']:.4f}")
    m4.metric("F1-score", f"{metrics['f1']:.4f}")

    st.markdown("#### Confusion Matrix")
    cm = metrics["confusion"]
    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(cm)
    ax.set_xticks([0, 1], labels=["Legitimate", "Phishing"])
    ax.set_yticks([0, 1], labels=["Legitimate", "Phishing"])
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_title("Random Forest Confusion Matrix")
    for row in range(2):
        for col in range(2):
            ax.text(col, row, str(cm[row, col]), ha="center", va="center")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("#### Classification Report")
    report_df = pd.DataFrame(metrics["report"]).transpose()
    st.dataframe(report_df.style.format("{:.4f}"), use_container_width=True)

with tab_data:
    st.subheader("Dataset Distribution")
    label_counts = df["label"].value_counts().reindex([0, 1], fill_value=0)
    distribution = pd.DataFrame({
        "Email Type": ["Legitimate", "Phishing"],
        "Count": [int(label_counts.loc[0]), int(label_counts.loc[1])],
    })
    st.dataframe(distribution, hide_index=True, use_container_width=True)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(distribution["Email Type"], distribution["Count"])
    ax.set_title("Distribution of Emails in Dataset")
    ax.set_xlabel("Email Type")
    ax.set_ylabel("Number of Emails")
    for index, value in enumerate(distribution["Count"]):
        ax.text(index, value, f"{value:,}", ha="center", va="bottom")
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("#### Sample Records")
    display_cols = [col for col in ["sender", "receiver", "subject", "body", "label"] if col in df.columns]
    st.dataframe(df[display_cols].head(10), use_container_width=True)

with tab_about:
    st.subheader("Project Details")
    st.markdown("**Developed by:** Ishwari Takalkar  \n**Institute:** Indian Institute of Computing and Technology (IICT)")
    st.write(
        "This application implements the notebook's phishing-email classification workflow: "
        "combine subject and body, clean text with NLP, extract TF-IDF features, train a "
        "Random Forest classifier, evaluate it, and predict a newly entered email."
    )
    st.markdown(
        """
        **Label encoding**
        - `0` — Legitimate
        - `1` — Phishing

        **Important notes**
        - The app trains the model from the CSV you provide when the app starts.
        - If you use a reduced sample dataset, the metrics may differ from the notebook's
          full-dataset results.
        - This is an academic demonstration, not a complete email security gateway.
        - A high test accuracy does not guarantee detection of every real-world phishing email.
        """
    )

st.divider()
st.caption("Developed by Ishwari Takalkar | IICT Summer Internship Project | AI-Driven Phishing Email Detection Using NLP")
