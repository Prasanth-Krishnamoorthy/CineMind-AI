
import streamlit as st
import joblib
import sqlite3
import re
import string
import pandas as pd
from datetime import datetime

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="CineMind AI",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

DB_NAME = "cinemind_history.db"

# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    model = joblib.load("sentiment_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer

model, vectorizer = load_model()

# ==========================================
# DATABASE
# ==========================================

def create_database():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS review_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            review TEXT NOT NULL,
            sentiment TEXT NOT NULL,
            confidence REAL NOT NULL,
            positive_probability REAL NOT NULL,
            negative_probability REAL NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()


def save_review(review, sentiment, confidence, positive, negative):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO review_history (
            review, sentiment, confidence,
            positive_probability, negative_probability, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        review,
        sentiment,
        confidence,
        positive,
        negative,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    conn.commit()
    conn.close()


def get_history():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row

    cursor = conn.cursor()
    cursor.execute("""
        SELECT * FROM review_history
        ORDER BY id DESC
    """)

    records = cursor.fetchall()
    conn.close()

    return records


def clear_history():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM review_history")
    conn.commit()
    conn.close()


create_database()

# ==========================================
# TEXT CLEANING
# ==========================================

def clean_text(text):
    text = text.lower()
    text = re.sub(r'<br\s*/?>', ' ', text)
    text = re.sub(r'<[^>]+>', ' ', text)
    text = text.translate(
        str.maketrans('', '', string.punctuation)
    )
    return ' '.join(text.split())


# ==========================================
# PREDICTION
# ==========================================

def predict_sentiment(review):
    cleaned = clean_text(review)
    vectorized = vectorizer.transform([cleaned])

    prediction = model.predict(vectorized)[0]
    probabilities = model.predict_proba(vectorized)[0]

    probability_map = dict(zip(model.classes_, probabilities))

    negative = float(probability_map[0] * 100)
    positive = float(probability_map[1] * 100)

    sentiment = "Positive" if prediction == 1 else "Negative"
    confidence = max(positive, negative)

    return sentiment, confidence, positive, negative


# ==========================================
# CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background:
        radial-gradient(ellipse at top left, #25164a 0%, transparent 40%),
        radial-gradient(ellipse at bottom right, #102a45 0%, transparent 40%),
        #090b14;
    color: white;
    font-family: 'Inter', sans-serif;
}

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background: #111323;
    border-right: 1px solid #292d46;
}

.hero {
    text-align: center;
    padding: 25px 10px;
}

.hero h1 {
    font-size: 3.3rem;
    font-weight: 800;
    background: linear-gradient(90deg, #a78bfa, #60a5fa, #c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero p {
    color: #a1a1aa;
}

.stButton > button,
.stDownloadButton > button {
    border: none;
    border-radius: 11px;
    min-height: 3rem;
    font-weight: 700;
    color: white;
    background: linear-gradient(90deg, #7c3aed, #2563eb);
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    color: white;
    border: 1px solid #a78bfa;
}

.stTextArea textarea {
    background: #151827 !important;
    color: white !important;
    border: 1px solid #343951 !important;
    border-radius: 12px !important;
}

div[data-testid="stMetric"] {
    background: rgba(255,255,255,0.045);
    padding: 16px;
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 14px;
}

.result-positive {
    background: rgba(16,185,129,0.12);
    border: 1px solid rgba(16,185,129,0.45);
    border-radius: 16px;
    padding: 25px;
    text-align: center;
}

.result-negative {
    background: rgba(239,68,68,0.12);
    border: 1px solid rgba(239,68,68,0.45);
    border-radius: 16px;
    padding: 25px;
    text-align: center;
}

.footer {
    text-align: center;
    color: #71717a;
    padding: 35px 10px;
    font-size: 0.8rem;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    st.markdown("""
    <div style="text-align:center; padding:15px 0;">
        <div style="font-size:42px;">🎬</div>
        <h2 style="margin:0; color:#c4b5fd;">CineMind AI</h2>
        <p style="color:#999; font-size:12px;">
            Movie Review Intelligence
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    page = st.radio(
        "MAIN MENU",
        [
            "Review Analyzer",
            "Review History",
            "Analytics Dashboard",
            "About the Model",
            "Model Performance"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("### 🧠 AI MODEL")
    st.caption("TF-IDF + Logistic Regression")

    st.markdown("### 📊 TEST ACCURACY")
    st.markdown("## 90.60%")

    st.divider()
    st.caption("CineMind AI v2.0")


# ==========================================
# PAGE 1: REVIEW ANALYZER
# ==========================================

if page == "Review Analyzer":

    st.markdown("""
    <div class="hero">
        <h1>🎬 CineMind AI</h1>
        <p>Understand Every Movie Emotion.</p>
        <p>AI-powered movie review sentiment analysis</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### ✍️ Enter Your Movie Review")

    examples = {
        "Choose an example...": "",
        "Positive Review": "This movie was absolutely fantastic! Amazing acting and a beautiful story.",
        "Negative Review": "This movie was terrible and boring. A complete waste of time.",
        "Mixed Review": "The story was interesting, but the acting was disappointing."
    }

    selected = st.selectbox(
        "Try a sample review",
        list(examples.keys())
    )

    review = st.text_area(
        "Your movie review",
        value=examples[selected],
        height=170,
        placeholder="Share your thoughts about the movie..."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric("📝 Words", len(review.split()))

    with col2:
        st.metric("🔤 Characters", len(review))

    if st.button("✨ Analyze Sentiment", use_container_width=True):

        if not review.strip():
            st.warning("Please enter a movie review!")

        else:
            sentiment, confidence, positive, negative = predict_sentiment(review)

            save_review(
                review, sentiment, confidence, positive, negative
            )

            st.session_state["latest_result"] = {
                "sentiment": sentiment,
                "confidence": confidence,
                "positive": positive,
                "negative": negative
            }

    if "latest_result" in st.session_state:

        result = st.session_state["latest_result"]

        st.divider()
        st.markdown("## 🎯 Analysis Result")

        if result["sentiment"] == "Positive":
            st.markdown("""
            <div class="result-positive">
                <div style="font-size:45px;">😊</div>
                <h2 style="color:#34d399;">POSITIVE REVIEW</h2>
                <p>The model detected a positive sentiment.</p>
            </div>
            """, unsafe_allow_html=True)

        else:
            st.markdown("""
            <div class="result-negative">
                <div style="font-size:45px;">😞</div>
                <h2 style="color:#f87171;">NEGATIVE REVIEW</h2>
                <p>The model detected a negative sentiment.</p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("### 📊 Sentiment Probability")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("😊 Positive", f"{result['positive']:.2f}%")
            st.progress(result["positive"] / 100)

        with col2:
            st.metric("😞 Negative", f"{result['negative']:.2f}%")
            st.progress(result["negative"] / 100)

        st.markdown("### 🎯 Model Confidence")
        st.metric("Prediction Confidence", f"{result['confidence']:.2f}%")

        st.caption("Model probability is an estimate, not a guarantee of correctness.")


# ==========================================
# PAGE 2: REVIEW HISTORY
# ==========================================

elif page == "Review History":

    st.title("📚 Review History")
    st.caption("All your permanently saved movie review analyses.")

    history = get_history()

    if history:

        total = len(history)
        positive_count = sum(
            1 for item in history if item["sentiment"] == "Positive"
        )
        negative_count = total - positive_count

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Reviews", total)
        col2.metric("😊 Positive", positive_count)
        col3.metric("😞 Negative", negative_count)

        st.divider()
        st.markdown("### 🕒 Previous Analyses")

        for item in history:

            emoji = "😊" if item["sentiment"] == "Positive" else "😞"

            with st.expander(
                f"{emoji} {item['sentiment']} | "
                f"{item['confidence']:.2f}% confidence | "
                f"{item['created_at']}"
            ):

                st.write(item["review"])

                col1, col2 = st.columns(2)

                with col1:
                    st.write(f"Positive: {item['positive_probability']:.2f}%")
                    st.progress(item["positive_probability"] / 100)

                with col2:
                    st.write(f"Negative: {item['negative_probability']:.2f}%")
                    st.progress(item["negative_probability"] / 100)

        if st.button("🗑️ Clear All Review History"):
            clear_history()
            st.session_state.pop("latest_result", None)
            st.success("Review history cleared!")
            st.rerun()

    else:
        st.info("No reviews saved yet. Start analyzing movies!")


# ==========================================
# PAGE 3: ANALYTICS DASHBOARD
# ==========================================

elif page == "Analytics Dashboard":

    st.title("📊 Analytics Dashboard")
    st.caption("Understand your movie review sentiment trends.")

    history = get_history()

    if history:

        df = pd.DataFrame([dict(item) for item in history])

        total = len(df)
        positive = int((df["sentiment"] == "Positive").sum())
        negative = total - positive

        positive_share = positive / total * 100

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Reviews", total)
        col2.metric("😊 Positive", positive)
        col3.metric("😞 Negative", negative)
        col4.metric("Positive Share", f"{positive_share:.1f}%")

        st.divider()

        st.markdown("### 🍩 Sentiment Distribution")

        chart_df = pd.DataFrame({
            "Sentiment": ["Positive", "Negative"],
            "Reviews": [positive, negative]
        }).set_index("Sentiment")

        col1, col2 = st.columns(2)

        with col1:
            st.bar_chart(chart_df)

        with col2:
            st.write(f"😊 Positive: {positive_share:.2f}%")
            st.progress(positive_share / 100)

            negative_share = 100 - positive_share
            st.write(f"😞 Negative: {negative_share:.2f}%")
            st.progress(negative_share / 100)

        st.divider()

        st.markdown("### 📈 Review Activity Over Time")

        df["Date"] = pd.to_datetime(
            df["created_at"], errors="coerce"
        ).dt.date

        trend = (
            df.dropna(subset=["Date"])
            .groupby(["Date", "sentiment"])
            .size()
            .unstack(fill_value=0)
        )

        for category in ["Positive", "Negative"]:
            if category not in trend.columns:
                trend[category] = 0

        if not trend.empty:
            st.line_chart(trend[["Positive", "Negative"]])

        st.divider()

        st.markdown("### 🎯 Average Model Confidence")

        average = df["confidence"].mean()
        st.metric("Average Confidence", f"{average:.2f}%")

        st.caption("Confidence is not the same as measured model accuracy.")

    else:
        st.info("Analyze some reviews to generate analytics.")


# ==========================================
# PAGE 4: ABOUT THE MODEL
# ==========================================

elif page == "About the Model":

    st.title("🤖 About CineMind AI")

    st.write("""
    CineMind AI is a Natural Language Processing and Machine Learning
    application designed to classify movie reviews into positive and
    negative sentiment categories.
    """)

    st.divider()

    st.markdown("### ⚙️ Technology Stack")

    col1, col2 = st.columns(2)

    with col1:
        st.info("""
        **TF-IDF Vectorization**

        - Text-to-numeric conversion
        - Unigram and bigram features
        - Maximum features: 20,000
        """)

    with col2:
        st.info("""
        **Logistic Regression**

        - Binary classification
        - Positive and negative predictions
        - Probability estimation
        """)

    st.markdown("### 🛠️ Tools Used")

    st.write("""
    - Python
    - Pandas
    - Scikit-learn
    - Streamlit
    - SQLite
    - Joblib
    """)

    st.markdown("### 🔄 Project Workflow")

    st.code(
        "IMDB Dataset → Text Cleaning → TF-IDF → "
        "Logistic Regression → Sentiment Prediction",
        language="text"
    )


# ==========================================
# PAGE 5: MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.title("🏆 Model Performance")

    st.caption("Evaluation results from the held-out test dataset.")

    col1, col2, col3 = st.columns(3)

    col1.metric("Test Accuracy", "90.60%")
    col2.metric("Negative F1", "0.90")
    col3.metric("Positive F1", "0.91")

    performance_df = pd.DataFrame({
        "Class": ["Negative", "Positive"],
        "Precision": [0.91, 0.90],
        "Recall": [0.90, 0.92],
        "F1-Score": [0.90, 0.91]
    })

    st.markdown("### 📋 Classification Report")

    st.dataframe(
        performance_df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### 📚 Dataset Information")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Reviews", "50,000")
    col2.metric("Positive", "25,000")
    col3.metric("Negative", "25,000")

    st.caption(
        "Metrics are from the previously evaluated model. "
        "Test performance does not guarantee identical real-world results."
    )

    st.divider()

    st.markdown("### 📥 Export Review Data")

    history = get_history()

    if history:

        report_df = pd.DataFrame([dict(item) for item in history])

        csv_data = report_df.to_csv(index=False).encode("utf-8-sig")

        st.download_button(
            "📥 Download CSV Report",
            data=csv_data,
            file_name="CineMind_AI_Review_Report.csv",
            mime="text/csv",
            use_container_width=True
        )

    else:
        st.info("Analyze reviews to create a downloadable report.")


# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    CINEMIND AI · POWERED BY TF-IDF & LOGISTIC REGRESSION<br>
    Built with Python, Streamlit and SQLite<br>
    © 2026 CineMind AI
</div>
""", unsafe_allow_html=True)
