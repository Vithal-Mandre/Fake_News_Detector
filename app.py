
import streamlit as st
import joblib
import sklearn

# Page configuration
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="centered"
)

# Load trained model
@st.cache_resource
def load_model():
    bundle = joblib.load("fake_news_model.pkl")

    model = bundle["model"]

    if bundle["sklearn_version"] != sklearn.__version__:
        st.warning(
            "Scikit-learn version differs from training version."
        )

    return model

model = load_model()

# Heading
st.title("📰 Fake News Detector")

st.write(
    "Enter a news headline or article "
    "to check the model's prediction."
)

# Input box
news = st.text_area(
    "Enter News Content Here:",
    height=200,
    placeholder="Paste your news article..."
)

# Prediction button
if st.button("Detect News", type="primary"):

    if len(news.strip()) < 20:
        st.warning("Please enter a longer news article.")

    else:
        prediction = model.predict([news])[0]
        probabilities = model.predict_proba([news])[0]

        if prediction == 0:
            st.error("⚠️ Prediction: FAKE NEWS")
            confidence = probabilities[0]

        else:
            st.success("✅ Prediction: REAL NEWS")
            confidence = probabilities[1]

        st.metric(
            "Model Confidence",
            f"{confidence * 100:.2f}%"
        )

        st.caption(
            "This is an ML prediction based on training data, "
            "not independent verification of the news."
        )
