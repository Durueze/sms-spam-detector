from pathlib import Path
import json
import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "sms_spam_model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

st.set_page_config(page_title="SMS Spam Detector", page_icon="📩", layout="centered")
st.title("📩 SMS Spam Detector")
st.write("Paste a text message below to check whether the trained machine-learning model classifies it as spam or legitimate (ham).")
st.caption("The app uses TF-IDF text features and a saved scikit-learn classifier.")

if not MODEL_PATH.exists():
    st.error("The trained model is missing. Run `python train_model.py` locally, then commit the generated `models/` folder to GitHub.")
    st.stop()

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)
model = load_model()
message = st.text_area("Your SMS message", placeholder="Example: Congratulations! You have won a prize. Call now...", height=160)
if st.button("Check message", type="primary", use_container_width=True):
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        prediction = model.predict([message])[0]
        probabilities = model.predict_proba([message])[0]
        classes = list(model.classes_)
        confidence = float(probabilities[classes.index(prediction)])
        if prediction == "spam":
            st.error("🚨 The model classifies this message as SPAM.")
        else:
            st.success("✅ The model classifies this message as NOT SPAM (ham).")
        st.metric("Model confidence", f"{confidence:.1%}")
        st.progress(confidence)
        st.caption("Confidence is the model's predicted class probability, not a guarantee that the message is safe.")

if METRICS_PATH.exists():
    metrics = json.loads(METRICS_PATH.read_text())
    st.divider()
    st.subheader("Model evaluation on the held-out test set")
    st.write(f"Selected model: **{metrics.get('best_model', 'Not available')}**")
    selected = metrics.get("results", {}).get(metrics.get("best_model", ""), {})
    a, b, c = st.columns(3)
    if "spam_precision" in selected:
        a.metric("Spam precision", f"{selected['spam_precision']:.1%}")
        b.metric("Spam recall", f"{selected['spam_recall']:.1%}")
        c.metric("Accuracy", f"{selected['accuracy']:.1%}")
    if "confusion_matrix" in selected:
        st.caption("Confusion matrix — rows are actual labels; columns are predicted labels. Order: ham, spam.")
        st.dataframe({"Predicted ham": selected["confusion_matrix"][0], "Predicted spam": selected["confusion_matrix"][1]}, use_container_width=True)
