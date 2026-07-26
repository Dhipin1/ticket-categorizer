import joblib
import pandas as pd
import streamlit as st
from utils import routing_decision

st.set_page_config(page_title="Ticket Categorizer", layout="centered")

@st.cache_resource
def load_bundle(path):
    return joblib.load(path)

st.title("Auto Email / Ticket Categorizer (Demo)")

model_path = st.sidebar.text_input("Model path", "models/ticket_model.joblib")
bundle = load_bundle(model_path)
model = bundle["pipeline"]
default_threshold = float(bundle.get("threshold", 0.60))

threshold = st.sidebar.slider("Human review threshold", 0.0, 1.0, default_threshold, 0.01)

text = st.text_area("Paste ticket (subject + body)", height=160)

if st.button("Categorize"):
    if not text.strip():
        st.warning("Please enter ticket text.")
    else:
        prob = model.predict_proba([text])[0]
        pred = model.classes_[prob.argmax()]
        conf = float(prob.max())

        route, prio = routing_decision(pred, conf, threshold, text)

        st.subheader("Result")
        st.write(f"**Predicted category:** {pred}")
        st.write(f"**Confidence:** {conf:.2f}")
        st.write(f"**Routing decision:** {route}")
        st.write(f"**Priority:** {prio}")

        st.subheader("Probabilities")
        dfp = pd.DataFrame({"class": model.classes_, "prob": prob}).sort_values("prob", ascending=False)
        st.dataframe(dfp, use_container_width=True)