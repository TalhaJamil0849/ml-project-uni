"""Streamlit UI for Roman Urdu sentiment classifier.

Calls the FastAPI backend at API_URL. Run with:
    streamlit run src/ui/app.py
"""
import os

import requests
import streamlit as st

API_URL = os.environ.get("SENTIMENT_API_URL", "http://localhost:8000")

LABEL_COLORS = {
    "POSITIVE": "#22c55e",
    "NEUTRAL": "#94a3b8",
    "NEGATIVE": "#ef4444",
}
EXAMPLES = [
    "yaar bohot acha laga ye dish, dil khush ho gaya",
    "service bilkul bekaar hai, paise barbad",
    "kal meeting hai office mein subah 10 baje",
    "bhai is movie ne to dimag hila diya, masterpiece hai",
]

st.set_page_config(
    page_title="Roman Urdu Sentiment", page_icon=None, layout="centered"
)
st.title("Roman Urdu Sentiment Analyzer")
st.caption("XLM-RoBERTa fine-tuned on Roman Urdu social media text (3-class)")

with st.sidebar:
    st.header("Backend")
    st.code(API_URL, language=None)
    try:
        h = requests.get(f"{API_URL}/health", timeout=2).json()
        st.success(f"Connected ({h.get('device')})")
    except requests.exceptions.RequestException:
        st.error("Backend unreachable. Start FastAPI first.")

    st.header("Try an example")
    for ex in EXAMPLES:
        if st.button(ex, use_container_width=True):
            st.session_state["text"] = ex

text = st.text_area(
    "Enter Roman Urdu / code-switched text:",
    value=st.session_state.get("text", "yaar bohot acha laga ye dish"),
    height=120,
    key="text",
)

if st.button("Predict", type="primary"):
    if not text.strip():
        st.warning("Please enter some text.")
    else:
        try:
            resp = requests.post(
                f"{API_URL}/predict", json={"text": text}, timeout=10
            )
            resp.raise_for_status()
            data = resp.json()
        except requests.exceptions.RequestException as e:
            st.error(f"Request failed: {e}")
        else:
            label = data["label"]
            conf = data["confidence"]
            probs = data["probabilities"]
            color = LABEL_COLORS[label]

            st.markdown(
                f"<h2 style='color:{color}; margin-bottom:0'>{label}</h2>"
                f"<p style='color:#64748b; margin-top:4px'>"
                f"Confidence: <b>{conf*100:.1f}%</b> &nbsp; · &nbsp; "
                f"Latency: <b>{data['latency_ms']:.0f} ms</b></p>",
                unsafe_allow_html=True,
            )

            st.subheader("Class probabilities")
            for lbl in ["POSITIVE", "NEUTRAL", "NEGATIVE"]:
                p = probs[lbl]
                st.write(f"**{lbl}** — {p*100:.1f}%")
                st.progress(min(max(p, 0.0), 1.0))
