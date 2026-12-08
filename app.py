import numpy as np
import pandas as pd
import joblib
import streamlit as st
from tensorflow import keras

st.set_page_config(page_title="Attack Classifier", page_icon="🛡️", layout="wide")

THRESHOLD = 0.5
COMMON_PORTS = [21, 22, 25, 53, 80, 443, 445, 1433, 3306, 3389]


@st.cache_resource
def load_artifacts():
    model = keras.models.load_model("attack_model.keras")
    preprocessor = joblib.load("preprocessor.joblib")
    return model, preprocessor


def agent_type(ua):
    ua = str(ua).lower()
    for name in ["sqlmap", "zgrab", "curl", "python-requests", "python-urllib"]:
        if name in ua:
            return name
    return "browser"


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Same feature engineering as the notebook."""
    X = pd.DataFrame(index=raw.index)
    X["src_port"] = raw["src_port"]
    X["protocol"] = raw["protocol"]
    X["is_internal_traffic"] = raw["is_internal_traffic"].astype(int)
    X["has_url"] = raw["url"].notna().astype(int)
    X["url_length"] = raw["url"].fillna("").str.len()
    X["agent_type"] = raw["user_agent"].apply(agent_type)
    X["log_bytes_sent"] = np.log1p(raw["bytes_sent"])
    X["log_bytes_received"] = np.log1p(raw["bytes_received"])
    X["log_bytes_ratio"] = X["log_bytes_sent"] - X["log_bytes_received"]
    X["dst_port_group"] = raw["dst_port"].apply(
        lambda p: str(p) if p in COMMON_PORTS else "other"
    )
    return X


def predict(raw: pd.DataFrame, model, preprocessor) -> np.ndarray:
    X = build_features(raw)
    X_p = preprocessor.transform(X).astype("float32")
    return model.predict(X_p, verbose=0).ravel()


model, preprocessor = load_artifacts()

st.title("🛡️ Network Traffic Attack Classifier")
st.caption("Predicts whether a network request is an attack or benign traffic.")

tab_single, tab_batch = st.tabs(["Single request", "Batch (CSV)"])


with tab_single:
    c1, c2 = st.columns(2)
    with c1:
        protocol = st.selectbox("Protocol", ["TCP", "UDP", "ICMP"])
        src_port = st.number_input("Source port", 0, 65535, 51165)
        dst_port = st.number_input("Destination port", 0, 65535, 443)
        is_internal = st.checkbox("Internal traffic", value=False)
    with c2:
        bytes_sent = st.number_input("Bytes sent", 0, value=5000)
        bytes_received = st.number_input("Bytes received", 0, value=12000)
        user_agent = st.text_input(
            "User agent",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        )
        url = st.text_input("URL (optional)", "https://webmail.corp/login?id=385071")

    if st.button("Classify", type="primary"):
        raw = pd.DataFrame([{
            "src_port": src_port,
            "dst_port": dst_port,
            "protocol": protocol,
            "bytes_sent": bytes_sent,
            "bytes_received": bytes_received,
            "user_agent": user_agent,
            "url": url if url.strip() else np.nan,
            "is_internal_traffic": is_internal,
        }])
        prob = float(predict(raw, model, preprocessor)[0])

        if prob > THRESHOLD:
            st.error(f"⚠️ Likely ATTACK (probability {prob:.1%})")
        else:
            st.success(f"✅ Likely BENIGN (attack probability {prob:.1%})")
        st.progress(min(max(prob, 0.0), 1.0))


with tab_batch:
    st.write(
        "Upload a CSV with columns: `src_port, dst_port, protocol, bytes_sent, "
        "bytes_received, user_agent, url, is_internal_traffic`."
    )
    file = st.file_uploader("CSV file", type="csv")
    if file is not None:
        raw = pd.read_csv(file)
        required = ["src_port", "dst_port", "protocol", "bytes_sent",
                    "bytes_received", "user_agent", "url", "is_internal_traffic"]
        missing = [c for c in required if c not in raw.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            probs = predict(raw, model, preprocessor)
            out = raw.copy()
            out["attack_probability"] = probs
            out["prediction"] = np.where(probs > THRESHOLD, "attack", "benign")

            m1, m2, m3 = st.columns(3)
            m1.metric("Rows", len(out))
            m2.metric("Flagged as attack", int((probs > THRESHOLD).sum()))
            m3.metric("Flag rate", f"{(probs > THRESHOLD).mean():.1%}")

            st.dataframe(out.sort_values("attack_probability", ascending=False),
                         use_container_width=True)
            st.download_button("Download results", out.to_csv(index=False),
                               "predictions.csv", "text/csv")