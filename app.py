import re
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

st.set_page_config(
    page_title="SupportIQ | Customer Support Intelligence",
    page_icon="🎫",
    layout="wide",
)

@st.cache_resource
def load_artifacts():
    required = {
        "model": MODEL_DIR / "supportiq_model.pkl",
        "mapping": MODEL_DIR / "intent_to_category.pkl",
        "metadata": MODEL_DIR / "supportiq_metadata.pkl",
    }
    missing = [str(path.relative_to(BASE_DIR)) for path in required.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing model artifact(s): " + ", ".join(missing)
            + ". Make sure all three files are inside the models/ folder."
        )
    model = joblib.load(required["model"])
    mapping = joblib.load(required["mapping"])
    metadata = joblib.load(required["metadata"])
    return model, mapping, metadata

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s']", " ", text)
    return text.strip()

def recommend_department(intent, category):
    text = f"{intent} {category}".lower()
    if any(w in text for w in ["payment", "refund", "invoice", "billing", "charge"]):
        return "Billing Support"
    if any(w in text for w in ["order", "delivery", "shipping", "track"]):
        return "Order & Shipping Support"
    if any(w in text for w in ["account", "password", "login", "profile"]):
        return "Account Support"
    if any(w in text for w in ["technical", "software", "website", "error"]):
        return "Technical Support"
    if any(w in text for w in ["subscription", "cancel", "plan"]):
        return "Subscription Support"
    return "General Customer Support"

def suggest_priority(message):
    text = str(message).lower()
    high_keywords = [
        "fraud", "unauthorized", "stolen", "security breach",
        "account hacked", "charged twice", "urgent"
    ]
    medium_keywords = [
        "refund", "payment", "cancel", "not working",
        "late delivery", "incorrect charge"
    ]
    if any(word in text for word in high_keywords):
        return "High"
    if any(word in text for word in medium_keywords):
        return "Medium"
    return "Low"

def analyze_ticket(message, model, mapping, threshold):
    if not isinstance(message, str) or not message.strip():
        raise ValueError("Customer message is empty.")
    cleaned = clean_text(message)
    if not cleaned:
        raise ValueError("Customer message has no usable text.")

    intent = model.predict([cleaned])[0]
    probabilities = model.predict_proba([cleaned])[0]
    confidence = float(probabilities.max())
    category = mapping.get(intent, "Other")

    return {
        "Message": message,
        "Intent": intent,
        "Category": category,
        "Department": recommend_department(intent, category),
        "Priority": suggest_priority(message),
        "Confidence (%)": round(confidence * 100, 2),
        "Status": "Human review required" if confidence < threshold * 100 else "Ready for human review",
    }

def main():
    st.title("🎫 SupportIQ")
    st.caption("AI-powered customer support ticket classification and routing")
    try:
        model, mapping, metadata = load_artifacts()
    except Exception as exc:
        st.error(f"Could not load SupportIQ model files: {exc}")
        st.stop()

    threshold = float(metadata.get("confidence_threshold", 0.60))
    threshold_percent = threshold * 100

    with st.sidebar:
        st.header("Navigation")
        page = st.radio(
            "Choose a workspace",
            ["Dashboard", "Analyze a Ticket", "Bulk CSV Analysis", "Model Information"],
        )
        st.divider()
        st.caption("SupportIQ currently analyzes tickets. It does not connect to Gmail or send replies.")

    if page == "Dashboard":
        st.subheader("Model overview")
        c1, c2, c3 = st.columns(3)
        c1.metric("Selected model", metadata.get("selected_model", "Unknown"))
        c2.metric("Test accuracy", f"{metadata.get('test_accuracy', 0) * 100:.2f}%")
        c3.metric("Test macro F1", f"{metadata.get('test_macro_f1', 0) * 100:.2f}%")
        st.info(
            "These evaluation scores are from the held-out test split of the Bitext dataset. "
            "They are not a guarantee of performance on real company emails."
        )
        st.markdown("### What SupportIQ does")
        st.markdown(
            "- Predicts the intent of a customer support message.\n"
            "- Maps the predicted intent to a ticket category.\n"
            "- Recommends a support department using predefined rules.\n"
            "- Suggests priority using predefined keyword rules.\n"
            "- Flags low-confidence predictions for human review."
        )
        st.markdown("### Quick start")
        st.write("Use **Analyze a Ticket** to test one message, or **Bulk CSV Analysis** to process many messages.")

    elif page == "Analyze a Ticket":
        st.subheader("Analyze one customer ticket")
        message = st.text_area(
            "Customer message",
            placeholder="Example: I was charged twice for my order and need a refund.",
            height=150,
        )
        if st.button("Analyze ticket", type="primary"):
            if not message.strip():
                st.warning("Enter a customer message first.")
            else:
                try:
                    result = analyze_ticket(message, model, mapping, threshold)
                    st.markdown("### Analysis result")
                    a, b, c = st.columns(3)
                    a.metric("Predicted intent", result["Intent"])
                    b.metric("Category", result["Category"])
                    c.metric("Confidence", f'{result["Confidence (%)"]:.2f}%')
                    d, e = st.columns(2)
                    d.metric("Recommended department", result["Department"])
                    e.metric("Suggested priority", result["Priority"])
                    if result["Confidence (%)"] < threshold_percent:
                        st.warning(
                            f'Low model confidence ({result["Confidence (%)"]:.2f}%). '
                            "A human should review this ticket before routing."
                        )
                    else:
                        st.success("The prediction passed the configured confidence threshold. Human review is still recommended.")
                    st.caption("Department and priority are rule-based recommendations, not ML predictions.")
                    st.json(result)
                except Exception as exc:
                    st.error(f"Could not analyze this message: {exc}")

    elif page == "Bulk CSV Analysis":
        st.subheader("Analyze multiple tickets from a CSV file")
        st.write("Upload a CSV containing a column named `message`.")
        template = pd.DataFrame({
            "message": [
                "I was charged twice for my order and need a refund.",
                "I cannot log in to my account after resetting my password.",
                "My package has not arrived and tracking has not updated.",
            ]
        })
        st.download_button(
            "Download sample CSV",
            data=template.to_csv(index=False).encode("utf-8"),
            file_name="supportiq_sample_tickets.csv",
            mime="text/csv",
        )
        uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
        if uploaded is not None:
            try:
                input_df = pd.read_csv(uploaded)
                if "message" not in input_df.columns:
                    st.error("Your CSV must contain a column named `message`.")
                else:
                    messages = input_df["message"]
                    results = []
                    errors = []
                    for index, message in messages.items():
                        if pd.isna(message) or not str(message).strip():
                            errors.append(index)
                            continue
                        try:
                            results.append(analyze_ticket(str(message), model, mapping, threshold))
                        except Exception:
                            errors.append(index)

                    result_df = pd.DataFrame(results)
                    st.metric("Successfully analyzed tickets", len(result_df))
                    st.metric("Blank or invalid rows skipped", len(errors))
                    if not result_df.empty:
                        st.dataframe(result_df, use_container_width=True, hide_index=True)
                        st.download_button(
                            "Download analyzed tickets",
                            data=result_df.to_csv(index=False).encode("utf-8-sig"),
                            file_name="supportiq_analyzed_tickets.csv",
                            mime="text/csv",
                            type="primary",
                        )
                        st.markdown("### Ticket summary")
                        x, y, z = st.columns(3)
                        x.metric("High priority", int((result_df["Priority"] == "High").sum()))
                        y.metric("Medium priority", int((result_df["Priority"] == "Medium").sum()))
                        z.metric("Low priority", int((result_df["Priority"] == "Low").sum()))
                        st.markdown("**Tickets by predicted category**")
                        st.bar_chart(result_df["Category"].value_counts())
                        st.markdown("**Tickets by recommended department**")
                        st.bar_chart(result_df["Department"].value_counts())
                    else:
                        st.warning("No valid ticket messages were found in this CSV.")
            except Exception as exc:
                st.error(f"Could not read this CSV: {exc}")

    elif page == "Model Information":
        st.subheader("Model information")
        st.write("The saved pipeline includes TF-IDF text vectorization and a Logistic Regression classifier.")
        st.json(metadata)
        st.write(f"**Number of supported intents:** {len(getattr(model, 'classes_', []))}")
        st.write(f"**Number of intent-to-category mappings:** {len(mapping)}")
        st.write(f"**Human-review threshold:** {threshold_percent:.0f}%")
        st.warning(
            "The dataset used for training is synthetic English customer-support data. "
            "Validate the model on representative real tickets before using it in a business."
        )
        st.caption("The current version does not read Gmail, store ticket history, or send customer replies.")

if __name__ == "__main__":
    main()
