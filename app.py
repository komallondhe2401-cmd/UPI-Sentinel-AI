
import streamlit as st
import requests
from pathlib import Path

import os

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

try:
    API_URL = st.secrets.get("API_URL", API_URL)
except Exception:
    pass

API_URL = API_URL.rstrip("/")
# Page configuration
st.set_page_config(
    page_title="UPI Sentinel AI",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ UPI Sentinel AI")

st.markdown(
    """
    **Intelligent UPI Fraud Detection and Investigation Platform**

    Detect suspicious transaction patterns using Machine Learning,
    Graph Analytics and Generative AI.
    """
)

st.divider()

st.info(
    "Enter a transaction ID to predict suspicious activity "
    "and generate an AI-powered investigation."
)

# Transaction ID input
transaction_id = st.text_input(
    "Transaction ID",
    placeholder="Example: TXN0009598"
)

# Analyze transaction
if st.button("Analyze Transaction", type="primary"):

    if not transaction_id.strip():
        st.warning("Please enter a transaction ID.")

    else:
        try:
            # 1. Generate ML prediction
            with st.spinner("Generating ML prediction..."):

                prediction_response = requests.get(
                    f"{API_URL}/transactions/{transaction_id}/predict",
                    timeout=60
                )

                prediction_response.raise_for_status()

                prediction_data = prediction_response.json()["data"]

            # Display transaction details
            with st.expander("View Transaction Details"):
                details_response = requests.get(
                    f"{API_URL}/transactions/{transaction_id}/details",
                    timeout=60
                )

                if details_response.status_code == 200:
                    st.json(details_response.json()["data"])
                else:
                    st.warning("Transaction details could not be loaded.")
            st.markdown("## ML Prediction")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Prediction",
                prediction_data["prediction"]
            )

            col2.metric(
                "Suspicious Probability",
                f'{prediction_data["suspicious_probability"]}%'
            )

            col3.metric(
                "Model",
                prediction_data["model"]
            )

            st.caption(prediction_data["label_note"])

            # Risk probability visualization
            st.markdown("### Suspicious Risk Score")

            risk_probability = prediction_data["suspicious_probability"]

            st.progress(
                int(risk_probability),
                text=f"Suspicious Probability: {risk_probability}%"
            )

            if prediction_data["prediction"] == "Suspicious":
                st.warning("This transaction is flagged as suspicious by the ML model.")
            else:
                st.success("This transaction is classified as normal by the ML model.")

            # 2. Generate AI investigation
            with st.spinner(
                "Generating AI investigation using Gemini and RAG..."
            ):

                investigation_response = requests.get(
                    f"{API_URL}/transactions/{transaction_id}/investigate",
                    timeout=180
                )

                investigation_response.raise_for_status()

                investigation_data = investigation_response.json()

            # 3. Display AI investigation
            st.markdown("## AI Investigation")

            # Investigation status
            if prediction_data["prediction"] == "Suspicious":
                st.error("🚨 Investigation Required – Suspicious Activity Detected")
            else:
                st.success("✅ Low Risk Classification – No Suspicious Pattern Flagged")

            st.caption(
                "This status is based on the ML model's prediction, "
                "not independently confirmed financial fraud."
            )


            investigation_text = investigation_data["investigation"]

            st.markdown(investigation_text)

            # 4. Download investigation report
            report_path = investigation_data["report_path"]

            report_file = Path(report_path)

            if report_file.exists():

                report_content = report_file.read_text(
                    encoding="utf-8"
                )

                st.download_button(
                    label="📥 Download Investigation Report",
                    data=report_content,
                    file_name=f"investigation_{transaction_id}.md",
                    mime="text/markdown",
                    key=f"download_{transaction_id}"
                )

            else:
                st.warning(
                    f"Investigation report file not found: {report_path}"
                )

            st.success(
                "Investigation completed successfully!"
            )

        except requests.exceptions.HTTPError as error:
            st.error(f"API returned an error: {error}")

        except requests.exceptions.ConnectionError:
            st.error(
                "Cannot connect to FastAPI. "
                "Please make sure the backend server is running."
            )

        except requests.exceptions.Timeout:
            st.error(
                "The request timed out. Please try again."
            )

        except requests.exceptions.RequestException:
            st.error("Unable to communicate with the backend. Please check whether FastAPI is running.")

        except Exception as error:
            st.error("Something went wrong while analyzing the transaction.")
            st.exception(error)