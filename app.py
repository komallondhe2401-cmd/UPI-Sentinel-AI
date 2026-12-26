import os
from pathlib import Path
from urllib.parse import quote

import requests
import streamlit as st
import streamlit.components.v1 as components

from src.genai.graph_visualizer import create_transaction_graph


# --------------------------------------------------
# Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="UPI Sentinel AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
try:
    API_URL = st.secrets.get("API_URL", API_URL)
except Exception:
    pass
API_URL = API_URL.rstrip("/")


# --------------------------------------------------
# Dark fintech theme
# --------------------------------------------------

st.markdown(
    """
    <style>
    :root {
        --bg: #08111f;
        --panel: #101e32;
        --panel-soft: #142640;
        --border: #263c59;
        --text: #e8f0fb;
        --muted: #9db0c9;
        --blue: #60a5fa;
        --cyan: #22d3ee;
    }

    .stApp {
        background:
            radial-gradient(circle at 12% 0%, rgba(37, 99, 235, .13), transparent 28%),
            linear-gradient(135deg, #08111f 0%, #0d192b 55%, #091321 100%);
        color: var(--text);
    }

    .block-container {
        max-width: 1450px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3, h4 {
        color: #f3f7ff !important;
        letter-spacing: -0.02em;
    }

    p, label, .stMarkdown, [data-testid="stCaptionContainer"] {
        color: #c2d0e2;
    }

    [data-testid="stSidebar"] {
        background: #08111f;
        border-right: 1px solid #20344f;
    }

    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #142640, #101d30);
        border: 1px solid #2a4262;
        border-radius: 15px;
        padding: 18px 20px;
        min-height: 116px;
    }

    [data-testid="stMetricLabel"] {
        color: #a9bdd6 !important;
    }

    [data-testid="stMetricValue"] {
        color: #8bc4ff !important;
        font-weight: 750;
    }

    .stTextInput input {
        background: #0e1b2d !important;
        color: #f8fbff !important;
        border: 1px solid #355477 !important;
        border-radius: 11px !important;
        min-height: 46px;
    }

    /* Make the transaction ID placeholder clearly visible */
    .stTextInput input::placeholder {
        color: #9ca3af !important;
        opacity: 1 !important;
    }

    /* Black text on a light surface keeps status messages readable */
    .black-status-message,
    .black-status-message p {
        color: #000000 !important;
        background: #f3f4f6 !important;
        font-weight: 650;
        border-radius: 10px;
        padding: 10px 14px;
        margin: 8px 0;
    }

    .network-zoom-controls {
        position: fixed;
        top: 14px;
        right: 14px;
        z-index: 99999;
        display: flex;
        gap: 8px;
        font-family: Arial, sans-serif;
    }

    .network-zoom-controls button {
        width: 42px;
        height: 42px;
        border: 1px solid #64748b;
        border-radius: 9px;
        background: #ffffff;
        color: #111827;
        font-size: 24px;
        font-weight: 700;
        cursor: pointer;
        box-shadow: 0 2px 8px rgba(0,0,0,.25);
    }

    .network-zoom-controls button:hover {
        background: #e5e7eb;
    }

    .stTextInput input:focus {
        border-color: #38bdf8 !important;
        box-shadow: 0 0 0 1px #38bdf8 !important;
    }

    .stButton > button {
        background: linear-gradient(100deg, #2563eb, #0891b2);
        color: #ffffff !important;
        border: 0;
        border-radius: 11px;
        min-height: 46px;
        font-weight: 700;
        transition: all .18s ease;
    }

    .stButton > button:hover {
        background: linear-gradient(100deg, #1d4ed8, #0e7490);
        border: 0;
        transform: translateY(-1px);
    }

    .stDownloadButton > button {
        background: #142b48;
        color: #bfdbfe !important;
        border: 1px solid #3b82f6;
        border-radius: 10px;
        font-weight: 650;
    }

    [data-testid="stExpander"], [data-testid="stTabs"] {
        border-color: #263c59;
    }

    [data-testid="stExpander"] {
        background: rgba(16, 30, 50, .72);
        border-radius: 13px;
    }

    [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 1px solid #263c59;
    }

    button[data-baseweb="tab"] {
        color: #a9bdd6;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        color: #93c5fd;
    }

    hr {
        border-color: #263c59 !important;
    }

    [data-testid="stAlert"] {
        border-radius: 12px;
    }

    .hero {
        position: relative;
        overflow: hidden;
        background: linear-gradient(115deg, #142b49 0%, #10223b 55%, #12334b 100%);
        border: 1px solid #2b4b70;
        border-radius: 22px;
        padding: 32px 34px;
        margin: 4px 0 24px 0;
    }

    .hero:after {
        content: "";
        position: absolute;
        width: 260px;
        height: 260px;
        right: -90px;
        top: -125px;
        border-radius: 50%;
        background: rgba(34, 211, 238, .10);
        filter: blur(2px);
    }

    .eyebrow {
        color: #7dd3fc;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 2.8px;
        margin-bottom: 11px;
    }

    .hero-title {
        color: #ffffff;
        font-size: clamp(29px, 4vw, 40px);
        line-height: 1.15;
        font-weight: 800;
        letter-spacing: -1.2px;
        margin-bottom: 10px;
    }

    .hero-copy {
        color: #c4d4e8;
        font-size: 15px;
        line-height: 1.7;
        max-width: 780px;
    }

    .tag-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 20px;
    }

    .tech-tag {
        display: inline-block;
        color: #bfdbfe;
        background: rgba(30, 64, 105, .78);
        border: 1px solid rgba(96, 165, 250, .25);
        border-radius: 30px;
        padding: 6px 11px;
        font-size: 10px;
        font-weight: 750;
        letter-spacing: .8px;
    }

    .section-kicker {
        color: #7dd3fc;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 2px;
        margin-bottom: 5px;
    }

    .section-title {
        color: #f3f7ff;
        font-size: 22px;
        font-weight: 750;
        margin-bottom: 5px;
    }

    .section-copy {
        color: #9db0c9;
        font-size: 13px;
        margin-bottom: 15px;
    }

    .result-banner {
        border-radius: 14px;
        padding: 16px 19px;
        margin: 8px 0 16px 0;
        border: 1px solid;
    }

    .result-suspicious {
        background: rgba(127, 29, 29, .20);
        border-color: #9f454d;
    }

    .result-normal {
        background: rgba(6, 95, 70, .18);
        border-color: #24785f;
    }

    .result-title {
        color: #f8fafc;
        font-size: 16px;
        font-weight: 750;
        margin-bottom: 4px;
    }

    .result-subtitle {
        color: #bdcce0;
        font-size: 12px;
    }

    .small-note {
        color: #8fa5c0;
        font-size: 11px;
        line-height: 1.55;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# Hero header
# --------------------------------------------------

st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">AI-POWERED FINANCIAL SECURITY</div>
        <div class="hero-title">🛡️ UPI Sentinel AI</div>
        <div class="hero-copy">
            Intelligent UPI transaction analysis and investigation.
            Bringing together Machine Learning, Graph Analytics and
            Generative AI to examine suspicious transaction patterns.
        </div>
        <div class="tag-row">
            <span class="tech-tag">MACHINE LEARNING</span>
            <span class="tech-tag">SHAP EXPLAINABILITY</span>
            <span class="tech-tag">GRAPH ANALYTICS</span>
            <span class="tech-tag">GENERATIVE AI</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# Transaction input
# --------------------------------------------------

st.markdown(
    """
    <div class="section-kicker">TRANSACTION INTELLIGENCE</div>
    <div class="section-title">Analyze a transaction</div>
    <div class="section-copy">
        Enter a transaction ID to generate a model prediction,
        inspect contributing features and review an AI investigation.
    </div>
    """,
    unsafe_allow_html=True,
)

input_col, button_col = st.columns([4, 1], vertical_alignment="bottom")

with input_col:
    transaction_id = st.text_input(
        "Transaction ID",
        placeholder="Example: TXN0009598",
        label_visibility="collapsed",
        key="transaction_id_input",
    )

with button_col:
    analyze_button = st.button(
        "🔍 Analyze transaction",
        type="primary",
        use_container_width=True,
    )

st.markdown(
    '<div class="small-note">Demo environment · Uses the project dataset and configured API.</div>',
    unsafe_allow_html=True,
)


# --------------------------------------------------
# Analyze transaction
# --------------------------------------------------

if analyze_button:
    cleaned_transaction_id = transaction_id.strip()

    if not cleaned_transaction_id:
        st.warning("Please enter a transaction ID.")
    else:
        encoded_id = quote(cleaned_transaction_id, safe="")

        try:
            # 1. ML prediction
            with st.spinner("Running the machine-learning prediction..."):
                prediction_response = requests.get(
                    f"{API_URL}/transactions/{encoded_id}/predict",
                    timeout=90,
                )
                prediction_response.raise_for_status()
                prediction_data = prediction_response.json()["data"]

            prediction = prediction_data["prediction"]
            suspicious_probability = float(
                prediction_data["suspicious_probability"]
            )
            suspicious_probability = max(
                0.0, min(100.0, suspicious_probability)
            )

            st.divider()

            st.markdown(
                """
                <div class="section-kicker">MODEL OUTPUT</div>
                <div class="section-title">Transaction assessment</div>
                <div class="section-copy">
                    Prediction generated by the graph-enhanced XGBoost model.
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Result status banner
            if prediction == "Suspicious":
                st.markdown(
                    """
                    <div class="result-banner result-suspicious">
                        <div class="result-title">⚠️ Suspicious pattern flagged</div>
                        <div class="result-subtitle">
                            The model classified this transaction as suspicious.
                            This is a model prediction, not confirmed financial fraud.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    """
                    <div class="result-banner result-normal">
                        <div class="result-title">✓ No suspicious pattern flagged</div>
                        <div class="result-subtitle">
                            The model classified this transaction as normal.
                            This does not guarantee that the transaction is risk-free.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            metric1, metric2, metric3 = st.columns(3)
            metric1.metric("Model prediction", prediction)
            metric2.metric(
                "Suspicious-label probability",
                f"{suspicious_probability:.2f}%",
            )
            metric3.metric("Model", prediction_data.get("model", "N/A"))

            st.progress(
                int(round(suspicious_probability)),
                text=f"Model probability for the suspicious class: {suspicious_probability:.2f}%",
            )

            st.caption(prediction_data.get("label_note", ""))

            # Transaction details
            with st.expander("▸ View transaction details"):
                with st.spinner("Loading transaction details..."):
                    details_response = requests.get(
                        f"{API_URL}/transactions/{encoded_id}/details",
                        timeout=60,
                    )

                if details_response.status_code == 200:
                    details_data = details_response.json().get("data", {})
                    st.json(details_data)
                else:
                    st.info("Transaction details could not be loaded.")

            # 2. SHAP, network and investigation
            shap_tab, network_tab, investigation_tab = st.tabs(
                [
                    "🔍 Explainable AI",
                    "🌐 Transaction network",
                    "✨ AI investigation",
                ]
            )

            with shap_tab:
                st.markdown("#### Why did the model make this prediction?")
                explanation = prediction_data.get("explanation", {})
                top_features = explanation.get("top_features", [])

                if top_features:
                    import pandas as pd

                    shap_rows = []
                    for feature in top_features:
                        raw_name = str(feature.get("feature", "Unknown"))
                        feature_name = (
                            raw_name
                            .replace("numeric__", "")
                            .replace("categorical__", "")
                            .replace("_", " ")
                            .title()
                        )
                        shap_rows.append(
                            {
                                "Feature": feature_name,
                                "SHAP contribution": float(
                                    feature.get("shap_value", 0.0)
                                ),
                                "Impact": feature.get("impact", "Not specified"),
                            }
                        )

                    shap_df = pd.DataFrame(shap_rows)
                    st.bar_chart(
                        shap_df.set_index("Feature")[["SHAP contribution"]],
                        horizontal=True,
                    )
                    st.dataframe(
                        shap_df,
                        use_container_width=True,
                        hide_index=True,
                    )
                    st.caption(
                        "Positive SHAP values push the model towards the suspicious "
                        "class; negative values push it towards the normal class. "
                        "These are raw model contributions (log-odds), not percentage "
                        "point changes."
                    )
                else:
                    st.markdown(
                        '<div class="black-status-message">'
                        'SHAP explanation is not available for this transaction.'
                        '</div>',
                        unsafe_allow_html=True,
                    )

            with network_tab:
                st.markdown("#### Connected account activity")
                try:
                    with st.spinner("Building the transaction network..."):
                        graph_path = create_transaction_graph(
                            cleaned_transaction_id
                        )

                    with open(graph_path, "r", encoding="utf-8") as graph_file:
                        graph_html = graph_file.read()

                    # Add visible zoom controls inside the graph iframe.
                    zoom_controls = '''
                    <style>
                      .network-zoom-controls {
                        position: fixed; top: 14px; right: 14px; z-index: 999999;
                        display: flex; gap: 8px; font-family: Arial, sans-serif;
                      }
                      .network-zoom-controls button {
                        width: 42px; height: 42px; border: 1px solid #64748b;
                        border-radius: 9px; background: #ffffff; color: #111827;
                        font-size: 24px; font-weight: 700; cursor: pointer;
                        box-shadow: 0 2px 8px rgba(0,0,0,.25);
                      }
                      .network-zoom-controls button:hover { background: #e5e7eb; }
                    </style>
                    <div class="network-zoom-controls">
                      <button id="graph-zoom-in" type="button" title="Zoom in">+</button>
                      <button id="graph-zoom-out" type="button" title="Zoom out">−</button>
                      <button id="graph-zoom-reset" type="button" title="Reset zoom">⟲</button>
                    </div>
                    <script>
                      (function () {
                        function getGraphNetwork() {
                          return window.network || (typeof network !== "undefined" ? network : null);
                        }
                        function changeZoom(factor) {
                          var graph = getGraphNetwork();
                          if (!graph || typeof graph.getScale !== "function") return;
                          var scale = graph.getScale();
                          graph.moveTo({
                            scale: Math.max(0.1, Math.min(4, scale * factor)),
                            animation: { duration: 200, easingFunction: "easeInOutQuad" }
                          });
                        }
                        function resetZoom() {
                          var graph = getGraphNetwork();
                          if (graph && typeof graph.fit === "function") {
                            graph.fit({ animation: { duration: 250, easingFunction: "easeInOutQuad" } });
                          }
                        }
                        document.getElementById("graph-zoom-in").addEventListener("click", function () {
                          changeZoom(1.25);
                        });
                        document.getElementById("graph-zoom-out").addEventListener("click", function () {
                          changeZoom(0.8);
                        });
                        document.getElementById("graph-zoom-reset").addEventListener("click", resetZoom);
                      })();
                    </script>
                    '''
                    if "</body>" in graph_html.lower():
                        body_end = graph_html.lower().rfind("</body>")
                        graph_html = graph_html[:body_end] + zoom_controls + graph_html[body_end:]
                    else:
                        graph_html += zoom_controls

                    components.html(
                        graph_html,
                        height=650,
                        scrolling=True,
                    )
                    st.caption(
                        "Explore the connected accounts by zooming, dragging nodes "
                        "and hovering over transaction connections."
                    )
                except Exception as graph_error:
                    st.warning(
                        f"Transaction network visualization is unavailable: {graph_error}"
                    )

            with investigation_tab:
                st.markdown("#### AI-generated investigation")
                with st.spinner(
                    "Generating the investigation using Gemini and RAG..."
                ):
                    investigation_response = requests.get(
                        f"{API_URL}/transactions/{encoded_id}/investigate",
                        timeout=180,
                    )
                    investigation_response.raise_for_status()
                    investigation_data = investigation_response.json()

                investigation_text = investigation_data.get(
                    "investigation",
                    "The investigation response did not contain a summary.",
                )
                st.markdown(investigation_text)

                report_content = investigation_data.get("report_content")
                if report_content:
                    st.download_button(
                        label="📥 Download investigation report",
                        data=report_content,
                        file_name=f"investigation_{cleaned_transaction_id}.md",
                        mime="text/markdown",
                        key=f"download_{cleaned_transaction_id}",
                    )
                else:
                    st.info("The investigation report is not available.")

            st.markdown(
                '<div class="black-status-message">'
                'Transaction analysis completed.'
                '</div>',
                unsafe_allow_html=True,
            )

        except requests.exceptions.HTTPError as error:
            response = getattr(error, "response", None)
            if response is not None:
                try:
                    detail = response.json().get("detail", response.text)
                except Exception:
                    detail = response.text
                st.error(f"API error: {detail}")
            else:
                st.error(f"API returned an error: {error}")

        except requests.exceptions.ConnectionError:
            st.error(
                "Cannot connect to FastAPI. Check that the backend is running "
                "and API_URL is configured correctly."
            )

        except requests.exceptions.Timeout:
            st.error(
                "The request timed out. The backend may be starting or processing "
                "the investigation. Please try again."
            )

        except requests.exceptions.RequestException as error:
            st.error(f"Unable to communicate with the backend: {error}")

        except Exception as error:
            st.error("Something went wrong while analyzing the transaction.")
            st.exception(error)
