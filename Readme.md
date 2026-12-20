# 🛡️ UPI Sentinel AI
### Intelligent UPI Fraud Detection and Investigation Platform

UPI Sentinel AI is an AI-powered transaction analysis platform that combines Machine Learning, Graph Analytics, and Generative AI to identify suspicious UPI transaction patterns and assist with transaction investigations.

## 🚀 Key Features

- **Machine Learning:** XGBoost and LightGBM models for suspicious transaction classification.
- **Hyperparameter Optimization:** Optuna-based model tuning.
- **Explainable AI:** SHAP-based feature importance and model explainability.
- **Graph Analytics:** NetworkX and Neo4j for analyzing sender-receiver relationships and transaction patterns.
- **Graph-Enhanced Prediction:** XGBoost model incorporating historical graph features.
- **Generative AI:** Gemini-powered transaction investigation and explanations.
- **RAG:** FAISS vector database and MiniLM embeddings for retrieving investigation knowledge.
- **REST API:** FastAPI backend for prediction and investigation services.
- **Interactive Dashboard:** Streamlit frontend for transaction analysis.
- **Report Generation:** Downloadable AI-assisted investigation reports.

## 🧰 Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | XGBoost, LightGBM, Scikit-learn |
| Optimization | Optuna |
| Explainable AI | SHAP |
| Graph Analytics | NetworkX, Neo4j |
| Generative AI | Google Gemini |
| RAG | LangChain, FAISS, Hugging Face |
| Embeddings | all-MiniLM-L6-v2 |
| Backend | FastAPI, Uvicorn |
| Frontend | Streamlit |
| API Communication | REST API |

## 🏗️ System Architecture

1. Transaction dataset is loaded and processed.
2. Machine Learning models classify suspicious transaction patterns.
3. Graph Analytics extracts historical sender-receiver relationship features.
4. Graph-enhanced XGBoost generates transaction predictions.
5. RAG retrieves relevant investigation knowledge from the knowledge base.
6. Gemini generates an AI-assisted investigation.
7. FastAPI exposes prediction and investigation endpoints.
8. Streamlit displays results and allows investigation report downloads.

## 📂 Project Structure

```text
UPI-Sentinel-AI/
│
├── Dataset/
│   ├── upi_transaction.csv
│   └── upi_transaction_with_graph_features.csv
│
├── Model/
│   ├── xgboost_optuna_tuned.joblib
│   ├── lightgbm_optuna_tuned.joblib
│   ├── xgboost_graph_enhanced.joblib
│   └── faiss_knowledge_index/
│
├── knowledge_base/
│   └── upi_investigation_guide.txt
│
├── reports/
│   ├── investigations/
│   └── PHASE_2_GRAPH_ANALYTICS_REPORT.md
│
├── src/
│   ├── api/
│   ├── genai/
│   └── graph/
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/komallondhe2401-cmd/AI-Powered-UPI-Fraud-Detection-Investigation-System.git
cd AI-Powered-UPI-Fraud-Detection-Investigation-System
```

### 2. Create a virtual environment

```bash
python -m venv venv312
```

Activate it on Windows:

```powershell
.\venv312\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Never upload your API key to GitHub.

### 5. Start the FastAPI backend

```bash
python -m uvicorn src.api.main:app --reload
```

API documentation:

`http://127.0.0.1:8000/docs`

### 6. Start the Streamlit dashboard

Open another terminal, activate the same environment, and run:

```bash
streamlit run app.py
```

## 📊 Model Evaluation

The graph-enhanced XGBoost model achieved the following results on the chronological test split:

| Metric | Score |
|---|---:|
| Precision | 1.0000 |
| Recall | 0.9381 |
| F1-Score | 0.9681 |
| ROC-AUC | 0.9997 |
| Average Precision | 0.9955 |

These results measure prediction of the dataset's synthetic `is_suspicious` label. They do not establish real-world fraud detection accuracy.

## ⚠️ Important Disclaimer

This project is an educational and portfolio prototype. Its dataset contains synthetic suspicious-activity labels. A suspicious prediction is not proof of financial fraud, and a normal prediction does not guarantee that a transaction is safe. All investigation findings require independent human verification.

## 👩‍💻 Author

**Komal Londhe**

Final-Year Computer Engineering Student  
DBATU Lonere | 2027 Batch

GitHub: [komallondhe2401-cmd](https://github.com/komallondhe2401-cmd)
