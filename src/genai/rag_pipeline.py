
from pathlib import Path
from functools import lru_cache

from google.genai import types
from langchain_core.embeddings import Embeddings
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from src.genai.llm import client, generate_response

ROOT = Path(__file__).resolve().parents[2]

KNOWLEDGE_DIR = ROOT / "knowledge_base"
VECTOR_DB_DIR = ROOT / "Model" / "faiss_knowledge_index"
DOCUMENT_PATH = KNOWLEDGE_DIR / "upi_investigation_guide.txt"

EMBEDDING_MODEL = "gemini-embedding-001"


class GeminiEmbeddings(Embeddings):

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_DOCUMENT"
            )
        )

        return [embedding.values for embedding in response.embeddings]

    def embed_query(self, text: str) -> list[float]:
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=text,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_QUERY"
            )
        )

        return response.embeddings[0].values


@lru_cache(maxsize=1)
def get_embeddings():
    return GeminiEmbeddings()


def build_vector_database():
    if not DOCUMENT_PATH.exists():
        raise FileNotFoundError(
            f"Knowledge document not found: {DOCUMENT_PATH}"
        )

    loader = TextLoader(str(DOCUMENT_PATH), encoding="utf-8")
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = splitter.split_documents(documents)

    vector_db = FAISS.from_documents(
        chunks,
        get_embeddings()
    )

    VECTOR_DB_DIR.parent.mkdir(parents=True, exist_ok=True)
    vector_db.save_local(str(VECTOR_DB_DIR))

    print("GEMINI FAISS DATABASE CREATED SUCCESSFULLY")
    print(f"Documents: {len(documents)}")
    print(f"Chunks: {len(chunks)}")


@lru_cache(maxsize=1)
def load_vector_database():
    if not VECTOR_DB_DIR.exists():
        raise FileNotFoundError("FAISS index not found. Build it first.")

    return FAISS.load_local(
        str(VECTOR_DB_DIR),
        get_embeddings(),
        allow_dangerous_deserialization=True
    )


def retrieve_knowledge(question: str, k: int = 3):
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    vector_db = load_vector_database()

    results = vector_db.similarity_search(question, k=k)

    return [
        {
            "content": doc.page_content,
            "source": doc.metadata.get("source", "Unknown")
        }
        for doc in results
    ]


def answer_with_rag(question: str, k: int = 3) -> str:
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    results = retrieve_knowledge(question, k=k)

    context = "\n\n".join(
        f"Source: {item['source']}\n{item['content']}"
        for item in results
    )

    prompt = f"""
You are a UPI investigation assistant.

RETRIEVED KNOWLEDGE:
{context}

QUESTION:
{question}

Explain clearly using the retrieved knowledge.
Do not invent facts.
Distinguish suspicious activity from confirmed fraud.
Mention limitations and source filenames.
"""

    return generate_response(prompt)
