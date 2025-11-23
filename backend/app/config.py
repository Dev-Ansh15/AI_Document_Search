import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# --- Embedding Models ---
EMBEDDING_MODELS = {
    "BGE": "BAAI/bge-base-en-v1.5",
    "all-MiniLM": "sentence-transformers/all-MiniLM-L6-v2"
}

EMBEDDING_DIMENSIONS = {
    "BGE": 768,
    "all-MiniLM": 384
}

# --- Vector Databases ---
VECTOR_DBS = ["Weaviate", "Redis", "Pinecone", "Faiss"]

# --- Large Language Models (LLMs) ---
# Maps display name to the actual Ollama model name
LLM_MODELS = {
    "Llama 3 (8B)": "llama3:8b",
    "GPT-J (6B)": "gpt2", # Using gpt2 as a lightweight placeholder
    "Phi-3 Mini": "phi3:mini"
}

# --- Database Connection ---
WEAVIATE_URL = "http://localhost:8080"
REDIS_HOST = "localhost"
REDIS_PORT = 6379

# --- New Configs ---
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
FAISS_INDEX_PATH = "./faiss_indexes" # Path to store local FAISS files

# --- Ollama Config ---
OLLAMA_BASE_URL = "http://localhost:11434"
