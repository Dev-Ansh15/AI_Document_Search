# backend/app/services/embedding_service.py
from sentence_transformers import SentenceTransformer
from ..config import EMBEDDING_MODELS
import logging

logger = logging.getLogger(__name__)

# Cache for loaded models to avoid reloading them
MODEL_CACHE = {}

def get_embedding_model(model_name: str) -> SentenceTransformer:
    """Loads a sentence-transformer model from cache or downloads it."""
    if model_name not in EMBEDDING_MODELS:
        raise ValueError(f"Unknown embedding model: {model_name}")

    model_id = EMBEDDING_MODELS[model_name]
    if model_id in MODEL_CACHE:
        logger.info(f"Loading embedding model '{model_id}' from cache.")
        return MODEL_CACHE[model_id]
    else:
        logger.info(f"Downloading and loading embedding model '{model_id}'. This may take a while...")
        model = SentenceTransformer(model_id)
        MODEL_CACHE[model_id] = model
        return model