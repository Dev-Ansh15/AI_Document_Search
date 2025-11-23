import weaviate
import redis
from redis.commands.search.field import VectorField, TextField
from redis.commands.search.query import Query
from redis.commands.search.indexDefinition import IndexDefinition
import numpy as np
from typing import List
from abc import ABC, abstractmethod
from ..config import (
    WEAVIATE_URL, 
    REDIS_HOST, 
    REDIS_PORT, 
    EMBEDDING_DIMENSIONS,
    PINECONE_API_KEY,
    FAISS_INDEX_PATH
)
import logging
import uuid
import os
import pickle

# --- New Imports ---
from pinecone import Pinecone, ServerlessSpec
import faiss

logger = logging.getLogger(__name__)

# --- Abstract Base Class ---
class VectorDB(ABC):
    @abstractmethod
    def add_documents(self, texts: List[str], embeddings: List[List[float]]):
        pass

    @abstractmethod
    def search(self, query_vector: List[float]) -> str:
        pass
    
    @abstractmethod
    def close(self):
        pass

# --- Weaviate Implementation ---
class WeaviateService(VectorDB):
    def __init__(self, class_name: str):
        self.client = weaviate.Client(WEAVIATE_URL)
        self.class_name = class_name.capitalize()
        self._create_schema_if_not_exists()

    def _create_schema_if_not_exists(self):
        if not self.client.schema.exists(self.class_name):
            logger.info(f"Creating Weaviate schema for class: {self.class_name}")
            schema = {
                "class": self.class_name,
                "properties": [{"name": "content", "dataType": ["text"]}],
            }
            self.client.schema.create_class(schema)

    def add_documents(self, texts: List[str], embeddings: List[List[float]]):
        with self.client.batch as batch:
            for text, vector in zip(texts, embeddings):
                batch.add_data_object(
                    data_object={"content": text},
                    class_name=self.class_name,
                    vector=vector
                )
        logger.info(f"Added {len(texts)} documents to Weaviate.")

    def search(self, query_vector: List[float]) -> str:
        result = (
            self.client.query
            .get(self.class_name, ["content"])
            .with_near_vector({"vector": query_vector})
            .with_limit(3)
            .do()
        )
        if "data" in result and "Get" in result["data"] and self.class_name in result["data"]["Get"]:
            return " ".join([item['content'] for item in result['data']['Get'][self.class_name]])
        return "No relevant context found in Weaviate."

    def close(self):
        logger.info("Weaviate v3 client does not require explicit closing.")
        pass

# --- Redis Implementation ---
class RedisService(VectorDB):
    def __init__(self, index_name: str, embedding_dim: int):
        self.client = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)
        self.index_name = index_name
        self.embedding_dim = embedding_dim
        self._create_index_if_not_exists()

    def _create_index_if_not_exists(self):
        try:
            self.client.ft(self.index_name).info()
        except redis.exceptions.ResponseError:
            logger.info(f"Creating Redis index '{self.index_name}'")
            schema = (
                TextField("content"),
                VectorField("embedding", "FLAT", {"TYPE": "FLOAT32", "DIM": self.embedding_dim, "DISTANCE_METRIC": "COSINE"})
            )
            definition = IndexDefinition(prefix=["doc:"])
            self.client.ft(self.index_name).create_index(fields=schema, definition=definition)

    def add_documents(self, texts: List[str], embeddings: List[List[float]]):
        pipe = self.client.pipeline()
        for text, vector in zip(texts, embeddings):
            key = f"doc:{uuid.uuid4()}"
            embedding_bytes = np.array(vector, dtype=np.float32).tobytes()
            pipe.hset(key, mapping={"content": text, "embedding": embedding_bytes})
        pipe.execute()

    def search(self, query_vector: List[float]) -> str:
        query = (
            Query("*=>[KNN 3 @embedding $query_vec AS score]")
            .sort_by("score")
            .return_fields("content")
            .dialect(2)
        )
        query_params = {"query_vec": np.array(query_vector, dtype=np.float32).tobytes()}
        results = self.client.ft(self.index_name).search(query, query_params).docs
        return " ".join([doc.content for doc in results]) if results else "No relevant context found in Redis."

    def close(self):
        logger.info("Closing Redis client connection.")
        self.client.close()

# --- Pinecone Implementation ---
class PineconeService(VectorDB):
    def __init__(self, index_name: str, embedding_dim: int):
        if not PINECONE_API_KEY:
            raise ValueError("PINECONE_API_KEY not found. Please set it in your .env file.")
        
        self.pc = Pinecone(api_key=PINECONE_API_KEY)
        self.index_name = index_name
        
        if self.index_name not in self.pc.list_indexes().names():
            logger.info(f"Creating Pinecone index '{self.index_name}'. This may take a moment...")
            self.pc.create_index(
                name=self.index_name,
                dimension=embedding_dim,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1") # Using serverless for free tier
            )
            logger.info(f"Pinecone index '{self.index_name}' created.")
        
        self.index = self.pc.Index(self.index_name)

    def add_documents(self, texts: List[str], embeddings: List[List[float]]):
        vectors_to_upsert = []
        for text, vector in zip(texts, embeddings):
            vectors_to_upsert.append({
                "id": str(uuid.uuid4()),
                "values": vector,
                "metadata": {"content": text}
            })
        
        self.index.upsert(vectors=vectors_to_upsert, batch_size=100)
        logger.info(f"Added {len(texts)} documents to Pinecone.")

    def search(self, query_vector: List[float]) -> str:
        results = self.index.query(
            vector=query_vector,
            top_k=3,
            include_metadata=True
        )
        if results['matches']:
            return " ".join([match['metadata']['content'] for match in results['matches']])
        return "No relevant context found in Pinecone."

    def close(self):
        logger.info("Pinecone client connection managed automatically.")
        pass

# --- Faiss Implementation ---
class FaissService(VectorDB):
    def __init__(self, index_name: str, embedding_dim: int):
        os.makedirs(FAISS_INDEX_PATH, exist_ok=True)
        self.index_file = os.path.join(FAISS_INDEX_PATH, f"{index_name}.index")
        self.metadata_file = os.path.join(FAISS_INDEX_PATH, f"{index_name}.pkl")
        self.embedding_dim = embedding_dim
        self.index = None
        self.metadata = {}
        self.next_id = 0
        self._load_index()

    def _load_index(self):
        try:
            if os.path.exists(self.index_file):
                self.index = faiss.read_index(self.index_file)
                with open(self.metadata_file, 'rb') as f:
                    self.metadata, self.next_id = pickle.load(f)
                logger.info(f"Loaded existing Faiss index from {self.index_file}")
            else:
                self._create_new_index()
        except Exception as e:
            logger.warning(f"Failed to load Faiss index, creating new one. Error: {e}")
            self._create_new_index()

    def _create_new_index(self):
        logger.info("Creating new Faiss index.")
        index = faiss.IndexFlatIP(self.embedding_dim) # Using Inner Product for cosine similarity
        self.index = faiss.IndexIDMap(index)
        self.metadata = {}
        self.next_id = 0

    def _save_index(self):
        faiss.write_index(self.index, self.index_file)
        with open(self.metadata_file, 'wb') as f:
            pickle.dump((self.metadata, self.next_id), f)
        logger.info(f"Saved Faiss index to {self.index_file}")

    def add_documents(self, texts: List[str], embeddings: List[List[float]]):
        embeddings_np = np.array(embeddings, dtype='float32')
        faiss.normalize_L2(embeddings_np)  # Normalize vectors for cosine similarity (IP)
        
        ids = np.arange(self.next_id, self.next_id + len(texts))
        self.index.add_with_ids(embeddings_np, ids)
        
        for i, text in enumerate(texts):
            self.metadata[int(ids[i])] = text
            
        self.next_id += len(texts)
        self._save_index()
        logger.info(f"Added {len(texts)} documents to Faiss.")

    def search(self, query_vector: List[float]) -> str:
        if self.index.ntotal == 0:
            return "No relevant context found in Faiss (index is empty)."
            
        query_np = np.array([query_vector], dtype='float32')
        faiss.normalize_L2(query_np)
        
        distances, ids = self.index.search(query_np, k=3)
        
        if ids[0].size > 0:
            return " ".join([self.metadata[id] for id in ids[0] if id in self.metadata and id != -1])
        return "No relevant context found in Faiss."

    def close(self):
        logger.info("Faiss index is file-based, no connection to close.")
        pass

# --- Factory Function ---
def get_vector_db(db_name: str, embedding_model_name: str) -> VectorDB:
    class_or_index_name = f"{embedding_model_name.replace('-', '_').replace('/', '_').replace('.', '_')}{db_name}".lower()
    embedding_dim = EMBEDDING_DIMENSIONS[embedding_model_name]
    
    if db_name == "Weaviate":
        return WeaviateService(class_name=class_or_index_name.capitalize())
    elif db_name == "Redis":
        return RedisService(index_name=class_or_index_name, embedding_dim=embedding_dim)
    elif db_name == "Pinecone":
        return PineconeService(index_name=class_or_index_name, embedding_dim=embedding_dim)
    elif db_name == "Faiss":
        return FaissService(index_name=class_or_index_name, embedding_dim=embedding_dim)
    else:
        raise ValueError(f"Unknown vector database: {db_name}")