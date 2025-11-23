# backend/app/models.py
from pydantic import BaseModel
from typing import Optional

class SetupRequest(BaseModel):
    embedding_model: str
    vector_db: str
    llm: str

class ChatRequest(BaseModel):
    query: str
    session_id: str

class IngestRequest(BaseModel):
    source: str
    query: str # e.g., the topic for Wikipedia