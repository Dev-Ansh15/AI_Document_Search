import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, UploadFile, File
from typing import List
from .models import SetupRequest, ChatRequest, IngestRequest
from .services import embedding_service, vector_db_service, llm_service, mcp_service

# --- New Imports for PDF and Text Chunking ---
import pypdf
from io import BytesIO
from langchain_text_splitters import RecursiveCharacterTextSplitter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PIPELINE_STATE = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    logger.info("Application shutting down...")
    if "vector_db" in PIPELINE_STATE and PIPELINE_STATE["vector_db"]:
        PIPELINE_STATE["vector_db"].close()
    logger.info("Cleanup finished.")

app = FastAPI(title="AI Playground API", lifespan=lifespan)

# --- Helper for Text Chunking ---
def get_text_chunks(text: str) -> List[str]:
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_text(text)
    return chunks

@app.post("/setup")
async def setup_pipeline(request: SetupRequest):
    logger.info(f"Setting up pipeline with: {request.model_dump()}")
    try:
        if "vector_db" in PIPELINE_STATE and PIPELINE_STATE["vector_db"]:
            logger.info("Closing existing vector database connection.")
            PIPELINE_STATE["vector_db"].close()

        PIPELINE_STATE["embedding_model_name"] = request.embedding_model
        PIPELINE_STATE["embedding_model"] = embedding_service.get_embedding_model(request.embedding_model)
        logger.info("✅ Embedding Model loaded.")

        PIPELINE_STATE["vector_db_name"] = request.vector_db
        PIPELINE_STATE["vector_db"] = vector_db_service.get_vector_db(
            db_name=request.vector_db,
            embedding_model_name=request.embedding_model
        )
        logger.info("✅ Vector DB initialized.")

        PIPELINE_STATE["llm_name"] = request.llm
        PIPELINE_STATE["llm"] = llm_service.get_llm_pipeline(request.llm)
        logger.info("✅ LLM loaded.")

        return {"message": "Pipeline setup successful!"}
    except Exception as e:
        logger.error(f"Error during setup: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat")
async def chat(request: ChatRequest):
    if "llm" not in PIPELINE_STATE:
        raise HTTPException(status_code=400, detail="Pipeline not set up. Please call /setup first.")

    try:
        logger.info(f"Received query: '{request.query}'")
        query_vector = PIPELINE_STATE["embedding_model"].encode(request.query).tolist()
        retrieved_context = PIPELINE_STATE["vector_db"].search(query_vector)
        logger.info(f"Retrieved context: {retrieved_context}")
        
        response = PIPELINE_STATE["llm"](query=request.query, context=retrieved_context)
        logger.info(f"Generated response: {response}")
        return {"response": response}

    except Exception as e:
        logger.error(f"Error during chat: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ingest")
async def ingest_data(request: IngestRequest):
    if "vector_db" not in PIPELINE_STATE:
        raise HTTPException(status_code=400, detail="Pipeline not set up. Please call /setup first.")

    try:
        logger.info(f"Ingesting data from '{request.source}' with query '{request.query}'")
        data = mcp_service.fetch_data(source=request.source, query=request.query)
        
        if not data:
            message = f"No data found for topic '{request.query}' from {request.source}."
            logger.warning(message)
            return {"message": message}

        embeddings = PIPELINE_STATE["embedding_model"].encode(data).tolist()
        PIPELINE_STATE["vector_db"].add_documents(data, embeddings)
        logger.info(f"Successfully ingested {len(data)} documents.")
        return {"message": f"Successfully ingested {len(data)} documents from {request.source}."}
        
    except Exception as e:
        logger.error(f"Error during ingestion: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

# --- NEW: File Upload Endpoint ---
@app.post("/uploadfile")
async def upload_file(files: List[UploadFile] = File(...)):
    if "vector_db" not in PIPELINE_STATE:
        raise HTTPException(status_code=400, detail="Pipeline not set up. Please call /setup first.")

    total_chunks_ingested = 0
    for file in files:
        if file.content_type == "application/pdf":
            try:
                logger.info(f"Processing PDF file: {file.filename}")
                file_content = await file.read()
                pdf_reader = pypdf.PdfReader(BytesIO(file_content))
                
                full_text = ""
                for page in pdf_reader.pages:
                    full_text += page.extract_text() + "\n"
                
                if not full_text.strip():
                    logger.warning(f"Could not extract text from {file.filename}.")
                    continue
                
                # Chunk the extracted text
                chunks = get_text_chunks(full_text)
                logger.info(f"Split {file.filename} into {len(chunks)} chunks.")
                
                # Embed and ingest chunks
                embeddings = PIPELINE_STATE["embedding_model"].encode(chunks).tolist()
                PIPELINE_STATE["vector_db"].add_documents(chunks, embeddings)
                
                total_chunks_ingested += len(chunks)
                logger.info(f"Successfully ingested {len(chunks)} chunks from {file.filename}.")
                
            except Exception as e:
                logger.error(f"Error processing file {file.filename}: {e}", exc_info=True)
                raise HTTPException(status_code=500, detail=f"Error processing file {file.filename}: {e}")
        else:
            logger.warning(f"Skipping unsupported file type: {file.filename} ({file.content_type})")

    if total_chunks_ingested == 0:
        return {"message": "No processable documents were found or text could not be extracted."}
        
    return {"message": f"Successfully ingested {total_chunks_ingested} text chunks from {len(files)} file(s)."}
