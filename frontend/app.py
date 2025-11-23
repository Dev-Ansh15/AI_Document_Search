import streamlit as st
import requests
import json
from typing import List

# --- Page Configuration ---
st.set_page_config(
    page_title="AI Playground",
    page_icon="🚀",
    layout="wide"
)

# --- API Configuration ---
BACKEND_URL = "http://localhost:8000"

# --- Page Title (Centered) ---
st.markdown("<h1 style='text-align: center;'>🚀 Welcome to the AI Playground!</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Dynamically select your stack and build the ultimate chatbot!</p>", unsafe_allow_html=True)


# --- Session State Initialization ---
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'pipeline_ready' not in st.session_state:
    st.session_state.pipeline_ready = False

# --- Sidebar for Configuration ---
with st.sidebar:
    st.header("🛠️ Configure Your Pipeline")

    # Define options based on the backend config
    embedding_options = ["BGE", "all-MiniLM"]
    db_options = ["Weaviate", "Redis", "Pinecone", "Faiss"]
    llm_options = ["Llama 3 (8B)", "Phi-3 Mini", "GPT-J (6B)"]

    # Selection boxes
    selected_embedding = st.selectbox("1. Choose an Embedding Model", embedding_options)
    selected_db = st.selectbox("2. Choose a Vector Database", db_options)
    selected_llm = st.selectbox("3. Choose an LLM", llm_options)

    # Setup button
    if st.button("Set Up Pipeline", type="primary"):
        with st.spinner("Configuring the AI pipeline... Please wait. (This may take a moment if it's the first time loading the LLM!)"):
            try:
                payload = {
                    "embedding_model": selected_embedding,
                    "vector_db": selected_db,
                    "llm": selected_llm
                }
                response = requests.post(f"{BACKEND_URL}/setup", json=payload)
                if response.status_code == 200:
                    st.success("Pipeline is set up and ready to go! 🎉")
                    st.session_state.pipeline_ready = True
                    st.session_state.messages = [] # Clear chat
                else:
                    st.error(f"Failed to set up pipeline: {response.text}")
                    st.session_state.pipeline_ready = False
            except requests.exceptions.ConnectionError:
                st.error("Connection failed. Is the backend server running?")

    st.markdown("---")

    # --- File Upload Section ---
    st.header("📄 Upload Your Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF files here", 
        accept_multiple_files=True, 
        type="pdf"
    )
    if st.button("Ingest Files"):
        if not st.session_state.pipeline_ready:
            st.warning("Please set up the pipeline before ingesting files.")
        elif not uploaded_files:
            st.warning("Please upload at least one PDF file.")
        else:
            with st.spinner(f"Ingesting {len(uploaded_files)} file(s)... This may take a while."):
                try:
                    # Create a list of tuples for files
                    files_to_send = [
                        ("files", (file.name, file.getvalue(), file.type)) 
                        for file in uploaded_files
                    ]
                    
                    response = requests.post(f"{BACKEND_URL}/uploadfile", files=files_to_send)
                    
                    if response.status_code == 200:
                        st.success(response.json().get("message", "Files ingested successfully!"))
                    else:
                        st.error(f"File ingestion failed: {response.text}")
                except requests.exceptions.ConnectionError:
                    st.error("Connection failed. Is the backend server running?")

    st.markdown("---")
    
    # MCP Server Integration
    with st.expander("🌟Ingest from Wikipedia"):
        st.write("Add knowledge from a Wikipedia topic.")
        wiki_topic = st.text_input("Enter a Wikipedia Topic")
        if st.button("Ingest Topic"):
            if not st.session_state.pipeline_ready:
                st.warning("Please set up the pipeline before ingesting data.")
            elif not wiki_topic:
                st.warning("Please enter a topic.")
            else:
                with st.spinner(f"Ingesting '{wiki_topic}'..."):
                    try:
                        payload = {"source": "wikipedia", "query": wiki_topic}
                        response = requests.post(f"{BACKEND_URL}/ingest", json=payload)
                        if response.status_code == 200:
                            st.success(response.json().get("message", "Ingestion complete!"))
                        else:
                            st.error(f"Ingestion failed: {response.text}")
                    except requests.exceptions.ConnectionError:
                        st.error("Connection failed. Is the backend server running?")


# --- Main Chat Interface ---
st.markdown("<h2 style='text-align: center;'>💬 Chat with Your Custom AI</h2>", unsafe_allow_html=True)

if not st.session_state.pipeline_ready:
    st.warning("Please configure and set up your pipeline in the sidebar to begin chatting.")
else:
    # Display chat messages from history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Accept user input
    if prompt := st.chat_input("Ask a question about your documents..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Get assistant response
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            message_placeholder.markdown("Thinking...")
            try:
                payload = {"query": prompt, "session_id": "123"}
                response = requests.post(f"{BACKEND_URL}/chat", json=payload)
                
                if response.status_code == 200:
                    assistant_response = response.json().get("response", "Sorry, I couldn't get a response.")
                    message_placeholder.markdown(assistant_response)
                    st.session_state.messages.append({"role": "assistant", "content": assistant_response})
                else:
                    error_message = f"Error: {response.text}"
                    message_placeholder.markdown(error_message)
                    st.session_state.messages.append({"role": "assistant", "content": error_message})
            except requests.exceptions.ConnectionError:
                error_message = "Connection Error: Could not reach the backend. Please ensure it's running."
                message_placeholder.markdown(error_message)
                st.session_state.messages.append({"role": "assistant", "content": error_message})