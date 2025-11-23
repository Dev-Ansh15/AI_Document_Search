import ollama
from ..config import LLM_MODELS, OLLAMA_BASE_URL
import logging

logger = logging.getLogger(__name__)

# --- Real LLM Implementation ---

class OllamaLLM:
    """A class to handle interactions with a real LLM via Ollama."""
    def __init__(self, model_name: str):
        if model_name not in LLM_MODELS:
            raise ValueError(f"Unknown LLM: {model_name}")
        
        self.model_name = LLM_MODELS[model_name] # Get the actual model name
        self.client = ollama.Client(host=OLLAMA_BASE_URL)
        logger.info(f"Initializing LLM with Ollama model: {self.model_name}")
        
        # Pull the model to ensure it's available locally
        try:
            self.client.pull(self.model_name)
        except Exception as e:
            logger.warning(f"Could not pull Ollama model '{self.model_name}'. Please ensure Ollama is running and the model is available. Error: {e}")

    def __call__(self, query: str, context: str) -> str:
        """
        Generates a response from the LLM using the provided query and context.
        """
        
        if not context or "No relevant context found" in context:
            context_prompt = "No context was provided."
        else:
            context_prompt = f"Use the following context to answer:\n{context}"

        prompt = f"""
        You are a helpful assistant. Answer the user's query based *only* on the provided context.
        If the context does not contain the answer, say "I could not find an answer based on the provided documents."

        {context_prompt}

        Query: {query}
        Answer:
        """
        
        logger.info(f"--- Sending prompt to {self.model_name} ---")
        try:
            response = self.client.chat(
                model=self.model_name,
                messages=[{'role': 'user', 'content': prompt}],
                stream=False
            )
            return response['message']['content']
        except Exception as e:
            logger.error(f"Error calling Ollama: {e}")
            return f"Error connecting to LLM. Please ensure Ollama is running and the model '{self.model_name}' is available."

def get_llm_pipeline(model_name: str):
    """
    Returns an initialized LLM pipeline.
    """
    return OllamaLLM(model_name)