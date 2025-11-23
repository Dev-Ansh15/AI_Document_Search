# backend/app/services/mcp_service.py
import wikipediaapi
import logging

logger = logging.getLogger(__name__)

def fetch_wikipedia_data(topic: str, max_chars: int = 5000) -> list[str]:
    """Fetches and chunks data from a Wikipedia page."""
    logger.info(f"Fetching Wikipedia data for topic: {topic}")
    wiki = wikipediaapi.Wikipedia('AIPlayground/1.0', 'en')
    page = wiki.page(topic)

    if not page.exists():
        logger.warning(f"Wikipedia page for '{topic}' not found.")
        return []

    text = page.text
    # Simple chunking by paragraph
    chunks = [p for p in text[:max_chars].split('\n') if len(p.strip()) > 50] # Get non-empty paragraphs
    logger.info(f"Split '{topic}' into {len(chunks)} chunks.")
    return chunks

def fetch_data(source: str, query: str) -> list[str]:
    """Generic data fetcher for the MCP."""
    if source.lower() == "wikipedia":
        return fetch_wikipedia_data(query)
    # You could add other sources like CSV or APIs here!
    # elif source.lower() == "csv":
    #     return load_csv_data(query) # query could be the file path
    else:
        raise ValueError(f"Unknown data source for MCP: {source}")