"""Config + Azure plug-in points for the RAG Knowledge Assistant (sample).

No API keys are needed to run the demo: the local TF-IDF retriever is the
default. Set the env vars below to plug in Azure OpenAI + Azure AI Search
instead — the interfaces in retriever.py / app.py are written to accept
either implementation.
"""
import os


class Settings:
    # Local demo defaults (no keys needed)
    CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "500"))
    CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "100"))
    TOP_K = int(os.getenv("RAG_TOP_K", "3"))
    # Escalate to a human when the best retrieval confidence is below this.
    ESCALATION_THRESHOLD = float(os.getenv("RAG_ESCALATION_THRESHOLD", "0.25"))
    DOCS_DIR = os.getenv(
        "RAG_DOCS_DIR",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_docs"),
    )

    # Azure plug-in points (optional — leave unset for the local demo)
    AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "")
    AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY", "")
    AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o")
    AZURE_AI_SEARCH_ENDPOINT = os.getenv("AZURE_AI_SEARCH_ENDPOINT", "")
    AZURE_AI_SEARCH_API_KEY = os.getenv("AZURE_AI_SEARCH_API_KEY", "")
    AZURE_AI_SEARCH_INDEX = os.getenv("AZURE_AI_SEARCH_INDEX", "sample-index")

    @property
    def use_azure(self) -> bool:
        """True only when Azure credentials are actually configured."""
        return bool(self.AZURE_OPENAI_ENDPOINT and self.AZURE_OPENAI_API_KEY)


settings = Settings()
