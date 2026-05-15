import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "Charaka-Samhita-Acharya-Charaka.pdf")
VECTOR_STORE_PATH = os.path.join(BASE_DIR, "vector_store")

# Chunking settings (tuned for Charaka Samhita's dense text)
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

# Retrieval settings
TOP_K_RESULTS = 5

# Embedding model (runs locally, no internet after first download)
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Ollama settings
OLLAMA_MODEL = "llama3.2"
OLLAMA_BASE_URL = "http://localhost:11434"

# Mode: "local" = Ollama, "cloud" = Groq
MODE = "local"