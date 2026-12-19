import os

from dotenv import load_dotenv

load_dotenv()   # picks up .env (e.g. OPENAI_API_KEY) without overriding real environment variables

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge query instruction

CHROMA_DIR = os.getenv("CHROMA_DIR", "data/chroma")

# Chunking (tokens)
MIN_CHUNK_TOKENS = 80
MAX_CHUNK_TOKENS = 400
RECURSIVE_CHUNK_TOKENS = 320
RECURSIVE_OVERLAP_TOKENS = 50
BREAKPOINT_PERCENTILE = 90

# Hybrid search
RRF_K = 60
FETCH_K = 20
DEFAULT_WEIGHTS = (0.6, 0.4)   # (dense, bm25)
EXACT_WEIGHTS = (0.4, 0.6)     # quoted phrases / numbers / acronyms / code-like tokens
NATURAL_WEIGHTS = (0.7, 0.3)   # long natural-language question
ROUTE_MARGIN = 0.03           # unfiltered dense match this much better than the routed one -> search all
WEAK_DENSE_SIM = 0.40          # below this, a section-filtered search is retried on all sections

# LLM (Ollama) - model decided later during testing
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")   # small enough for modest disks; override for quality
LLM_BACKEND = os.getenv("LLM_BACKEND", "auto")    # auto | ollama | openai
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")  # set it yourself; never commit it
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
OPENAI_CONCURRENCY = int(os.getenv("OPENAI_CONCURRENCY", "4"))
LLM_SEED = 42
LLM_CONCURRENCY = int(os.getenv("LLM_CONCURRENCY", "2"))
SUMMARY_MAX_TOKENS = 350   # per section: stops a small model from rambling and stalling the queue
ANSWER_MAX_TOKENS = 300
CITE_MIN_OVERLAP = 0.5       # share of an answer sentence's content words found in its best source
LLM_DEFAULT_MAX_TOKENS = 512          # safety net: a call without its own cap can never generate forever
KEYWORD_MAX_TOKENS = 300              # the keyword-grouping call returns one small JSON object
KEYWORD_LLM_TIMEOUT = 25              # seconds; on timeout the deterministic clustering sets are used
QA_STALE_SECONDS = 600                # a "pending" answer older than this is reported as interrupted
