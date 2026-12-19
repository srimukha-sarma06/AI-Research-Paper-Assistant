"""LLM backends behind one interface: `await llm.chat(system, user, max_tokens=None) -> str`.

* OllamaClient  - local model (default). No key, nothing leaves the machine.
* OpenAIClient  - any OpenAI-compatible chat-completions API; the user supplies OPENAI_API_KEY.
`get_llm()` picks one from LLM_BACKEND = auto (default) | ollama | openai. In auto mode Ollama is used when it
is running with the configured model, otherwise OpenAI if OPENAI_API_KEY is set.
"""
import asyncio

import httpx

from . import config


class OllamaClient:
    name = "ollama"

    def __init__(self, url: str | None = None, model: str | None = None):
        self.url, self.model = url or config.OLLAMA_URL, model or config.OLLAMA_MODEL
        # Ollama works through requests one at a time; capping in-flight calls keeps queued requests
        # from waiting (and timing out) behind a long burst of section summaries.
        self._slots = asyncio.Semaphore(config.LLM_CONCURRENCY)

    def ready(self) -> bool:
        """Is the server up and the model pulled?"""
        try:
            names = [m["name"] for m in httpx.get(f"{self.url}/api/tags", timeout=2).json()["models"]]
        except Exception:
            return False
        return self.model in names or any(n.split(":")[0] == self.model for n in names)

    async def chat(self, system: str, user: str, max_tokens: int | None = None, json_mode: bool = False) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            # num_predict is always set: a small model can loop forever, and Ollama then serves nothing else
            "options": {"temperature": 0, "seed": config.LLM_SEED,
                        "num_predict": max_tokens or config.LLM_DEFAULT_MAX_TOKENS},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            **({"format": "json"} if json_mode else {}),     # grammar-constrained: ends when the JSON is complete
        }
        async with self._slots, httpx.AsyncClient(timeout=300) as client:
            resp = await client.post(f"{self.url}/api/chat", json=payload)
            resp.raise_for_status()
        return resp.json()["message"]["content"].strip()


class OpenAIClient:
    """OpenAI (or compatible: set OPENAI_BASE_URL) chat completions over plain HTTP. The key is read from the
    environment and only ever sent in the Authorization header."""
    name = "openai"

    def __init__(self, api_key: str | None = None, model: str | None = None, base_url: str | None = None):
        self._key = api_key or config.OPENAI_API_KEY
        self.model = model or config.OPENAI_MODEL
        self.url = (base_url or config.OPENAI_BASE_URL).rstrip("/")
        self._slots = asyncio.Semaphore(config.OPENAI_CONCURRENCY)
        self._limit_param = "max_completion_tokens"     # OpenAI's current name; swapped on a 400 from older servers
        self._dropped: set[str] = set()

    def ready(self) -> bool:
        return bool(self._key)

    async def chat(self, system: str, user: str, max_tokens: int | None = None, json_mode: bool = False) -> str:
        if not self._key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        async with self._slots, httpx.AsyncClient(timeout=120) as client:
            for _ in range(5):                       # each retry removes or swaps one rejected parameter
                resp = await client.post(f"{self.url}/chat/completions",
                                         json=self._payload(system, user, max_tokens, json_mode),
                                         headers={"Authorization": f"Bearer {self._key}"})
                if resp.status_code == 400 and self._adapt(resp.text):
                    continue
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"].strip()
        resp.raise_for_status()
        raise RuntimeError("OpenAI request kept failing after adjusting parameters")

    def _payload(self, system: str, user: str, max_tokens: int | None, json_mode: bool = False) -> dict:
        payload = {"model": self.model,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if "temperature" not in self._dropped:
            payload["temperature"] = 0
        if "seed" not in self._dropped:
            payload["seed"] = config.LLM_SEED
        payload[self._limit_param] = max_tokens or config.LLM_DEFAULT_MAX_TOKENS
        if json_mode and "response_format" not in self._dropped:
            payload["response_format"] = {"type": "json_object"}
        return payload

    def _adapt(self, error_text: str) -> bool:
        """React to a 400 that names a parameter this model/server does not accept. True if something changed."""
        msg = error_text.lower()
        if "max_completion_tokens" in msg and self._limit_param == "max_completion_tokens":
            self._limit_param = "max_tokens"                       # older / compatible servers
            return True
        if "max_tokens" in msg and self._limit_param == "max_tokens":
            self._limit_param = "max_completion_tokens"            # newer models (o-series, GPT-5)
            return True
        for param in ("temperature", "seed", "response_format"):
            if param in msg and param not in self._dropped:
                self._dropped.add(param)                           # reasoning models fix these
                return True
        return False


def get_llm(backend: str | None = None):
    backend = (backend or config.LLM_BACKEND).lower()
    if backend == "ollama":
        return OllamaClient()
    if backend == "openai":
        return OpenAIClient()
    if backend != "auto":
        raise ValueError(f"LLM_BACKEND must be auto, ollama or openai, not {backend!r}")
    ollama = OllamaClient()
    if ollama.ready():
        return ollama
    openai = OpenAIClient()
    return openai if openai.ready() else ollama      # neither works: fail with the Ollama (local) error
