"""One place that decides which LLM backend every variant uses.

    BACKEND=groq    (default) Groq API, models as named in each variant
    BACKEND=ollama  local/Kaggle Ollama server; every role uses OLLAMA_MODEL
                    (or OLLAMA_SMALL / OLLAMA_LARGE to split roles)

All variants in one comparison must run on the same backend and models, or the
comparison is meaningless; the evaluator records the backend in each result.
"""

import os

BACKEND = os.getenv("BACKEND", "groq")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")


def is_local() -> bool:
    return BACKEND == "ollama"


def ollama_model(role: str) -> str:
    default = os.getenv("OLLAMA_MODEL", "llama3.2")
    return os.getenv(f"OLLAMA_{role.upper()}", default)


def chat(groq_model: str, role: str = "small", *, max_tokens: int | None = None,
         reasoning_effort: str | None = None, rate_limiter=None):
    """A chat model for `role` ("small" = triage/cheap writer, "large" = main writer).

    Returns (model_name, chat_model). model_name is what the token budget and the
    dev cache key on.
    """
    if is_local():
        from langchain_ollama import ChatOllama
        name = ollama_model(role)
        # reasoning=False: no hidden thinking (qwen3/gpt-oss otherwise "think" for
        # hundreds of tokens, and small models leak it into the reply).
        return name, ChatOllama(model=name, base_url=OLLAMA_URL, temperature=0, reasoning=False,
                                num_predict=max_tokens or 700, num_ctx=4096, keep_alive="30m")
    from langchain_groq import ChatGroq
    kwargs = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
    return groq_model, ChatGroq(model=groq_model, temperature=0, max_retries=6,
                                max_tokens=max_tokens, rate_limiter=rate_limiter, **kwargs)


def describe() -> dict:
    if is_local():
        return {"backend": "ollama", "small": ollama_model("small"), "large": ollama_model("large")}
    return {"backend": "groq"}
