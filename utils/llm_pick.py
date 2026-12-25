import os
from pathlib import Path
from typing import Any, Optional
from dotenv import load_dotenv
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env")

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Verified OpenRouter :free models and their structured-output method:
# - "json_schema" for models supporting structured_outputs + tools
# - "function_calling" for models supporting tools
OPENROUTER_FREE_MODELS: dict[str, list[tuple[str, str]]] = {
    "low": [
        #("z-ai/glm-5.3:free", "json_schema"),
        #("google/gemma-4-26b-a4b-it:free", "function_calling"),
        ("nvidia/nemotron-3.5-super-vl:free", "json_schema"),
        ("prime-intellect/intellect-4:free", "json_schema"),
        ("nvidia/nemotron-3.5-lightning:free", "function_calling"),
    ],
    "medium": [
        #("z-ai/glm-5.3:free", "json_schema"),
        #("nvidia/nemotron-3-ultra-550b-a55b:free", "function_calling"),
        #("prime-intellect/intellect-4:free", "json_schema"),
        #("google/gemma-4-31b-it:free", "function_calling"),
        ("nvidia/nemotron-3.5-super-vl:free", "json_schema"),
    ],
    "high": [
        ("nvidia/nemotron-3-ultra-550b-a55b:free", "function_calling"),
        ("z-ai/glm-5.3:free", "json_schema"),
        ("prime-intellect/intellect-4:free", "json_schema"),
        ("google/gemma-4-31b-it:free", "function_calling"),
        ("nvidia/nemotron-3.5-super-vl:free", "json_schema"),
    ],
}

GEMINI_MODELS: dict[str, str] = {
    "low": "gemini-3.5-flash-lite",
    "medium": "gemini-helium",
    "high": "gemini-3.8-flash",
}


class FallbackLLM(Runnable):
    """
    Wraps an ordered list of chat models with automatic fallbacks for both
    plain `.invoke()` and `.with_structured_output(schema)`.
    """

    def __init__(self, candidates: list[tuple[Any, Optional[str]]]):
        if not candidates:
            raise ValueError("FallbackLLM requires at least one candidate model.")
        self.candidates = candidates
        self._plain_chain = self._build_chain([llm for llm, _ in candidates])

    @staticmethod
    def _build_chain(runnables: list[Any]) -> Runnable:
        if len(runnables) == 1:
            return runnables[0]
        return runnables[0].with_fallbacks(runnables[1:])

    def invoke(self, input: Any, config: Optional[dict[str, Any]] = None, **kwargs: Any) -> Any:
        return self._plain_chain.invoke(input, config=config, **kwargs)

    async def ainvoke(self, input: Any, config: Optional[dict[str, Any]] = None, **kwargs: Any) -> Any:
        return await self._plain_chain.ainvoke(input, config=config, **kwargs)

    def stream(self, input: Any, config: Optional[dict[str, Any]] = None, **kwargs: Any):
        return self._plain_chain.stream(input, config=config, **kwargs)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Runnable:
        structured_runnables = []
        for llm, default_method in self.candidates:
            call_kwargs = dict(kwargs)
            if default_method and "method" not in call_kwargs:
                call_kwargs["method"] = default_method
            structured_runnables.append(llm.with_structured_output(schema, **call_kwargs))
        return self._build_chain(structured_runnables)


def _build_openrouter_candidates(level: str, api_key: str) -> list[tuple[Any, Optional[str]]]:
    headers = {
        "HTTP-Referer": os.getenv("OPENROUTER_SITE_URL", "http://localhost"),
        "X-Title": os.getenv("OPENROUTER_APP_NAME", "Data_Agent"),
    }
    candidates: list[tuple[Any, Optional[str]]] = []
    for model_name, structured_method in OPENROUTER_FREE_MODELS[level]:
        llm = ChatOpenAI(
            model=model_name,
            api_key=api_key,
            base_url=OPENROUTER_BASE_URL,
            temperature=0,
            timeout=30,
            max_retries=1,
            default_headers=headers,
        )
        candidates.append((llm, structured_method))
    return candidates


def _build_gemini_candidates(level: str) -> list[tuple[Any, Optional[str]]]:
    return [(ChatGoogleGenerativeAI(model=GEMINI_MODELS[level], temperature=0, max_retries=1), None)]


def pick_llm(level: str) -> FallbackLLM:
    """
    Pick an ordered fallback chain of LLMs for 'low', 'medium', or 'high'.

    Uses OpenRouter :free models first by default (when OPENROUTER_API_KEY is set),
    with automatic fallback across multiple free models and Gemini as backup.
    Set LLM_PROVIDER=gemini in .env to prefer Gemini first instead.
    """
    key = level.lower()
    if key not in ("low", "medium", "high"):
        raise ValueError("Invalid level specified. Choose from 'low', 'medium', or 'high'.")

    openrouter_key = (os.getenv("OPENROUTER_API_KEY") or "").strip()
    google_key = (os.getenv("GOOGLE_API_KEY") or "").strip()
    prefer_provider = os.getenv("LLM_PROVIDER", "openrouter").strip().lower()

    candidates: list[tuple[Any, Optional[str]]] = []
    if prefer_provider == "gemini":
        if google_key:
            candidates.extend(_build_gemini_candidates(key))
        if openrouter_key:
            candidates.extend(_build_openrouter_candidates(key, openrouter_key))
    else:
        if openrouter_key:
            candidates.extend(_build_openrouter_candidates(key, openrouter_key))
        if google_key:
            candidates.extend(_build_gemini_candidates(key))

    if not candidates:
        raise RuntimeError(
            "No LLM API key found. Add OPENROUTER_API_KEY (or GOOGLE_API_KEY) to your .env file."
        )

    return FallbackLLM(candidates)