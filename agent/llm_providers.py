import os
import requests
from dotenv import load_dotenv

load_dotenv()

GEMINI_MODELS = [
    "gemini-2.5-pro",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-1.5-pro",
]

DEFAULT_XKIRO_MODEL = "qwen/qwen3.8-omni-flash:free"

XKIRO_MODELS = [
    "qwen/qwen3.8-omni-flash:free",
    "qwen/qwen3.8-max:free",
    "qwen/qwen3.8-max-preview:free",
    "qwen/qwen3.7-max:free",
    "qwen/qwen3.7-plus:free",
    "qwen/qwen3.7-flash:free",
    "qwen/qwen3.6-plus:free",
    "qwen/qwen3.6-max-preview:free",
    "qwen/qwen3.6-27b:free",
    "qwen/qwen3.5-plus:free",
    "qwen/qwen3.5-omni-plus:free",
    "qwen/qwen3.6-35b-a3b:free",
    "qwen/qwen3.5-flash:free",
    "qwen/qwen3.5-397b-a17b:free",
    "qwen/qwen3.5-omni-flash:free",
    "qwen/qwen3-max:free",
    "qwen/qwen-plus-2025-07-28:free",
    "qwen/qwen3-coder-plus:free",
    "qwen/qwen3-vl-plus:free",
    "qwen/qwen3-omni-flash:free",
    "z-ai/glm-5.3-flash-free",
    "minimax/minimax-m3.1-flash-free",
    "meta/muse-ember-1.1:free",
    "stealth/glyph-cluster:free",
    "stealth/iceman:free",
    "reflection/beam-contributor:free",
    "recursive/flint-v1.1:free",
    "subquadratic/subq-savant-1.4:free",
    "sensenova/sensenova-6.8-flash-lite",
    "cohere/command-a-plus",
    "cohere/north-mini-code",
    "cohere/command-a-reasoning",
    "cohere/command-a-vision",
    "cohere/command-a",
    "cohere/command-a-translate",
    "cohere/north-small-translate",
    "cohere/command-r-plus-08-2024",
    "cohere/command-r-08-2024",
    "cohere/command-r7b-12-2024",
    "cohere/aya-expanse-32b",
    "cohere/aya-vision-32b",
    "cohere/tiny-aya-global",
    "cohere/tiny-aya-earth",
    "cohere/tiny-aya-fire",
    "cohere/tiny-aya-water",
]

def _init_xkiro(model: str):
    """Initialize an xKiro chat model via langchain-openai (OpenAI-compatible API)."""
    from langchain_openai import ChatOpenAI

    api_key = os.environ.get("XKIRO_API_KEY")
    if not api_key:
        raise ValueError("XKIRO_API_KEY is not set in your .env file.")
    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url="https://api.xkiro.com/v1",
        temperature=0.1,
    )

def _init_gemini(model: str):
    """Initialize a Google Gemini chat model via langchain-google-genai."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not set in your .env file.")
    return ChatGoogleGenerativeAI(
        model=model,
        google_api_key=api_key,
        temperature=0.1,
    )

def _init_groq(model: str):
    """Initialize a Groq chat model via langchain-groq."""
    from langchain_groq import ChatGroq

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is not set in your .env file.")
    return ChatGroq(
        model=model,
        groq_api_key=api_key,
        temperature=0.1,
    )

def _init_ollama(model: str):
    """Initialize an Ollama chat model via langchain-ollama."""
    from langchain_ollama import ChatOllama

    api_key = os.environ.get("OLLAMA_API_KEY", "")
    kwargs = dict(model=model, temperature=0.1)
    if api_key:
        kwargs["api_key"] = api_key
    return ChatOllama(**kwargs)

def init_llm(provider: str, model: str):
    """
    Factory function.  Returns an initialised LangChain chat model.

    Args:
        provider: one of 'xkiro', 'gemini', 'groq', 'ollama'
        model:    model name string for the chosen provider
    """
    provider = provider.lower().strip()
    if provider == "xkiro":
        return _init_xkiro(model)
    elif provider == "gemini":
        return _init_gemini(model)
    elif provider == "groq":
        return _init_groq(model)
    elif provider == "ollama":
        return _init_ollama(model)
    else:
        raise ValueError(f"Unknown provider '{provider}'. Choose from: xkiro, gemini, groq, ollama")

def get_xkiro_models() -> list[str]:
    """Return the static list of supported xKiro models."""
    return XKIRO_MODELS

def get_gemini_models() -> list[str]:
    """Return the static list of supported Gemini models."""
    return GEMINI_MODELS

def get_groq_models() -> list[str]:
    """Fetch available Groq models from the Groq API."""
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is not set in your .env file.")

    url = "https://api.groq.com/openai/v1/models"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    response = requests.get(url, headers=headers, timeout=10)
    response.raise_for_status()
    data = response.json()
    models = [model["id"] for model in data.get("data", [])]
    return sorted(models)

def get_ollama_models() -> list[str]:
    """Fetch locally available Ollama models from the Ollama tags API."""
    base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    url = f"{base_url}/api/tags"
    try:
        response = requests.get(url, timeout=5)
        response.raise_for_status()
        data = response.json()
        models = [model["name"] for model in data.get("models", [])]
        return sorted(models)
    except requests.exceptions.ConnectionError:
        raise ConnectionError(
            "Could not connect to Ollama. Make sure Ollama is running on localhost:11434"
        )

def get_models_for_provider(provider: str) -> list[str]:
    """Return the model list for a given provider name."""
    provider = provider.lower().strip()
    if provider == "xkiro":
        return get_xkiro_models()
    elif provider == "gemini":
        return get_gemini_models()
    elif provider == "groq":
        return get_groq_models()
    elif provider == "ollama":
        return get_ollama_models()
    else:
        raise ValueError(f"Unknown provider '{provider}'.")