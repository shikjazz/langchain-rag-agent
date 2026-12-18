"""Model-agnostic LLM provider layer.

Supports switching between OpenAI, Anthropic, and Ollama
with a single configuration change.
"""

from langchain_core.language_models import BaseChatModel
from config import Config


def get_llm(
    provider: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
) -> BaseChatModel:
    """Create an LLM instance for the specified provider.

    Args:
        provider: LLM provider ('openai', 'anthropic', 'ollama').
                  Defaults to Config.DEFAULT_PROVIDER.
        model: Model name. Defaults to Config.DEFAULT_MODEL.
        temperature: Sampling temperature. Defaults to Config.TEMPERATURE.

    Returns:
        A LangChain chat model instance.

    Raises:
        ValueError: If the provider is not supported.
    """
    provider = provider or Config.DEFAULT_PROVIDER
    model = model or Config.DEFAULT_MODEL
    temperature = temperature if temperature is not None else Config.TEMPERATURE

    match provider.lower():
        case "openai":
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                model=model,
                temperature=temperature,
                api_key=Config.OPENAI_API_KEY,
            )

        case "anthropic":
            from langchain_anthropic import ChatAnthropic

            return ChatAnthropic(
                model=model,
                temperature=temperature,
                api_key=Config.ANTHROPIC_API_KEY,
            )

        case "ollama":
            from langchain_community.chat_models import ChatOllama

            return ChatOllama(
                model=model,
                temperature=temperature,
            )

        case _:
            raise ValueError(
                f"Unsupported provider: {provider}. "
                f"Choose from: openai, anthropic, ollama"
            )


def get_embedding_model(model: str | None = None):
    """Create an embedding model instance.

    Args:
        model: Embedding model name. Defaults to Config.EMBEDDING_MODEL.

    Returns:
        A LangChain embedding model instance.
    """
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model=model or Config.EMBEDDING_MODEL,
        api_key=Config.OPENAI_API_KEY,
    )
