"""FastAPI server for the RAG agent.

Exposes the agent as a REST API with endpoints for
querying and health checks.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import uvicorn

from agent import query
from config import Config


app = FastAPI(
    title="LangChain RAG Agent",
    description="Model-agnostic RAG agent with LangGraph workflow",
    version="1.0.0",
)


class QueryRequest(BaseModel):
    """Request schema for the query endpoint."""

    query: str = Field(..., description="The question to answer")
    provider: str | None = Field(None, description="LLM provider (openai, anthropic, ollama)")
    model: str | None = Field(None, description="Model name")


class Source(BaseModel):
    """Source document reference."""

    content: str
    source: str


class QueryResponse(BaseModel):
    """Response schema for the query endpoint."""

    answer: str
    sources: list[Source]
    route: str
    model: str


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
async def query_endpoint(request: QueryRequest):
    """Query the RAG agent.

    Args:
        request: Query request with question and optional model settings.

    Returns:
        Structured response with answer, sources, and metadata.
    """
    try:
        result = query(
            question=request.query,
            provider=request.provider,
            model=request.model,
        )
        return QueryResponse(**result)
    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail="Vector store not found. Run ingest.py first.",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/models")
async def list_models():
    """List available model providers and their default models."""
    return {
        "providers": [
            {"name": "openai", "default_model": "gpt-4o-mini"},
            {"name": "anthropic", "default_model": "claude-sonnet-4-20250514"},
            {"name": "ollama", "default_model": "llama3"},
        ],
        "default": {
            "provider": Config.DEFAULT_PROVIDER,
            "model": Config.DEFAULT_MODEL,
        },
    }


if __name__ == "__main__":
    uvicorn.run(
        "server:app",
        host=Config.SERVER_HOST,
        port=Config.SERVER_PORT,
        reload=True,
    )
