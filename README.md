# LangChain RAG Agent with LangGraph

A model-agnostic RAG (Retrieval-Augmented Generation) agent built with **LangChain** and **LangGraph** that can answer questions over documents using multiple LLM providers.

## Features

- **Model-agnostic LLM layer**: Switch between OpenAI, Anthropic (Claude), and Ollama with a single config change
- **LangGraph agent workflow**: Stateful, multi-step agent with routing, retrieval, and generation nodes
- **RAG pipeline**: Document loading, chunking, embedding, and vector store retrieval using FAISS
- **Tool calling**: Agent can decide whether to retrieve documents or answer directly
- **Structured outputs**: Responses include source citations and confidence scores
- **Tracing-ready**: Built-in LangSmith tracing support for debugging and evaluation
- **MCP-compatible**: Exposes tools via Model Context Protocol for integration with other systems

## Architecture

```
User Query
    |
    v
[Router Node] ---> Direct Answer (if no retrieval needed)
    |
    v
[Retriever Node] ---> FAISS Vector Store
    |
    v
[Grader Node] ---> Filters relevant documents
    |
    v
[Generator Node] ---> LLM generates answer with citations
    |
    v
Structured Response (answer + sources + confidence)
```

## Tech Stack

- **LangChain** - LLM orchestration and document processing
- **LangGraph** - Stateful agent workflow with conditional routing
- **FAISS** - Vector similarity search
- **LangSmith** - Tracing and evaluation (optional)
- Python 3.10+

## Installation

```bash
pip install -r requirements.txt
```

## Configuration

Set your API keys in `.env`:

```env
OPENAI_API_KEY=your-key
ANTHROPIC_API_KEY=your-key
LANGSMITH_API_KEY=your-key  # optional, for tracing
LANGSMITH_TRACING=true       # optional
```

## Usage

### Ingest Documents

```bash
python ingest.py --source ./docs --chunk-size 500
```

### Run the Agent

```bash
python agent.py --model openai --query "What is the main topic of the document?"
```

### Run as API Server

```bash
python server.py --port 8000
```

Then query:
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Summarize the key findings", "model": "anthropic"}'
```

## Project Structure

```
langchain-rag-agent/
|-- agent.py          # LangGraph agent with routing and generation
|-- ingest.py         # Document loading, chunking, and embedding
|-- server.py         # FastAPI server for the agent
|-- llm_factory.py    # Model-agnostic LLM provider layer
|-- config.py         # Configuration and environment variables
|-- prompts.py        # Prompt templates for routing, grading, generation
|-- requirements.txt  # Python dependencies
|-- tests/
|   |-- test_agent.py # Unit tests for the agent workflow
|-- docs/             # Sample documents for testing
|   |-- sample.txt
```

## Model Comparison

The agent supports switching between providers to compare outputs:

```python
from llm_factory import get_llm

# Use OpenAI
llm_openai = get_llm(provider="openai", model="gpt-4o-mini")

# Use Anthropic
llm_claude = get_llm(provider="anthropic", model="claude-sonnet-4-20250514")

# Use local Ollama
llm_local = get_llm(provider="ollama", model="llama3")
```

## License

MIT
