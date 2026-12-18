"""LangGraph RAG agent with routing, retrieval, grading, and generation.

Implements a stateful agent workflow that:
1. Routes queries to retrieval or direct answer
2. Retrieves relevant documents from FAISS
3. Grades documents for relevance
4. Generates answers with source citations
"""

import argparse
from typing import TypedDict

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langgraph.graph import StateGraph, END

from config import Config
from llm_factory import get_llm, get_embedding_model
from prompts import ROUTER_PROMPT, GRADER_PROMPT, GENERATION_PROMPT, DIRECT_PROMPT


# --- State Definition ---

class AgentState(TypedDict):
    """State passed between nodes in the agent graph."""

    question: str
    documents: list[Document]
    generation: str
    route: str
    provider: str
    model: str


# --- Node Functions ---

def route_question(state: AgentState) -> AgentState:
    """Decide whether the question needs document retrieval."""
    llm = get_llm(provider=state.get("provider"), model=state.get("model"))
    chain = ROUTER_PROMPT | llm
    result = chain.invoke({"question": state["question"]})
    route = result.content.strip().lower()

    if "retrieve" in route:
        state["route"] = "retrieve"
    else:
        state["route"] = "direct"

    return state


def retrieve_documents(state: AgentState) -> AgentState:
    """Retrieve relevant documents from the vector store."""
    embeddings = get_embedding_model()
    vector_store = FAISS.load_local(
        Config.VECTOR_STORE_PATH,
        embeddings,
        allow_dangerous_deserialization=True,
    )
    retriever = vector_store.as_retriever(
        search_kwargs={"k": Config.TOP_K}
    )
    documents = retriever.invoke(state["question"])
    state["documents"] = documents
    return state


def grade_documents(state: AgentState) -> AgentState:
    """Filter retrieved documents for relevance."""
    llm = get_llm(provider=state.get("provider"), model=state.get("model"))
    chain = GRADER_PROMPT | llm

    relevant_docs = []
    for doc in state["documents"]:
        result = chain.invoke({
            "question": state["question"],
            "document": doc.page_content,
        })
        if "relevant" in result.content.strip().lower():
            relevant_docs.append(doc)

    state["documents"] = relevant_docs
    return state


def generate_answer(state: AgentState) -> AgentState:
    """Generate an answer using retrieved documents as context."""
    llm = get_llm(provider=state.get("provider"), model=state.get("model"))

    # Format context with source numbers
    context_parts = []
    for i, doc in enumerate(state["documents"], 1):
        source = doc.metadata.get("source", "unknown")
        context_parts.append(f"[Source {i}] ({source}):\n{doc.page_content}")
    context = "\n\n".join(context_parts)

    chain = GENERATION_PROMPT | llm
    result = chain.invoke({
        "context": context,
        "question": state["question"],
    })
    state["generation"] = result.content
    return state


def direct_answer(state: AgentState) -> AgentState:
    """Answer the question directly without retrieval."""
    llm = get_llm(provider=state.get("provider"), model=state.get("model"))
    chain = DIRECT_PROMPT | llm
    result = chain.invoke({"question": state["question"]})
    state["generation"] = result.content
    state["documents"] = []
    return state


# --- Routing Logic ---

def decide_route(state: AgentState) -> str:
    """Conditional edge: route to retrieval or direct answer."""
    return state["route"]


def check_documents(state: AgentState) -> str:
    """Conditional edge: generate if documents found, else direct answer."""
    if state["documents"]:
        return "generate"
    return "direct"


# --- Graph Construction ---

def build_agent() -> StateGraph:
    """Build the LangGraph agent workflow.

    Returns:
        Compiled StateGraph ready for invocation.
    """
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("router", route_question)
    workflow.add_node("retrieve", retrieve_documents)
    workflow.add_node("grade", grade_documents)
    workflow.add_node("generate", generate_answer)
    workflow.add_node("direct", direct_answer)

    # Set entry point
    workflow.set_entry_point("router")

    # Add conditional edges
    workflow.add_conditional_edges(
        "router",
        decide_route,
        {
            "retrieve": "retrieve",
            "direct": "direct",
        },
    )
    workflow.add_edge("retrieve", "grade")
    workflow.add_conditional_edges(
        "grade",
        check_documents,
        {
            "generate": "generate",
            "direct": "direct",
        },
    )
    workflow.add_edge("generate", END)
    workflow.add_edge("direct", END)

    return workflow.compile()


def query(
    question: str,
    provider: str | None = None,
    model: str | None = None,
) -> dict:
    """Run a query through the RAG agent.

    Args:
        question: The user's question.
        provider: LLM provider to use.
        model: Model name to use.

    Returns:
        Dict with 'answer', 'sources', and 'route'.
    """
    agent = build_agent()

    result = agent.invoke({
        "question": question,
        "documents": [],
        "generation": "",
        "route": "",
        "provider": provider or Config.DEFAULT_PROVIDER,
        "model": model or Config.DEFAULT_MODEL,
    })

    sources = [
        {
            "content": doc.page_content[:200],
            "source": doc.metadata.get("source", "unknown"),
        }
        for doc in result.get("documents", [])
    ]

    return {
        "answer": result["generation"],
        "sources": sources,
        "route": result["route"],
        "model": f"{result.get('provider', 'unknown')}/{result.get('model', 'unknown')}",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Query the RAG agent")
    parser.add_argument("--query", "-q", type=str, required=True, help="Question")
    parser.add_argument("--model", "-m", type=str, default=None, help="Model name")
    parser.add_argument("--provider", "-p", type=str, default=None, help="Provider")
    args = parser.parse_args()

    result = query(args.query, provider=args.provider, model=args.model)

    print(f"\nRoute: {result['route']}")
    print(f"Model: {result['model']}")
    print(f"\nAnswer:\n{result['answer']}")

    if result["sources"]:
        print(f"\nSources ({len(result['sources'])}):")
        for i, src in enumerate(result["sources"], 1):
            print(f"  [{i}] {src['source']}: {src['content'][:100]}...")
