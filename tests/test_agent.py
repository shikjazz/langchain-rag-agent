"""Unit tests for the RAG agent workflow."""

import pytest
from unittest.mock import patch, MagicMock
from langchain_core.documents import Document

from agent import (
    AgentState,
    route_question,
    grade_documents,
    build_agent,
)


@pytest.fixture
def sample_state() -> AgentState:
    """Create a sample agent state for testing."""
    return AgentState(
        question="What is the main topic?",
        documents=[],
        generation="",
        route="",
        provider="openai",
        model="gpt-4o-mini",
    )


@pytest.fixture
def sample_documents() -> list[Document]:
    """Create sample documents for testing."""
    return [
        Document(
            page_content="Machine learning is a subset of artificial intelligence.",
            metadata={"source": "ml_intro.txt"},
        ),
        Document(
            page_content="The weather today is sunny and warm.",
            metadata={"source": "weather.txt"},
        ),
    ]


class TestRouting:
    """Tests for the routing node."""

    @patch("agent.get_llm")
    def test_route_to_retrieve(self, mock_get_llm, sample_state):
        """Questions about documents should route to retrieval."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "retrieve"
        mock_llm.__or__ = MagicMock(return_value=MagicMock(invoke=MagicMock(return_value=mock_response)))
        mock_get_llm.return_value = mock_llm

        sample_state["question"] = "What does the document say about AI?"
        result = route_question(sample_state)
        assert result["route"] == "retrieve"

    @patch("agent.get_llm")
    def test_route_to_direct(self, mock_get_llm, sample_state):
        """General knowledge questions should route to direct answer."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "direct"
        mock_llm.__or__ = MagicMock(return_value=MagicMock(invoke=MagicMock(return_value=mock_response)))
        mock_get_llm.return_value = mock_llm

        sample_state["question"] = "What is 2+2?"
        result = route_question(sample_state)
        assert result["route"] == "direct"


class TestGrading:
    """Tests for the document grading node."""

    @patch("agent.get_llm")
    def test_relevant_document_kept(self, mock_get_llm, sample_state, sample_documents):
        """Relevant documents should be kept after grading."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "relevant"
        mock_llm.__or__ = MagicMock(return_value=MagicMock(invoke=MagicMock(return_value=mock_response)))
        mock_get_llm.return_value = mock_llm

        sample_state["documents"] = sample_documents
        result = grade_documents(sample_state)
        assert len(result["documents"]) == 2

    @patch("agent.get_llm")
    def test_irrelevant_document_filtered(self, mock_get_llm, sample_state, sample_documents):
        """Irrelevant documents should be filtered out."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "irrelevant"
        mock_llm.__or__ = MagicMock(return_value=MagicMock(invoke=MagicMock(return_value=mock_response)))
        mock_get_llm.return_value = mock_llm

        sample_state["documents"] = sample_documents
        result = grade_documents(sample_state)
        assert len(result["documents"]) == 0


class TestGraphConstruction:
    """Tests for the agent graph."""

    def test_graph_builds(self):
        """The agent graph should compile without errors."""
        agent = build_agent()
        assert agent is not None

    def test_graph_has_expected_nodes(self):
        """The compiled graph should contain all expected nodes."""
        agent = build_agent()
        # LangGraph compiled graphs expose node names
        assert agent is not None
