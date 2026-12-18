"""Prompt templates for the RAG agent workflow."""

from langchain_core.prompts import ChatPromptTemplate

# Router prompt: decides if retrieval is needed
ROUTER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a routing assistant. Given a user question, determine whether
it requires document retrieval or can be answered directly.

Respond with ONLY one of:
- "retrieve" if the question needs information from documents
- "direct" if it's a general question you can answer without documents

Examples:
- "What does the document say about X?" -> retrieve
- "What is the capital of France?" -> direct
- "Summarize the key findings" -> retrieve
- "What is 2+2?" -> direct"""),
    ("human", "{question}"),
])

# Document grading prompt: filters relevant documents
GRADER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a document relevance grader. Given a user question
and a retrieved document chunk, determine if the document is relevant.

Respond with ONLY "relevant" or "irrelevant".

Be generous in grading: if the document contains any information that could
help answer the question, grade it as relevant."""),
    ("human", "Question: {question}\n\nDocument:\n{document}"),
])

# Generation prompt: creates the final answer with citations
GENERATION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant that answers questions based on
the provided context documents. Follow these rules:

1. Answer based ONLY on the provided context
2. If the context doesn't contain enough information, say so clearly
3. Cite specific documents using [Source N] notation
4. Be concise but thorough
5. If multiple sources agree, synthesize them into a coherent answer"""),
    ("human", """Context documents:
{context}

Question: {question}

Provide a well-structured answer with source citations."""),
])

# Direct answer prompt: for questions that don't need retrieval
DIRECT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Answer the question directly and concisely."),
    ("human", "{question}"),
])
