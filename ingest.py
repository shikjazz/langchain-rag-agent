"""Document ingestion pipeline.

Loads documents, splits them into chunks, generates embeddings,
and stores them in a FAISS vector store.
"""

import argparse
import os

from langchain_community.document_loaders import (
    DirectoryLoader,
    TextLoader,
    PyPDFLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from config import Config
from llm_factory import get_embedding_model


def load_documents(source_dir: str) -> list:
    """Load documents from a directory.

    Supports .txt, .md, and .pdf files.

    Args:
        source_dir: Path to the directory containing documents.

    Returns:
        List of loaded documents.
    """
    documents = []

    # Load text files
    txt_loader = DirectoryLoader(
        source_dir,
        glob="**/*.txt",
        loader_cls=TextLoader,
        show_progress=True,
    )
    documents.extend(txt_loader.load())

    # Load markdown files
    md_loader = DirectoryLoader(
        source_dir,
        glob="**/*.md",
        loader_cls=TextLoader,
        show_progress=True,
    )
    documents.extend(md_loader.load())

    # Load PDF files
    pdf_loader = DirectoryLoader(
        source_dir,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=True,
    )
    documents.extend(pdf_loader.load())

    print(f"Loaded {len(documents)} documents from {source_dir}")
    return documents


def chunk_documents(documents: list, chunk_size: int, chunk_overlap: int) -> list:
    """Split documents into chunks.

    Args:
        documents: List of documents to split.
        chunk_size: Maximum characters per chunk.
        chunk_overlap: Overlap between consecutive chunks.

    Returns:
        List of document chunks.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks (size={chunk_size}, overlap={chunk_overlap})")
    return chunks


def create_vector_store(chunks: list, store_path: str) -> FAISS:
    """Create and persist a FAISS vector store from document chunks.

    Args:
        chunks: List of document chunks.
        store_path: Path to save the vector store.

    Returns:
        FAISS vector store instance.
    """
    embeddings = get_embedding_model()
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(store_path)
    print(f"Vector store saved to {store_path} ({len(chunks)} vectors)")
    return vector_store


def ingest(source_dir: str, chunk_size: int = None, chunk_overlap: int = None):
    """Run the full ingestion pipeline.

    Args:
        source_dir: Path to documents directory.
        chunk_size: Override chunk size from config.
        chunk_overlap: Override chunk overlap from config.
    """
    chunk_size = chunk_size or Config.CHUNK_SIZE
    chunk_overlap = chunk_overlap or Config.CHUNK_OVERLAP

    documents = load_documents(source_dir)
    if not documents:
        print(f"No documents found in {source_dir}")
        return

    chunks = chunk_documents(documents, chunk_size, chunk_overlap)
    create_vector_store(chunks, Config.VECTOR_STORE_PATH)
    print("Ingestion complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest documents into vector store")
    parser.add_argument("--source", type=str, default="./docs", help="Source directory")
    parser.add_argument("--chunk-size", type=int, default=None, help="Chunk size")
    parser.add_argument("--chunk-overlap", type=int, default=None, help="Chunk overlap")
    args = parser.parse_args()

    ingest(args.source, args.chunk_size, args.chunk_overlap)
