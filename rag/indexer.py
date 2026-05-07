"""
Document ingestion and ChromaDB indexing.
Supports plain text, markdown, and PDF (via pypdf).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List

import chromadb
from chromadb.config import Settings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    DirectoryLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
)
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHROMA_PERSIST_DIR = "./chroma_db"
COLLECTION_NAME = "dev_docs"
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64


def get_embeddings() -> HuggingFaceEmbeddings:
    """Local embeddings — no API key required."""
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------

def load_documents(docs_dir: str) -> list:
    """
    Load .txt and .md files from a directory.
    Extend loaders list to add PDF, HTML, etc.
    """
    loaders = [
        DirectoryLoader(docs_dir, glob="**/*.txt", loader_cls=TextLoader,
                        loader_kwargs={"encoding": "utf-8"}),
        DirectoryLoader(docs_dir, glob="**/*.md",
                        loader_cls=UnstructuredMarkdownLoader),
    ]
    documents = []
    for loader in loaders:
        try:
            documents.extend(loader.load())
        except Exception as e:
            print(f"[indexer] Warning: loader failed — {e}")
    return documents


def split_documents(documents: list) -> list:
    """Chunk documents for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )
    return splitter.split_documents(documents)


def build_index(docs_dir: str, persist_dir: str = CHROMA_PERSIST_DIR) -> Chroma:
    """
    Load documents from docs_dir, embed, and persist to ChromaDB.
    Returns the vector store ready for retrieval.
    """
    print(f"[indexer] Loading documents from: {docs_dir}")
    documents = load_documents(docs_dir)
    if not documents:
        raise ValueError(f"No documents found in {docs_dir}. "
                         "Add .txt or .md files to index.")

    print(f"[indexer] Loaded {len(documents)} document(s). Splitting...")
    chunks = split_documents(documents)
    print(f"[indexer] Created {len(chunks)} chunks. Embedding...")

    embeddings = get_embeddings()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=persist_dir,
    )
    print(f"[indexer] Index built. Persisted to: {persist_dir}")
    return vectorstore


def load_index(persist_dir: str = CHROMA_PERSIST_DIR) -> Chroma:
    """Load an existing ChromaDB index from disk."""
    if not Path(persist_dir).exists():
        raise FileNotFoundError(
            f"No index found at '{persist_dir}'. Run build_index() first."
        )
    embeddings = get_embeddings()
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=persist_dir,
    )
