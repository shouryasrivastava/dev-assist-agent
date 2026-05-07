"""
RAG retrieval tool — wraps ChromaDB as a LangChain tool the agent can call.
"""

from __future__ import annotations

from langchain.tools import Tool
from langchain_community.vectorstores import Chroma

from rag.indexer import load_index


def build_retrieval_tool(
    persist_dir: str = "./chroma_db",
    k: int = 4,
    score_threshold: float = 0.3,
) -> Tool:
    """
    Build a LangChain Tool that performs similarity search over the local
    ChromaDB index and returns the top-k most relevant chunks.

    Args:
        persist_dir:      Path to persisted ChromaDB directory.
        k:                Number of chunks to retrieve.
        score_threshold:  Minimum cosine similarity score (0–1).

    Returns:
        A LangChain Tool ready to add to an agent's tool list.
    """
    vectorstore: Chroma = load_index(persist_dir)
    retriever = vectorstore.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"k": k, "score_threshold": score_threshold},
    )

    def retrieve(query: str) -> str:
        """Retrieve relevant document chunks for the query."""
        docs = retriever.invoke(query)
        if not docs:
            return "No relevant documents found for this query."

        parts = []
        for i, doc in enumerate(docs):
            source = doc.metadata.get("source", "unknown")
            start = doc.metadata.get("start_index", "?")
            parts.append(
                f"[chunk_{i}] (source: {source}, offset: {start})\n"
                f"{doc.page_content.strip()}"
            )
        return "\n\n---\n\n".join(parts)

    return Tool(
        name="retrieve_docs",
        func=retrieve,
        description=(
            "Search the local knowledge base for relevant documentation, "
            "code examples, or engineering notes. Use this before web_search "
            "for questions about indexed internal docs or known tech topics. "
            "Input: a natural language search query."
        ),
    )
