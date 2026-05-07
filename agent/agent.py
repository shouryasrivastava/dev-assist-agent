"""
Developer Assistant Agent — main entry point.

Architecture:
  - LangChain OpenAI Functions agent (reliable tool calling)
  - Tools: web search, NVIDIA docs lookup, code runner, RAG retrieval
  - Conversation memory: sliding window (last 10 messages)
  - Structured prompt with versioning (see prompts/templates.py)

Usage:
  from agent.agent import build_agent
  agent = build_agent(use_rag=True)
  response = agent.invoke({"input": "How do I use CUDA streams in PyTorch?"})
  print(response["output"])
"""

from __future__ import annotations

import os
from pathlib import Path

from langchain.agents import AgentExecutor, create_openai_functions_agent
from langchain.memory import ConversationBufferWindowMemory
from langchain_openai import ChatOpenAI

from agent.tools import TOOLS
from prompts.templates import get_prompt


def build_agent(
    model: str = "gpt-4o-mini",
    temperature: float = 0.0,
    use_rag: bool = False,
    rag_persist_dir: str = "./chroma_db",
    memory_window: int = 10,
    verbose: bool = False,
) -> AgentExecutor:
    """
    Build and return a configured AgentExecutor.

    Args:
        model:           OpenAI model name. gpt-4o-mini is fast and cheap;
                         swap to gpt-4o for harder reasoning tasks.
        temperature:     0.0 for deterministic outputs (recommended for tools).
        use_rag:         If True, add the ChromaDB retrieval tool.
                         Requires a built index at rag_persist_dir.
        rag_persist_dir: Path to persisted ChromaDB directory.
        memory_window:   Keep last N message pairs in context.
        verbose:         Print agent reasoning steps (useful for debugging).

    Returns:
        A ready-to-invoke LangChain AgentExecutor.
    """
    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError(
            "OPENAI_API_KEY not set. "
            "Add it to your .env file or export it in your shell."
        )

    # --- LLM ---
    llm = ChatOpenAI(model=model, temperature=temperature)

    # --- Tools ---
    tools = list(TOOLS)  # copy so we don't mutate the module-level list

    if use_rag:
        from rag.retriever import build_retrieval_tool
        rag_tool = build_retrieval_tool(persist_dir=rag_persist_dir)
        tools.insert(0, rag_tool)  # prioritize local retrieval

    # --- Prompt ---
    prompt = get_prompt("system_developer_assistant")

    # --- Agent ---
    agent = create_openai_functions_agent(llm=llm, tools=tools, prompt=prompt)

    # --- Memory ---
    memory = ConversationBufferWindowMemory(
        k=memory_window,
        memory_key="chat_history",
        return_messages=True,
    )

    return AgentExecutor(
        agent=agent,
        tools=tools,
        memory=memory,
        verbose=verbose,
        handle_parsing_errors=True,
        max_iterations=8,          # guard against infinite tool loops
        return_intermediate_steps=True,
    )
