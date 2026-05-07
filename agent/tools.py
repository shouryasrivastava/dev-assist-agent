"""
Custom tools for the developer assistant agent.
Each tool exposes a capability the agent can call during multi-step reasoning.
"""

from __future__ import annotations

import json
import subprocess
from typing import Optional

from langchain.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun

# ---------------------------------------------------------------------------
# Built-in search tool (no API key needed)
# ---------------------------------------------------------------------------

web_search = DuckDuckGoSearchRun(
    name="web_search",
    description=(
        "Search the web for up-to-date information about APIs, libraries, "
        "error messages, or engineering concepts. Use when you need current "
        "docs or haven't seen the topic in your training data."
    ),
)


# ---------------------------------------------------------------------------
# Code analysis tool
# ---------------------------------------------------------------------------

@tool
def explain_code(code_snippet: str) -> str:
    """
    Explain what a code snippet does in plain English.
    Input should be the raw code as a string.
    Returns a structured explanation: purpose, key logic, potential issues.
    """
    # This is a pass-through tool — the agent itself (an LLM) will handle
    # the explanation. The tool call triggers a dedicated explanation prompt.
    return f"[CODE_EXPLAIN_REQUEST]\n{code_snippet}"


@tool
def run_python_snippet(code: str) -> str:
    """
    Execute a short, safe Python snippet and return stdout + stderr.
    Use ONLY for deterministic computations (math, string ops, data transforms).
    Do NOT use for file I/O, network calls, or anything with side effects.
    Input: a Python code string (no imports needed for builtins).
    """
    try:
        result = subprocess.run(
            ["python3", "-c", code],
            capture_output=True,
            text=True,
            timeout=5,
        )
        stdout = result.stdout.strip()
        stderr = result.stderr.strip()
        if result.returncode != 0:
            return f"Error (exit {result.returncode}):\n{stderr}"
        return stdout if stdout else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: execution timed out (5s limit)"
    except Exception as e:
        return f"Error: {e}"


@tool
def lookup_nvidia_docs(query: str) -> str:
    """
    Search NVIDIA developer documentation for CUDA, TensorRT, cuDNN,
    NIM, Triton Inference Server, or other NVIDIA SDK topics.
    Input: a natural language query about an NVIDIA technology.
    Returns: relevant documentation excerpts or guidance.
    """
    # Delegates to web search scoped to NVIDIA docs
    searcher = DuckDuckGoSearchRun()
    return searcher.run(f"site:docs.nvidia.com OR site:developer.nvidia.com {query}")


@tool
def format_structured_output(data: str, schema: Optional[str] = None) -> str:
    """
    Format raw agent output into a clean structured response.
    Input: data (string or JSON), optional schema describing expected fields.
    Returns: formatted JSON or markdown table.
    """
    try:
        parsed = json.loads(data)
        return json.dumps(parsed, indent=2)
    except json.JSONDecodeError:
        # Not JSON — return as formatted markdown
        lines = [line.strip() for line in data.strip().split("\n") if line.strip()]
        return "\n".join(f"- {line}" for line in lines)


# ---------------------------------------------------------------------------
# Tool registry
# ---------------------------------------------------------------------------

TOOLS = [
    web_search,
    explain_code,
    run_python_snippet,
    lookup_nvidia_docs,
    format_structured_output,
]
