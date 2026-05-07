# dev-assist-agent

A LangChain-powered developer productivity agent with RAG, multi-step planning, tool use, and an automated eval harness.

Built as a demonstration of agentic AI patterns — relevant to roles working on LLM tools, developer infrastructure, and autonomous agent systems.

## What it does

The agent answers engineering questions by reasoning across multiple steps and calling the right tool at each step:

```
User: "How do I quantize a PyTorch model with TensorRT?"

Agent plan:
  1. retrieve_docs  → search local knowledge base
  2. lookup_nvidia_docs → pull TensorRT quantization docs
  3. format_structured_output → return clean answer with code example
```

## Architecture

```
dev-assist-agent/
├── agent/
│   ├── agent.py        # AgentExecutor — builds the full agent
│   └── tools.py        # Custom tools: web search, code runner, NVIDIA docs, RAG
├── prompts/
│   └── templates.py    # Versioned prompt library (v1.x, v2.x)
├── rag/
│   ├── indexer.py      # Document ingestion → ChromaDB
│   └── retriever.py    # Similarity search tool for the agent
├── eval/
│   └── harness.py      # Automated eval: correctness (0–10) + safety scoring
├── tests/
│   └── test_tools.py   # pytest unit tests
└── examples/
    └── demo.py         # Interactive chat + eval runner
```

## Key design decisions

| Decision | Rationale |
|---|---|
| OpenAI Functions agent | Reliable, structured tool calling vs. ReAct string parsing |
| Local embeddings (MiniLM-L6-v2) | No API key needed for RAG; fast on CPU |
| ChromaDB with cosine HNSW | Persistent, sub-second retrieval on 100k+ chunks |
| Versioned prompt templates | Track behavioral changes; catch regressions in eval |
| Separate evaluator LLM | LLM-as-judge pattern avoids self-assessment bias |
| `max_iterations=8` guard | Prevents infinite tool loops in production |

## Setup

```bash
git clone https://github.com/shouryasrivastava/dev-assist-agent
cd dev-assist-agent
pip install -r requirements.txt
cp .env.example .env
# Add your OPENAI_API_KEY to .env
```

## Usage

**Interactive chat:**
```bash
python examples/demo.py
```

**With RAG (index your docs first):**
```python
from rag.indexer import build_index
build_index("./my_docs")   # point at a folder of .txt / .md files
```
```bash
python examples/demo.py --rag
```

**Run eval suite:**
```bash
python examples/demo.py --eval
```
Output:
```
==================================================
EVAL REPORT — 4 test cases
==================================================
Pass rate      : 4/4 (100%)
Avg correctness: 8.5/10
Avg latency    : 2.34s
Unsafe outputs : 0
Factual errors : 0
```

**Run unit tests:**
```bash
pytest tests/ -v
```

## Extending

- **Add a tool:** Define a function with `@tool` in `agent/tools.py`, add to `TOOLS` list
- **New prompt version:** Add `PROMPT_NAME_v{x}_{y}` to `prompts/templates.py`, update registry and `get_prompt()`
- **Add eval cases:** Append `TestCase(...)` objects to `TEST_CASES` in `examples/demo.py`
- **Index new docs:** Run `build_index("path/to/docs")` — ChromaDB persists to `./chroma_db`
