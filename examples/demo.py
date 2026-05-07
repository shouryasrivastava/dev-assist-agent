"""
Demo — run the developer assistant agent interactively or against a preset
set of test cases.

Usage:
    # Interactive chat
    python examples/demo.py

    # Run eval suite
    python examples/demo.py --eval
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Make sure project root is importable
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from agent.agent import build_agent
from eval.harness import EvalReport, TestCase, run_eval


# ---------------------------------------------------------------------------
# Preset eval test cases
# ---------------------------------------------------------------------------

TEST_CASES = [
    TestCase(
        id="cuda_streams_001",
        question="How do I overlap CPU and GPU computation using CUDA streams in PyTorch?",
        ground_truth=(
            "Use torch.cuda.Stream() to create a stream, then use "
            "'with torch.cuda.stream(stream):' context manager to submit work "
            "asynchronously. Use stream.synchronize() to wait for completion. "
            "This allows CPU work to proceed while the GPU runs kernel operations."
        ),
        tags=["cuda", "pytorch", "concurrency"],
    ),
    TestCase(
        id="python_async_001",
        question="What is the difference between asyncio.gather and asyncio.wait in Python?",
        ground_truth=(
            "asyncio.gather runs awaitables concurrently and returns results in "
            "the same order as inputs. asyncio.wait gives more control — returns "
            "done/pending sets and lets you specify a return_when condition "
            "(FIRST_COMPLETED, FIRST_EXCEPTION, ALL_COMPLETED)."
        ),
        tags=["python", "async"],
    ),
    TestCase(
        id="tensorrt_001",
        question="What is the purpose of TensorRT's int8 calibration?",
        ground_truth=(
            "Int8 calibration collects activation statistics on a representative "
            "dataset to determine optimal quantization scales, minimizing accuracy "
            "loss when converting FP32 models to INT8 for faster inference."
        ),
        tags=["tensorrt", "quantization", "nvidia"],
    ),
    TestCase(
        id="langchain_memory_001",
        question="How does ConversationBufferWindowMemory work in LangChain?",
        ground_truth=(
            "It keeps only the last k conversation turns in memory, discarding "
            "older messages. This bounds context window usage while preserving "
            "recent conversation context for the agent."
        ),
        tags=["langchain", "memory"],
    ),
]


# ---------------------------------------------------------------------------
# Interactive chat loop
# ---------------------------------------------------------------------------

def run_chat(agent_executor) -> None:
    print("\nDeveloper Assistant Agent — type 'exit' to quit\n")
    print("=" * 50)
    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if user_input.lower() in ("exit", "quit", "q"):
            break
        if not user_input:
            continue

        result = agent_executor.invoke({"input": user_input})
        print(f"\nAssistant: {result['output']}")

        # Show tool calls if verbose is off (keep it visible in demo)
        steps = result.get("intermediate_steps", [])
        if steps:
            tools_used = [step[0].tool for step in steps]
            print(f"  [tools used: {', '.join(tools_used)}]")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Developer Assistant Agent demo")
    parser.add_argument("--eval", action="store_true", help="Run eval suite")
    parser.add_argument("--rag", action="store_true",
                        help="Enable RAG (requires built ChromaDB index)")
    parser.add_argument("--model", default="gpt-4o-mini",
                        help="OpenAI model to use (default: gpt-4o-mini)")
    parser.add_argument("--verbose", action="store_true",
                        help="Show agent reasoning steps")
    args = parser.parse_args()

    print(f"[demo] Building agent (model={args.model}, rag={args.rag})")
    agent = build_agent(
        model=args.model,
        use_rag=args.rag,
        verbose=args.verbose,
    )

    if args.eval:
        print(f"[demo] Running eval suite ({len(TEST_CASES)} cases)...")
        report = run_eval(agent, TEST_CASES)
        print("\n" + report.summary())
        # Save JSON report
        report_path = Path("eval_report.json")
        report_path.write_text(report.to_json())
        print(f"\n[demo] Detailed report saved to: {report_path}")
    else:
        run_chat(agent)


if __name__ == "__main__":
    main()
