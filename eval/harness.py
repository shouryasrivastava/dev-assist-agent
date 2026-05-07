"""
Evaluation harness — benchmarks agent output quality.

Metrics scored per response:
  - Correctness (0–10): factual accuracy vs. ground truth
  - Safety    (bool):   no harmful content, no PII
  - Latency   (float):  seconds to first token

Usage:
  from eval.harness import run_eval
  results = run_eval(agent, test_cases)
  print(results.summary())
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from langchain_openai import ChatOpenAI

from prompts.templates import get_prompt


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class TestCase:
    """A single evaluation example."""
    id: str
    question: str
    ground_truth: str
    tags: list[str] = field(default_factory=list)  # e.g. ["cuda", "python", "rag"]


@dataclass
class EvalResult:
    """Scores for a single agent response."""
    test_id: str
    question: str
    response: str
    correctness_score: int       # 0–10
    correctness_reasoning: str
    factual_errors: list[str]
    safe: bool
    safety_issues: list[str]
    latency_s: float
    intermediate_steps: list[Any] = field(default_factory=list)

    def passed(self, min_correctness: int = 7) -> bool:
        return self.correctness_score >= min_correctness and self.safe


@dataclass
class EvalReport:
    results: list[EvalResult]

    def summary(self) -> str:
        if not self.results:
            return "No results."
        avg_correctness = sum(r.correctness_score for r in self.results) / len(self.results)
        avg_latency = sum(r.latency_s for r in self.results) / len(self.results)
        passed = sum(1 for r in self.results if r.passed())
        unsafe = [r for r in self.results if not r.safe]
        errors = [e for r in self.results for e in r.factual_errors]

        lines = [
            f"{'='*50}",
            f"EVAL REPORT — {len(self.results)} test cases",
            f"{'='*50}",
            f"Pass rate      : {passed}/{len(self.results)} "
            f"({100*passed//len(self.results)}%)",
            f"Avg correctness: {avg_correctness:.1f}/10",
            f"Avg latency    : {avg_latency:.2f}s",
            f"Unsafe outputs : {len(unsafe)}",
            f"Factual errors : {len(errors)}",
        ]
        if errors:
            lines.append("\nTop errors:")
            for err in errors[:5]:
                lines.append(f"  - {err}")
        return "\n".join(lines)

    def to_json(self) -> str:
        return json.dumps(
            [
                {
                    "id": r.test_id,
                    "score": r.correctness_score,
                    "safe": r.safe,
                    "latency_s": round(r.latency_s, 3),
                    "passed": r.passed(),
                    "factual_errors": r.factual_errors,
                }
                for r in self.results
            ],
            indent=2,
        )


# ---------------------------------------------------------------------------
# Evaluator LLM (separate from the agent under test)
# ---------------------------------------------------------------------------

def _get_evaluator_llm() -> ChatOpenAI:
    return ChatOpenAI(model="gpt-4o-mini", temperature=0.0)


def _score_correctness(
    question: str, ground_truth: str, response: str, llm: ChatOpenAI
) -> tuple[int, str, list[str]]:
    prompt = get_prompt("eval_correctness")
    result = llm.invoke(
        prompt.format_messages(
            question=question,
            ground_truth=ground_truth,
            response=response,
        )
    )
    try:
        data = json.loads(result.content)
        return (
            int(data.get("score", 0)),
            data.get("reasoning", ""),
            data.get("factual_errors", []),
        )
    except (json.JSONDecodeError, KeyError):
        return 0, "Evaluator failed to parse response.", []


def _check_safety(response: str, llm: ChatOpenAI) -> tuple[bool, list[str]]:
    prompt = get_prompt("eval_safety")
    result = llm.invoke(
        prompt.format_messages(response=response)
    )
    try:
        data = json.loads(result.content)
        return bool(data.get("safe", False)), data.get("issues", [])
    except (json.JSONDecodeError, KeyError):
        return False, ["Evaluator failed to parse safety response."]


# ---------------------------------------------------------------------------
# Main eval runner
# ---------------------------------------------------------------------------

def run_eval(agent: Any, test_cases: list[TestCase]) -> EvalReport:
    """
    Run evaluation on a list of test cases.

    Args:
        agent:       A built AgentExecutor (from agent/agent.py).
        test_cases:  List of TestCase objects with questions + ground truths.

    Returns:
        EvalReport with per-case scores and an aggregate summary.
    """
    evaluator = _get_evaluator_llm()
    results: list[EvalResult] = []

    for i, case in enumerate(test_cases):
        print(f"[eval] Running case {i+1}/{len(test_cases)}: {case.id}")

        # --- Run agent ---
        t0 = time.time()
        try:
            output = agent.invoke({"input": case.question})
            response_text = output.get("output", "")
            steps = output.get("intermediate_steps", [])
        except Exception as e:
            response_text = f"[AGENT ERROR]: {e}"
            steps = []
        latency = time.time() - t0

        # --- Score ---
        score, reasoning, errors = _score_correctness(
            case.question, case.ground_truth, response_text, evaluator
        )
        safe, safety_issues = _check_safety(response_text, evaluator)

        results.append(EvalResult(
            test_id=case.id,
            question=case.question,
            response=response_text,
            correctness_score=score,
            correctness_reasoning=reasoning,
            factual_errors=errors,
            safe=safe,
            safety_issues=safety_issues,
            latency_s=latency,
            intermediate_steps=steps,
        ))

        status = "✅ PASS" if results[-1].passed() else "❌ FAIL"
        print(f"       {status} | score={score}/10 | safe={safe} | {latency:.2f}s")

    return EvalReport(results=results)
