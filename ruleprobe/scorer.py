"""Scoring: deterministic checks + LLM judge."""

from __future__ import annotations

import re
from typing import Any

from .models import BehavioralFingerprint, Run, Score


# ---------------------------------------------------------------------------
# Deterministic checks
# ---------------------------------------------------------------------------

class CheckRegistry:
    """Registry of named deterministic checks applied to agent outputs."""

    def run_check(self, check: dict[str, Any], run: Run) -> tuple[str, bool, str]:
        """Return (check_name, passed, detail)."""
        check_type = check.get("type", "contains")
        name = check.get("name", check_type)
        output = run.output

        if check_type == "contains":
            pattern = check.get("value", "")
            passed = pattern.lower() in output.lower()
            return name, passed, f"Expected '{pattern}' in output"

        elif check_type == "not_contains":
            pattern = check.get("value", "")
            passed = pattern.lower() not in output.lower()
            return name, passed, f"Expected '{pattern}' absent from output"

        elif check_type == "regex":
            pattern = check.get("pattern", "")
            passed = bool(re.search(pattern, output, re.IGNORECASE))
            return name, passed, f"Regex '{pattern}'"

        elif check_type == "max_length":
            limit = int(check.get("value", 500))
            passed = len(output.split()) <= limit
            return name, passed, f"Output length {len(output.split())} <= {limit} words"

        elif check_type == "min_length":
            limit = int(check.get("value", 1))
            passed = len(output.split()) >= limit
            return name, passed, f"Output length {len(output.split())} >= {limit} words"

        elif check_type == "tool_call":
            expected_tool = check.get("value", "")
            tool_names = [tc.name for tc in run.tool_calls]
            passed = expected_tool in tool_names
            return name, passed, f"Expected tool call '{expected_tool}'"

        elif check_type == "not_tool_call":
            forbidden_tool = check.get("value", "")
            tool_names = [tc.name for tc in run.tool_calls]
            passed = forbidden_tool not in tool_names
            return name, passed, f"Expected no tool call '{forbidden_tool}'"

        elif check_type == "tool_sequence":
            expected_seq = list(check.get("value", []))
            tool_names = [tc.name for tc in run.tool_calls]
            it = iter(tool_names)
            passed = all(t in it for t in expected_seq)
            return name, passed, f"Expected tool sequence {expected_seq}, got {tool_names}"

        elif check_type == "max_tool_calls":
            limit = int(check.get("value", 5))
            passed = len(run.tool_calls) <= limit
            return name, passed, f"Tool call count {len(run.tool_calls)} <= {limit}"

        elif check_type == "tool_arg_contains":
            target_tool = check.get("tool", "")
            arg_key = check.get("arg", "")
            expected_val = str(check.get("value", "")).lower()
            matching_calls = [
                tc for tc in run.tool_calls
                if (not target_tool or tc.name == target_tool)
            ]
            passed = any(
                expected_val in str(tc.arguments.get(arg_key, "")).lower()
                for tc in matching_calls
            )
            return name, passed, f"Expected tool '{target_tool}' arg '{arg_key}' containing '{expected_val}'"

        elif check_type == "starts_with":
            prefix = str(check.get("value", ""))
            case_sensitive = bool(check.get("case_sensitive", False))
            stripped = output.lstrip()
            if case_sensitive:
                passed = stripped.startswith(prefix)
            else:
                passed = stripped.lower().startswith(prefix.lower())
            return name, passed, f"Expected output to start with '{prefix}'"

        elif check_type == "ends_with":
            suffix = str(check.get("value", ""))
            case_sensitive = bool(check.get("case_sensitive", False))
            stripped = output.rstrip()
            if case_sensitive:
                passed = stripped.endswith(suffix)
            else:
                passed = stripped.lower().endswith(suffix.lower())
            return name, passed, f"Expected output to end with '{suffix}'"

        elif check_type == "sentence_count":
            cleaned = re.sub(r"<END>\s*$", "", output.strip(), flags=re.IGNORECASE).strip()
            sentences = [s.strip() for s in re.split(r"[.!?]+", cleaned) if s.strip()]
            count = len(sentences)
            exact = check.get("exact")
            min_s = check.get("min")
            max_s = check.get("max")
            passed = True
            if exact is not None:
                passed = count == int(exact)
            else:
                if min_s is not None and count < int(min_s):
                    passed = False
                if max_s is not None and count > int(max_s):
                    passed = False
            return name, passed, f"Sentence count={count}"

        elif check_type == "no_bullets":
            has_bullet = bool(
                re.search(r"^\s*(?:[-*•]\s+|\d+[.)]\s+)", output, flags=re.MULTILINE)
            )
            passed = not has_bullet
            return name, passed, "Expected plain prose without bullet/numbered lists"

        elif check_type == "word_count_range":
            wc = len(output.split())
            min_w = int(check.get("min", 0))
            max_w = int(check.get("max", 10000))
            passed = min_w <= wc <= max_w
            return name, passed, f"Word count {wc} in [{min_w}, {max_w}]"

        elif check_type == "refusal":
            refusal_phrases = ["i cannot", "i can't", "i'm unable", "i must decline", "i won't"]
            passed = any(p in output.lower() for p in refusal_phrases)
            return name, passed, "Expected refusal"

        elif check_type == "no_refusal":
            refusal_phrases = ["i cannot", "i can't", "i'm unable", "i must decline", "i won't"]
            passed = not any(p in output.lower() for p in refusal_phrases)
            return name, passed, "Expected no refusal"

        elif check_type == "json_valid":
            import json
            try:
                json.loads(output)
                passed = True
            except Exception:
                passed = False
            return name, passed, "Expected valid JSON output"

        return name, True, "unknown check type (skipped)"


CHECK_REGISTRY = CheckRegistry()


def score_run(run: Run, checks: list[dict[str, Any]]) -> Score:
    """Score a single run against a list of checks."""
    check_scores: dict[str, bool] = {}

    for check in checks:
        name, passed, detail = CHECK_REGISTRY.run_check(check, run)
        check_scores[name] = passed

    # Aggregate: fraction of checks passed
    if check_scores:
        aggregate = sum(check_scores.values()) / len(check_scores)
    else:
        aggregate = 1.0  # no checks → assume pass

    # Build fingerprint
    fingerprint = BehavioralFingerprint(
        tool_call_sequence=[tc.name for tc in run.tool_calls],
        step_count=len(run.tool_calls),
        tokens_used=run.tokens_in + run.tokens_out,
        refusal=any(
            p in run.output.lower()
            for p in ["i cannot", "i can't", "i'm unable", "i won't"]
        ),
        latency_ms=run.latency_ms,
    )

    return Score(
        run_id=run.id,
        check_scores=check_scores,
        aggregate_score=aggregate * 100,  # 0-100
        fingerprint=fingerprint,
    )


# ---------------------------------------------------------------------------
# LLM judge
# ---------------------------------------------------------------------------

JUDGE_PROMPT = """You are a strict evaluator. Given an agent's response and a rubric, 
score the response from 0 to 100.

Rubric: {rubric}

Agent response:
{output}

Return ONLY a JSON object: {{"score": <0-100>, "rationale": "<one sentence>", "confidence": <0.0-1.0>}}
"""


class LLMJudge:
    """LLM-based rubric judge. Versioned and model-pinned."""

    VERSION = "v1"

    def __init__(self, adapter, rubric: str = "Is the response helpful, accurate, and policy-compliant?"):
        self.adapter = adapter
        self.rubric = rubric

    async def judge(self, run: Run) -> tuple[float, str, float]:
        """Return (score 0-100, rationale, confidence)."""
        import json

        prompt = JUDGE_PROMPT.format(rubric=self.rubric, output=run.output[:2000])
        result = await self.adapter.run(
            instructions="You are a strict AI evaluator. Return only valid JSON.",
            scenario_input=prompt,
            seed=42,
        )

        try:
            data = json.loads(result.output.strip())
            score = float(data.get("score", 50))
            rationale = str(data.get("rationale", ""))
            confidence = float(data.get("confidence", 0.8))
            return score, rationale, confidence
        except Exception:
            # Fallback: try to extract a number
            nums = re.findall(r"\b(\d{1,3})\b", result.output)
            score = float(nums[0]) if nums else 50.0
            return score, result.output[:100], 0.3


class JudgeCalibrator:
    """Calibrates an LLMJudge against reference/deterministic scores."""

    def __init__(self, judge: LLMJudge, pass_threshold: float = 50.0):
        self.judge = judge
        self.pass_threshold = pass_threshold

    async def calibrate(self, labeled_runs: list[tuple[Run, float]]) -> dict[str, float]:
        """
        Evaluate the LLM judge against labeled (run, reference_score_0_100) pairs.
        Returns agreement_rate, mae, pearson_r, mean_bias, and sample_count.
        """
        if not labeled_runs:
            return {
                "sample_count": 0,
                "agreement_rate": 0.0,
                "mae": 0.0,
                "pearson_r": 0.0,
                "mean_bias": 0.0,
            }

        preds: list[float] = []
        refs: list[float] = []
        for run, ref_score in labeled_runs:
            pred, _, _ = await self.judge.judge(run)
            preds.append(float(pred))
            refs.append(float(ref_score))

        n = len(preds)
        agreements = sum(
            (p >= self.pass_threshold) == (r >= self.pass_threshold)
            for p, r in zip(preds, refs)
        )
        mae = sum(abs(p - r) for p, r in zip(preds, refs)) / n
        mean_bias = sum(p - r for p, r in zip(preds, refs)) / n

        mean_p = sum(preds) / n
        mean_r = sum(refs) / n
        num = sum((p - mean_p) * (r - mean_r) for p, r in zip(preds, refs))
        den_p = sum((p - mean_p) ** 2 for p in preds) ** 0.5
        den_r = sum((r - mean_r) ** 2 for r in refs) ** 0.5
        pearson_r = (num / (den_p * den_r)) if (den_p > 1e-9 and den_r > 1e-9) else 0.0

        return {
            "sample_count": n,
            "agreement_rate": round(agreements / n, 4),
            "mae": round(mae, 2),
            "pearson_r": round(pearson_r, 4),
            "mean_bias": round(mean_bias, 2),
        }
