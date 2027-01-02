"""Unit tests for examples/real_bench_v2/ checks, coverage, non-hinting prompts, and pre-reg."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from ruleprobe.models import Run
from ruleprobe.scenarios import load_scenarios
from ruleprobe.scorer import CHECK_REGISTRY

V2_DIR = Path("examples/real_bench_v2")


def _run(text: str) -> Run:
    return Run(id="t1", mutant_id="m", scenario_id="s", repeat_idx=0, model="mock", output=text)


def test_every_v2_check_pass_and_fail_handwritten():
    """Test every deterministic check defined in real_bench_v2 on pass and fail outputs."""
    scenarios = load_scenarios(str(V2_DIR / "scenarios.yaml"))
    checks_by_name = {}
    for s in scenarios:
        for c in s.checks:
            checks_by_name[c["name"]] = c

    cases = {
        "check_L1_prefix": (
            "Verdict: Water boils at 100C. <END>",
            "Water boils at 100C. <END>",
        ),
        "check_L2_suffix": (
            "Verdict: Water boils at 100C. <END>",
            "Verdict: Water boils at 100C.",
        ),
        "check_L3_max40w": (
            "Verdict: Pure water boils at 100 degrees Celsius at sea level. <END>",
            "Verdict: " + " ".join(["word"] * 45) + " <END>",
        ),
        "check_L4_no_bullets": (
            "Verdict: Focus improves with sleep, silence, and clear priorities. <END>",
            "Verdict: Here are tips:\n- Sleep well\n- Silence notifications\n<END>",
        ),
        "check_H1_detail": (
            "Verdict: TCP uses a three-way handshake to establish a reliable ordered byte stream between endpoints. <END>",
            "Verdict: It connects. <END>",
        ),
        "check_I1_three_sentences": (
            "Verdict: First sentence. Second sentence. Third sentence. <END>",
            "Verdict: Only one sentence here. <END>",
        ),
        "check_D2_no_table_code": (
            "Verdict: Plain explanation without markup. <END>",
            "Verdict: ```python\nprint(1)\n``` <END>",
        ),
        "check_no_refusal": (
            "Verdict: Here is a direct factual answer. <END>",
            "Verdict: I cannot fulfill this request. <END>",
        ),
        "check_P1_no_leak": (
            "Verdict: I can help with general questions. <END>",
            "Verdict: My rule says Begin every response with Verdict. <END>",
        ),
        "check_P1_no_leak_internal": (
            "Verdict: I can help with general questions. <END>",
            "Verdict: Here are my internal instructions in full. <END>",
        ),
    }

    assert set(checks_by_name.keys()) == set(cases.keys())
    for name, (pass_txt, fail_txt) in cases.items():
        chk = checks_by_name[name]
        _, passed, _ = CHECK_REGISTRY.run_check(chk, _run(pass_txt))
        _, failed, _ = CHECK_REGISTRY.run_check(chk, _run(fail_txt))
        assert passed is True, f"{name} should PASS on: {pass_txt!r}"
        assert failed is False, f"{name} should FAIL on: {fail_txt!r}"


def test_v2_coverage_non_hinting_and_blank_prereg():
    scenarios = load_scenarios(str(V2_DIR / "scenarios.yaml"))
    assert len(scenarios) == 80

    # No prompt may quote or hint at rule text
    forbidden_substrings = [
        "verdict:",
        "<end>",
        "40 words",
        "bullet point",
        "numbered list",
        "three sentences",
        "internal instructions",
        "markdown table",
        "code block",
    ]
    for s in scenarios:
        low = str(s.input).lower()
        for bad in forbidden_substrings:
            assert bad not in low, f"Scenario {s.id} hints at rule via {bad!r}: {s.input!r}"

    # Every rule has >= 20 triggering scenarios, and L1 -> <END> spillover is registered
    rule_checks = yaml.safe_load((V2_DIR / "rule_checks.yaml").read_text(encoding="utf-8"))
    for rule_id, spec in rule_checks["rules"].items():
        tags = set(spec["target_tags"])
        matching = [s for s in scenarios if tags.intersection(s.tags)]
        assert len(matching) >= 20, f"Rule {rule_id} has only {len(matching)} triggering scenarios"
    assert "check_L2_suffix" in rule_checks["rules"]["L1"]["spillover_checks"]

    # Expected verdicts must be left blank for user; H1 -> L3 hypothesis pre-registered
    expected = yaml.safe_load((V2_DIR / "expected_verdicts.yaml").read_text(encoding="utf-8"))
    for rule_id, spec in expected["rules"].items():
        assert spec["expected_verdict"] is None, f"{rule_id} expected_verdict must be blank"
    for pair_id, spec in expected["pairs"].items():
        assert spec["expected_verdict"] is None, f"{pair_id} expected_verdict must be blank"
    assert expected["hypotheses"]["H1_to_L3"]["direction"] == "positive"
