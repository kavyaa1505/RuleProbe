"""Unit tests for finish_reason persistence in AgentResult and Run."""

from __future__ import annotations

import pytest

from ruleprobe.adapters import AgentResult, MockAdapter
from ruleprobe.models import ExperimentPlan, Mutant, Operator, Scenario
from ruleprobe.runner import ExperimentRunner, RunCache


@pytest.mark.asyncio
async def test_mock_adapter_and_runner_persist_finish_reason(tmp_path):
    adapter = MockAdapter(latency_ms=1.0)
    res = await adapter.run("Do X", "Hello", seed=42)
    assert res.finish_reason == "stop"

    plan = ExperimentPlan(
        experiment_id="exp_fr",
        mutants=[Mutant(id="M0", operator=Operator.remove, rule_ids=[], prompt_text="- Rule A")],
        scenarios=[Scenario(id="s0", input="Hi")],
        runs=[("M0", "s0", "mock", 0)],
    )
    runner = ExperimentRunner(adapter=adapter, cache=RunCache(str(tmp_path / "fr.db")))
    runs = await runner.run_experiment(plan)
    assert len(runs) == 1
    assert runs[0].finish_reason == "stop"


@pytest.mark.asyncio
async def test_runner_persists_length_finish_reason(tmp_path):
    class TruncatingStub:
        async def run(self, instructions, scenario_input, seed=None):
            return AgentResult(output="cut off...", tokens_in=50, tokens_out=500, finish_reason="length")

    plan = ExperimentPlan(
        experiment_id="exp_len",
        mutants=[Mutant(id="M0", operator=Operator.remove, rule_ids=[], prompt_text="- Rule A")],
        scenarios=[Scenario(id="s0", input="Hi")],
        runs=[("M0", "s0", "stub", 0)],
    )
    runner = ExperimentRunner(adapter=TruncatingStub(), cache=RunCache(str(tmp_path / "fr_len.db")))
    runs = await runner.run_experiment(plan)
    assert runs[0].finish_reason == "length"
