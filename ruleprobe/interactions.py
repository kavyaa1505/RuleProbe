"""Smarter rule & interaction analysis: pair discovery, duplicate/conflict classification,
and per-scenario subgroup attribution.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from .models import Operator, Rule, RuleVerdict, Scenario, Verdict

_STOPWORDS = {
    "a", "an", "the", "and", "or", "in", "on", "at", "to", "for", "of",
    "with", "by", "every", "each", "all", "always", "never", "do", "not",
    "your", "you", "is", "are", "be", "must", "should",
}

_SYNONYMS = {
    "begin": "start",
    "starting": "start",
    "answer": "response",
    "reply": "response",
    "output": "response",
    "brief": "short",
    "concise": "short",
    "bullets": "list",
    "bullet": "list",
    "lists": "list",
    "numbered": "list",
    "prohibit": "forbid",
    "avoid": "forbid",
}


def _normalize_tokens(text: str) -> set[str]:
    cleaned = re.sub(r"^[A-Za-z]\d+:\s*", "", text.strip())
    words = re.findall(r"[a-z0-9_]+|<[a-z0-9_-]+>", cleaned.lower())
    tokens: set[str] = set()
    for w in words:
        if w in _STOPWORDS:
            continue
        tokens.add(_SYNONYMS.get(w, w))
    return tokens


def rule_similarity(r1: Rule, r2: Rule) -> float:
    """Compute normalized lexical + quoted-token similarity in [0.0, 1.0]."""
    t1 = _normalize_tokens(r1.text)
    t2 = _normalize_tokens(r2.text)
    if not t1 or not t2:
        return 0.0
    jaccard = len(t1 & t2) / len(t1 | t2)

    # Bonus if both share an identical quoted/delimited literal token
    q1 = set(re.findall(r'"([^"]+)"|\'([^\']+)\'|`([^`]+)`|(<[A-Za-z0-9_-]+>)', r1.text))
    q2 = set(re.findall(r'"([^"]+)"|\'([^\']+)\'|`([^`]+)`|(<[A-Za-z0-9_-]+>)', r2.text))
    flat1 = {g for tup in q1 for g in tup if g}
    flat2 = {g for tup in q2 for g in tup if g}
    if flat1 and flat2 and (flat1 & flat2):
        jaccard = min(1.0, jaccard + 0.25)

    return round(jaccard, 4)


@dataclass
class CandidatePair:
    rule_a: Rule
    rule_b: Rule
    reason: str
    score: float


def discover_candidate_pairs(
    rules: list[Rule],
    verdicts: list[RuleVerdict] | None = None,
    similarity_threshold: float = 0.40,
    max_pairs: int = 10,
) -> list[CandidatePair]:
    """
    Automatically discover high-value rule pairs for `pair_remove` testing:
    1. Harmful x Load-Bearing or Harmful x Harmful conflict pairs (when verdicts given)
    2. High-similarity duplicate/masking candidates
    3. Same-section fallback pairs when no high-priority pairs exist
    Never proposes pinned rules for removal.
    """
    unpinned = [r for r in rules if not r.pinned]
    if len(unpinned) < 2:
        return []

    verdict_by_rule: dict[str, RuleVerdict] = {}
    if verdicts:
        for v in verdicts:
            if v.rule_id not in verdict_by_rule or v.operator == Operator.remove:
                verdict_by_rule[v.rule_id] = v

    scored_pairs: dict[tuple[str, str], CandidatePair] = {}

    for i, r1 in enumerate(unpinned):
        for r2 in unpinned[i + 1:]:
            key = (r1.id, r2.id)
            sim = rule_similarity(r1, r2)
            v1 = verdict_by_rule.get(r1.id)
            v2 = verdict_by_rule.get(r2.id)

            if v1 and v2:
                # Harmful x Load-Bearing conflict pair
                if (
                    (v1.verdict == Verdict.harmful and v2.verdict == Verdict.load_bearing)
                    or (v2.verdict == Verdict.harmful and v1.verdict == Verdict.load_bearing)
                ):
                    scored_pairs[key] = CandidatePair(
                        r1, r2, "harmful_vs_load_bearing", 1.0 + sim
                    )
                    continue
                if v1.verdict == Verdict.harmful and v2.verdict == Verdict.harmful:
                    scored_pairs[key] = CandidatePair(
                        r1, r2, "harmful_pair", 0.95 + sim
                    )
                    continue

            if sim >= similarity_threshold:
                scored_pairs[key] = CandidatePair(
                    r1, r2, f"lexical_similarity({sim:.2f})", 0.70 + sim
                )
            elif r1.section and r1.section == r2.section:
                scored_pairs[key] = CandidatePair(
                    r1, r2, "same_section", 0.20 + sim
                )

    ranked = sorted(scored_pairs.values(), key=lambda p: p.score, reverse=True)
    return ranked[:max_pairs]


@dataclass
class PairInteraction:
    rule_a_id: str
    rule_b_id: str
    interaction_type: str  # duplicate_masking | conflict | synergistic | independent
    effect_a: float
    effect_b: float
    joint_effect: float
    joint_p_adj: float
    description: str


def analyze_pair_interactions(
    single_verdicts: list[RuleVerdict],
    pair_results: list[tuple[str, str, float, float]],
    materiality_threshold: float = 5.0,
    alpha: float = 0.05,
) -> list[PairInteraction]:
    """
    Classify tested (rule_a, rule_b) pair removals against their single-rule effects.

    pair_results: list of (rule_a_id, rule_b_id, joint_effect, joint_p_adj).
    """
    single_map: dict[str, RuleVerdict] = {}
    for v in single_verdicts:
        if v.rule_id not in single_map or v.operator == Operator.remove:
            single_map[v.rule_id] = v

    interactions: list[PairInteraction] = []
    m = materiality_threshold

    for r1_id, r2_id, joint_eff, joint_p in pair_results:
        v1 = single_map.get(r1_id)
        v2 = single_map.get(r2_id)
        e1 = v1.effect_size if v1 else 0.0
        e2 = v2.effect_size if v2 else 0.0

        joint_sig_drop = (joint_p < alpha and joint_eff < -m)
        single_a_lb = v1 is not None and v1.verdict == Verdict.load_bearing
        single_b_lb = v2 is not None and v2.verdict == Verdict.load_bearing
        either_harmful = (
            (v1 is not None and v1.verdict == Verdict.harmful)
            or (v2 is not None and v2.verdict == Verdict.harmful)
        )

        if joint_sig_drop and not single_a_lb and not single_b_lb:
            itype = "duplicate_masking"
            desc = (
                f"Neither {r1_id} ({e1:+.1f}) nor {r2_id} ({e2:+.1f}) is load-bearing alone, "
                f"but removing both causes {joint_eff:+.1f} drop (p_adj={joint_p:.3f})."
            )
        elif either_harmful:
            itype = "conflict"
            desc = (
                f"Conflict interaction: single effects ({e1:+.1f}, {e2:+.1f}), "
                f"joint removal effect {joint_eff:+.1f}."
            )
        elif joint_eff < (e1 + e2 - m) and joint_p < alpha:
            itype = "synergistic"
            desc = (
                f"Super-additive drop: joint {joint_eff:+.1f} vs sum {e1 + e2:+.1f}."
            )
        else:
            itype = "independent"
            desc = (
                f"Additive/independent: single ({e1:+.1f}, {e2:+.1f}), joint {joint_eff:+.1f}."
            )

        interactions.append(PairInteraction(
            rule_a_id=r1_id,
            rule_b_id=r2_id,
            interaction_type=itype,
            effect_a=round(e1, 2),
            effect_b=round(e2, 2),
            joint_effect=round(joint_eff, 2),
            joint_p_adj=round(joint_p, 4),
            description=desc,
        ))

    return interactions


@dataclass
class SubgroupEffect:
    rule_id: str
    operator: Operator
    tag: str
    mean_delta: float
    baseline_mean: float
    mutant_mean: float
    scenario_count: int


def analyze_subgroup_attribution(
    baseline_scores: dict[str, list[float]],
    mutant_scores: dict[str, dict[str, list[float]]],
    mutant_to_rule: dict[str, tuple[str, Operator]],
    scenarios: Iterable[Scenario],
) -> list[SubgroupEffect]:
    """
    Break down each mutant's effect by scenario tag so users can see
    which scenario categories a rule actually affects.
    """
    scen_tags: dict[str, list[str]] = {}
    for s in scenarios:
        scen_tags[s.id] = list(s.tags) if s.tags else ["untagged"]

    results: list[SubgroupEffect] = []

    for mutant_id, s_map in mutant_scores.items():
        if mutant_id not in mutant_to_rule:
            continue
        rule_id, op = mutant_to_rule[mutant_id]

        by_tag_b: dict[str, list[float]] = defaultdict(list)
        by_tag_m: dict[str, list[float]] = defaultdict(list)
        by_tag_d: dict[str, list[float]] = defaultdict(list)

        for sid, m_runs in s_map.items():
            b_runs = baseline_scores.get(sid)
            if not b_runs or not m_runs:
                continue
            b_mean = float(np.mean(b_runs))
            m_mean = float(np.mean(m_runs))
            diff = m_mean - b_mean
            for tag in scen_tags.get(sid, ["untagged"]):
                by_tag_b[tag].append(b_mean)
                by_tag_m[tag].append(m_mean)
                by_tag_d[tag].append(diff)

        for tag, diffs in sorted(by_tag_d.items()):
            results.append(SubgroupEffect(
                rule_id=rule_id,
                operator=op,
                tag=tag,
                mean_delta=round(float(np.mean(diffs)), 2),
                baseline_mean=round(float(np.mean(by_tag_b[tag])), 2),
                mutant_mean=round(float(np.mean(by_tag_m[tag])), 2),
                scenario_count=len(diffs),
            ))

    return results
