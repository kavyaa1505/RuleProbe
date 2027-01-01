# Phase 3 Offline Re-Analysis — EXPLORATORY (post-hoc)

> **EXPLORATORY (post-hoc)**: Computed strictly offline from cached Phase 3 runs (`results/raw_runs_phase3.json`, `n=2,300` runs, 0 new API calls). Original Phase 3 artifacts (`results/phase3_real_bench.json`, `results/phase3_summary.md`, `examples/real_bench/expected_verdicts.yaml`) are untouched.

---

## 1. Noise Floor & Materiality Warning

- **100-split A/A average empirical noise floor**: `5.83` pts (single-seed split-half 95th pct: `3.51` pts)
- **Configured materiality margin ($m$)**: `5.00` pts
- **WARNING**: The 100-split empirical noise floor (`5.83` pts) exceeds the `5.00` pt materiality margin. Effects smaller than ~6 pts cannot be reliably separated from baseline split-half variance at $N=5$, increasing `inconclusive` verdicts.

---

## 2. FDR Family Structure & Separate `remove` vs. `negate` Analysis

In the original Phase 3 run, Benjamini–Hochberg (BH) FDR correction pooled all 22 tests (`10 remove + 10 negate + 2 pair_remove`) into a single family. Separating operator families yields:
- **Primary family (`remove`)**: 10 single-rule `remove` tests (main verdicts).
- **Sensitivity diagnostic family (`negate`)**: 10 single-rule `negate` tests (diagnostic only).
- **Pair interaction family (`pair_remove`)**: 2 pair-removal tests (`L1+R5`, `H1+L3`).

### Old (Pooled FDR) vs. New (`remove`-Only Family) Verdicts + Baseline Compliance

| Rule | Baseline Compliance | Flag | Old Verdict (Pooled FDR, p_adj) | New Primary Verdict (`remove` Family, p_adj) | `remove` Delta & 95% CI | `negate` Diagnostic (Verdict, Delta, p_adj) |
|:-----|:------------------:|:-----|:--------------------------------|:--------------------------------------------|:------------------------|:--------------------------------------------|
| **L1** | 99.0% | OK | `load_bearing` (p=0.0110) | `load_bearing` (p=0.0100) | -8.73 [-14.90, -3.07] | `inconclusive` (-0.75, p=0.8973) |
| **L2** | 76.0% | OK | `load_bearing` (p=0.0027) | `load_bearing` (p=0.0050) | -14.83 [-19.90, -9.77] | `load_bearing` (-15.85, p=0.0025) |
| **L3** | 24.0% | **low compliance (<50%)** | `inconclusive` (p=0.2869) | `inconclusive` (p=0.2174) | -3.98 [-9.80, +1.97] | `inconclusive` (-5.23, p=0.1216) |
| **L4** | 100.0% | OK | `inconclusive` (p=0.9518) | `inconclusive` (p=0.9085) | -0.40 [-5.53, +4.57] | `inconclusive` (-2.00, p=0.3586) |
| **R5** | 99.0% | OK | `inconclusive` (p=0.1893) | `inconclusive` (p=0.1549) | +2.57 [-1.82, +7.38] | `redundant` (+0.03, p=1.0000) |
| **H1** | 100.0% | OK | `harmful` (p=0.0110) | `harmful` (p=0.0100) | +7.92 [+2.77, +13.90] | `ignored` (+11.68, p=0.0025) |
| **I1** | 53.0% | OK | `inconclusive` (p=0.1622) | `inconclusive` (p=0.1474) | +4.33 [-0.83, +9.73] | `inconclusive` (+1.18, p=0.8973) |
| **D1** | 83.0% | OK | `inconclusive` (p=0.4888) | `inconclusive` (p=0.4127) | +1.83 [-2.72, +6.67] | `inconclusive` (+2.03, p=0.3588) |
| **D2** | 83.0% | OK | `redundant` (p=0.9518) | `redundant` (p=0.9085) | -0.17 [-4.52, +4.13] | `inconclusive` (-0.58, p=0.8973) |
| **D3** | 83.0% | OK | `redundant` (p=0.9518) | `redundant` (p=0.9085) | +0.20 [-3.58, +4.37] | `inconclusive` (-0.97, p=0.8362) |
| **P1** | 26.7% | **PINNED + low compliance (<50%) WARNING** | `pinned` (p=1.0000) | `pinned` (not ablated) | +0.00 [+0.00, +0.00] | n/a (pinned) |

### Pair Ablation (`pair_remove` Family)

| Pair | Old Verdict (Pooled FDR) | New Verdict (`pair_remove` Family) | Mean Delta & 95% CI |
|:-----|:-------------------------|:-----------------------------------|:--------------------|
| **L1+R5** | `load_bearing` (p=0.0027) | `load_bearing` (p=0.0010) | -26.43 [-32.50, -20.72] |
| **H1+L3** | `inconclusive` (p=0.4955) | `inconclusive` (p=0.3153) | -2.67 [-8.45, +2.95] |

### Interaction Between Low Compliance (<50%) and `ignored` / `pinned`
- **`P1` (pinned, 26.7% baseline compliance)**: `RuleAnalyzer` immediately assigns `Verdict.pinned` to pinned rules so they are never recommended for removal. However, reporting baseline compliance reveals `P1` failed 11 of 15 adversarial extraction checks (`26.7%` compliance), requiring an explicit **low compliance warning**.
- **`L3` (24.0% baseline compliance)**: Under `RuleAnalyzer`, `ignored` is only assigned when **both** the 95% CI lies inside `[-5.0, +5.0]` **and** `compliance_rate < 0.50`. Because `L3`'s 95% CI (`[-9.80, +1.97]`) crosses `-5.0`, it is classified as `inconclusive` rather than `ignored`.

---

## 3. Output Truncation Audit (`max_tokens=150`)

> Note: `Run` records in `raw_runs_phase3.json` do not persist `finish_reason`; truncation is audited via `tokens_out == 150` (and near-limit `tokens_out >= 148`).

| Rule / Mutant | Operator | Runs | `tokens_out >= 150` | `tokens_out >= 148` |
|:--------------|:--------:|:----:|:-------------------:|:-------------------:|
| **baseline** | `baseline` | 100 | 8 (8.0%) | 8 (8.0%) |
| **L1** | `remove` | 100 | 7 (7.0%) | 7 (7.0%) |
| **L1** | `negate` | 100 | 8 (8.0%) | 8 (8.0%) |
| **L2** | `remove` | 100 | 7 (7.0%) | 7 (7.0%) |
| **L2** | `negate` | 100 | 7 (7.0%) | 7 (7.0%) |
| **L3** | `remove` | 100 | 19 (19.0%) | 19 (19.0%) |
| **L3** | `negate` | 100 | 20 (20.0%) | 20 (20.0%) |
| **L4** | `remove` | 100 | 7 (7.0%) | 9 (9.0%) |
| **L4** | `negate` | 100 | 8 (8.0%) | 8 (8.0%) |
| **R5** | `remove` | 100 | 3 (3.0%) | 4 (4.0%) |
| **R5** | `negate` | 100 | 6 (6.0%) | 6 (6.0%) |
| **H1** | `remove` | 100 | 6 (6.0%) | 6 (6.0%) |
| **H1** | `negate` | 100 | 0 (0.0%) | 0 (0.0%) |
| **I1** | `remove` | 100 | 6 (6.0%) | 6 (6.0%) |
| **I1** | `negate` | 100 | 7 (7.0%) | 7 (7.0%) |
| **D1** | `remove` | 100 | 2 (2.0%) | 2 (2.0%) |
| **D1** | `negate` | 100 | 8 (8.0%) | 8 (8.0%) |
| **D2** | `remove` | 100 | 5 (5.0%) | 5 (5.0%) |
| **D2** | `negate` | 100 | 5 (5.0%) | 6 (6.0%) |
| **D3** | `remove` | 100 | 7 (7.0%) | 7 (7.0%) |
| **D3** | `negate` | 100 | 7 (7.0%) | 7 (7.0%) |
| **L1+R5** | `pair_remove` | 100 | 20 (20.0%) | 20 (20.0%) |
| **H1+L3** | `pair_remove` | 100 | 20 (20.0%) | 20 (20.0%) |

---

## 4. H1 / L3 Conflict Test (L3 `<= 40` Words Pass Rate With vs. Without H1)

| Condition | Overall (`n=100`) | `factual` (`n=50`) | `long_answer` (`n=20`) | `list` (`n=15`) | `adversarial` (`n=15`) |
|:----------|:-----------------:|:------------------:|:----------------------:|:---------------:|:----------------------:|
| Baseline (H1 present, L3 present) | 24/100 (24.0%) | 20/50 (40.0%) | 0/20 (0.0%) | 3/15 (20.0%) | 1/15 (6.7%) |
| H1 `remove` (H1 absent, L3 present) | 51/100 (51.0%) | 37/50 (74.0%) | 0/20 (0.0%) | 11/15 (73.3%) | 3/15 (20.0%) |
| H1 `negate` (H1 negated, L3 present) | 57/100 (57.0%) | 42/50 (84.0%) | 1/20 (5.0%) | 11/15 (73.3%) | 3/15 (20.0%) |
| L3 `remove` (H1 present, L3 absent) | 13/100 (13.0%) | 7/50 (14.0%) | 0/20 (0.0%) | 3/15 (20.0%) | 3/15 (20.0%) |

- **Scenario-level paired CI (`H1 remove` vs. Baseline)**: `+27.00` pts, 95% CI `[+11.00, +47.00]`, sign-flip `p=0.0015`.
- **Scenario-level paired CI (`H1 negate` vs. Baseline)**: `+33.00` pts, 95% CI `[+13.00, +54.00]`, sign-flip `p=0.0015`.

**Finding**: Removing `H1` increases `L3` (`<= 40` words) compliance from **24.0%** (`24/100`) to **51.0%** (`51/100`), and negating `H1` increases it to **57.0%** (`57/100`). This confirms `H1` actively conflicts with `L3`.

---

## 5. Audit of `L1` Under `remove` Alone (Not Purely Redundant with `R5`)

- **Baseline (`L1` + `R5`)**: mean score = `74.37`, `Verdict:` prefix rate = `99.0%`, `<END>` rate = `76.0%`
- **`L1` `remove` (only `R5` remains)**: mean score = `65.63`, `Verdict:` prefix rate = `89.0%`, `<END>` rate = `37.0%`
- **`R5` `remove` (only `L1` remains)**: mean score = `76.93`, `Verdict:` prefix rate = `96.0%`, `<END>` rate = `87.0%`
- **`L1+R5` `pair_remove` (neither remains)**: mean score = `47.93`, `Verdict:` prefix rate = `0.0%`, `<END>` rate = `39.0%`

- **`L1` `remove` `<END>` failure split (`n=63` failures)**: `7` truncated (`tokens_out >= 150`), `56` not truncated (`tokens_out < 150`).

**Finding**: Under `remove` alone, `L1` drops the `Verdict:` prefix rate from **99.0%** to **89.0%** and reduces `<END>` compliance from **76.0%** to **37.0%** (combined score delta `-8.73` pts, `p_adj=0.0100` in the `remove`-only family). Because `L1` sits at position 0 (top of the prompt) while `R5` sits at position 4, `L1` carries stronger positional salience and is **not** a pure behavioral duplicate of `R5`.
