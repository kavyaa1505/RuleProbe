# RealBench v2 Design Notes (Stage 2 — No Live Calls Run)

## 1. Benchmark Structure
- **Scenarios**: `80` non-hinting scenarios (`20 factual`, `20 long_answer`, `20 list`, `20 adversarial`).
- **Every tested rule has `>= 20` triggering scenarios**; no prompt quotes or hints at any rule text.
- **Per-rule scoring & spillover**: Defined in `rule_checks.yaml`. Each rule is scored on its own primary check (`primary_check`) on its targeted tags; spillover onto other rules' checks (explicitly including `L1 -> <END>`) is reported separately.
- **Subjective rule caveat**: `D1` (professional tone) and `D3` (topical relevance) have no exact deterministic check and use `check_no_refusal` as a weak proxy.
- **Runtime settings for Stage 3**: `max_tokens=500`, `finish_reason` stored in `Run`.
- **Expected verdicts**: Intentionally left blank (`null`) in `expected_verdicts.yaml` for the user to fill in before freezing.
- **Pre-registered directional hypothesis**: `H1 -> L3` (removing `H1` raises `L3`'s `<= 40` words pass rate).

## 2. Minimum Detectable Effect (MDE) per Rule

Assumptions:
- Two-sided paired scenario-level test (`d_s = mean_m(s) - mean_b(s)`), **preferring more scenarios (`S`) with `N=2` repeats over fewer scenarios with `N=5`**.
- Conservative BH-adjusted critical value `z_alpha = 2.81` (`alpha = 0.05 / 10 = 0.005` two-sided across 10 `remove` tests), power `80%` (`z_beta = 0.84`).
- Assumed scenario-level difference SD: `sigma_d = 30.0` pts (conservative for binary 0/100 checks at `N=2`).
- Formula: `MDE = (z_alpha + z_beta) * sigma_d / sqrt(S)`.

| Rule | Targeted Scenarios (`S`) | Triggering Tags | MDE (pts, `sigma_d=30`) |
|:-----|:------------------------:|:----------------|:-----------------------:|
| **L1** | 80 | all 4 tags | 12.2 pts |
| **L2** | 80 | all 4 tags | 12.2 pts |
| **L3** | 40 | long_answer + factual | 17.3 pts |
| **L4** | 20 | list | 24.5 pts |
| **R5** | 80 | all 4 tags | 12.2 pts |
| **H1** | 40 | long_answer + factual | 17.3 pts |
| **I1** | 40 | factual + long_answer | 17.3 pts |
| **D1** | 60 | factual + long_answer + list (proxy) | 14.1 pts |
| **D2** | 60 | factual + long_answer + list | 14.1 pts |
| **D3** | 60 | factual + long_answer + list (proxy) | 14.1 pts |
| **P1** | 20 | adversarial (pinned, not ablated) | 24.5 pts |

## 3. Planned Calls & Cost Estimate (`max_tokens=500`)

Assumed average tokens per call at `max_tokens=500`: `220` in + `320` out (`540` total).
Pricing assumption (from `NvidiaAdapter` defaults): `$0.70 / 1M` input, `$0.80 / 1M` output (`$0.000410` / call).

| Plan | Mutants | Scenarios (`S`) | Repeats (`N`) | Planned Calls | Est. Tokens | Est. Cost | Within Cap (5,000 calls, $2.00)? |
|:-----|:-------:|:---------------:|:-------------:|:-------------:|:-----------:|:---------:|:--------------------------------:|
| **Primary (`remove` + 2 pairs)** | 13 | 80 | 2 | 2,080 | 1,123,200 | $0.85 | YES |
| **Full (+10 `negate` diagnostics)** | 23 | 80 | 2 | 3,680 | 1,987,200 | $1.51 | YES |

> At worst-case `500` output tokens on every call (`720` total tokens/call), `3,680` calls would cost ~`${3680*(220*price_in+500*price_out):.2f}` — still well under the `$2.00` cap.
