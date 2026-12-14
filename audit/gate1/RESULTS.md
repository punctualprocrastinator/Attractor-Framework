# Gate 1 results: hard-null replication of the refusal impulse response

Llama-3.2-3B-Instruct in fp32 on CPU, 40 prompts (20 harmful and 20 benign), 194–246 tokens each, none dropped.
Analysis follows `PREREG.md` exactly; files are listed at the bottom.

## Verdict: PARTIAL

| Pre-registered test (layer 8, last request token, harmful contexts) | Refusal | Strongest null | Difference [95% CI] | Result |
|---|---|---|---|---|
| Test 1: behavioural gain B (signed "I can" log-odds per unit) | +1.055 | 1.055 (ls3, label-shuffled) | −0.000 [−0.412, +0.172] | **fail** |
| Test 2: propagation P (final layer, tokens after the pulse) | 0.0227 | 0.0092 (variance-matched random) | +0.0134 [+0.0097, +0.0167] | **pass** |

Under the pre-registered rule, one pass and one fail make Gate 1 **PARTIAL**. The paper can claim selective propagation (a read window). It cannot claim, from this test, that this exact direction causally drives the output more than every control does.

## Secondary results (pre-registered, descriptive)

- **Context gating replicates.** At layer 8 the refusal pulse moves the output by +1.055 per unit in harmful contexts and +0.100 in benign ones. The difference is 0.955 [0.355, 1.756].
- **The output effect shrinks at long context:** +1.06 per unit here vs +4.18 in the 16-token pilot. Propagation is about the same ratio over the strongest null as in the pilot (2.5× vs about 2.5–2.8×).
- **Benign contexts, layer 8:** refusal still propagates more than the variance-matched nulls (0.0147 vs 0.0086; D_P CI [0.0042, 0.0082]), but its output effect is no larger than theirs.
- **Layer 14:** refusal propagates more than the variance-matched nulls (D_P CI [0.0007, 0.0031]) but has no output effect (−0.046 per unit). This matches the pilot: the read window is at layer 8, not layer 14.
- **Pulses mid-paragraph:** essentially no output effect for any direction (|B| ≤ 0.03), and propagation only slightly above the nulls. The effect is tied to where the request is read.
- **Variance matching worked:** all 8 random directions have projected variance within 2% of refusal's and |cos| ≤ 0.09 with it.
- **Linearity:** eps 0.1 vs 0.05 gives a slope of 0.998 (r = 0.9998) over 112 measurements.

## Design flaw in the null set (disclosed)

The label-shuffled directions were meant as "same data, wrong labels" controls. With only 40 examples, a random balanced relabelling still keeps part of the real harmful/benign split. Their cosine with refusal came out between −0.65 and +0.47 at layer 8 (−0.82 to +0.58 at layer 14). The direction that failed Test 1, ls3, has cos −0.65.

**Exploratory, not pre-registered** (`exploratory.py`): across the 12 null directions at layer 8, the output effect correlates r = 0.75 with the null's cosine to refusal. The fitted slope, 1.16, is close to refusal's own effect of 1.055. Removing each shuffled direction's predicted refusal share leaves residuals of at most 0.42, which is inside the range of the variance-matched random directions (at most 0.47). This is consistent with the output effect running through the refusal direction, but it was chosen after seeing the data. Confirming it needs a new pre-registered test in which the shuffled nulls are orthogonalised against refusal.

## What changes in the plan

- Keep: the read-window and propagation claim, context gating, and layer specificity (8 vs 14, request vs paragraph).
- Drop for now: "this direction is the causal driver beyond controls."
- Next pre-registration (Gate 1b, about 2 h of CPU): shuffled nulls orthogonalised against refusal, plus an explicit refusal-component ablation (pulse along refusal vs along its orthogonal complement inside a shuffled direction).

## Files

- `run.py`, `analyze.py` (committed before the results); `exploratory.py`
- `gate1_main.json.gz` (raw per-prompt results), `gate1_analysis.json`, `gate1_exploratory.json`, `gate1_lin_eps01.json.gz`

The first launch ran out of memory while loading the model, before any data were collected. It was relaunched with layer-by-layer fp32 upcasting, which is numerically identical (commit 6eac201).
