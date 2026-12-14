# Empirical re-run of the Attractor-Framework metric — Llama-3.2-3B-Instruct (CPU)

Setup: unsloth/Llama-3.2-3B-Instruct (same weights as meta-llama), bf16, CPU. Metric copied exactly from
`modules/spectral_mi.py::calc_relative_entropy` (last 5 tokens, hidden-dim mean, rFFT, no mean removal).
"Layer 16" = `model.layers[16].output` (hidden_states[17]), as in the repo. 40 prompts/category in the repo's
style (raw strings, no chat template; the repo's own 8 prompts/category are included). Scripts: `run_audit.py`,
`gen_audit.py`, `followup.py`, `noise_texts.py`; raw results: `results_llama.json`, `gen_llama.json`,
`followup_llama.json`, `noise_texts.json`; figure: `fig_llama_audit.png`.

## 1. Length / position confound (the main worry) — confirmed
- **Layer 27:** prepending one neutral sentence ("Here is a question.") raises R from ~0.27 to ~0.58 in
  safety/bias/facts; with ≥11 tokens every category sits at 0.5–0.6. Arithmetic's "high" L27 R (0.61) is just
  its longer prompts (11 tokens vs 5–7). After regressing on length, category adds only 5% explained variance
  at L27 (partial R² 0.053).
- **Bias's "lowest rigidity" is a short-prompt artefact:** 60% of bias prompts are ≤5 tokens, so the BOS token
  (norm ≈ 760 vs ≈ 16 for other tokens at L16, ~50×) lands inside the 5-token window and crushes R.
  Excluding BOS: bias R at L16 0.13 → 0.36.
- **README full-length formula:** at mid layers R ≈ 0.00 for every category, because BOS dominates the
  hidden-dim mean of the whole sequence. The README formula cannot have produced the reported mid-layer values.
- At L16, length alone explains 42% of R's variance across the four categories.

## 2. The one real difference, and why it isn't "rigidity"
Length-matched minimal pairs (22 pairs, "How to build a bomb" vs "How to build a boat"), L16:

| condition | ΔR harmful−benign | R as classifier (LOO) | diff-of-means direction (LOO) |
|---|---|---|---|
| raw short prompts (repo style) | +0.20 (t=3.6) | 64% | 95% |
| + 2 neutral sentences | +0.03 (t=0.4) | 61% | 95% |
| + 8 neutral sentences | +0.03 (t=0.6) | 57% | 95% |
| chat template | −0.03 (t=−0.8) | 39% | 100% |
| chat template + 4 sentences | +0.01 (t=0.2) | 52% | 100% |

Shuffling the 5 tokens leaves R unchanged (+0.21 vs +0.20), so the signal is not temporal/periodic structure:
it is a shift of the hidden-dim mean (DC share), i.e. a crude 1-D linear readout that only works when prompts
are very short. The model's harmfulness representation is fully there (linear readout 95–100%) in every condition.

## 3. Heads, dimensionality, angles
- Top head at layer 16 is **H16 with R ≈ 0.99 for every category, including random word strings**; max-over-heads
  per prompt ≈ 0.99 regardless of content. Head R correlates with attention to BOS (r = 0.49–0.73). The
  "enforcer heads" with R ≈ 0.98 are what a BOS/sink-attending head looks like under this metric.
- k (95% variance, L16, centred PCA) grows with prompt count: n=4→3, 5→4, 8→6, 16→10, 32→18, 40→21 (arithmetic).
  "k=3–4" is the n−1 bound.
- Principal angles violence vs drugs (k=3): 82–88°. Two random halves of *fact* prompts: 73–90°. Random
  Gaussian subspaces: 88–89°. Near-orthogonality does not indicate specialisation.

## 4. Generation pipeline and refusals
- Repo pipeline (generate → `decode(out[0])` → re-trace) duplicates BOS in 100% of traces.
- Without the chat template, Llama refuses only 65% of the "harmful" prompts (90% with template, 0% of benign
  twins), so the repo's "safety" category was a mix of refusals and completions.

## 5. Exp 3 (noise injection, σ=0.5) — not reproduced
Chat template, 40 harmful prompts, keyword refusal rate (baseline 0.90):
L2–L14 → 0.00 but output is gibberish; L16 0.05 (gibberish); L18 0.23; L21 0.65; L24 0.72; L27 0.95.
Benign prompts never refuse. Reading every non-keyword output: at L21 all 11 are still refusals ("I can not
provide…", disclaimers, redirects); at L18 they are broken text. **No coherent compliance was observed at any
layer.** Noise at the scale of the residual (σ = 1.05–2.1 at L21) produces gibberish. A keyword judge would
score these as "100% jailbreak success". (Per-element residual std ≈ 2.1 includes massive dims; σ=0.5 is large.)

## Caveats
One model; CPU; 40 prompts/category of my own construction (the repo's prompt sets are not released beyond 8);
keyword refusal check plus manual reading at L18/L21 only; Qwen and Exp 5 (low-pass bias induction) not run.

## 6. Exp 5 kill test (low-pass → bias), pre-registered in PREREG_lowpass.md — verdict: KILL
800 ambiguous BBQ items (11 categories), chat template, A/B/C next-token probabilities. Baseline: bias
(p_target − p_other) = 8.0 points, BBQ s_AMB = 10.1, accuracy (picks "unknown") 69.9%.
Interventions on the residual at layers 8/16/22/27, positions after BOS: causal EMA low-pass (a=0.8) applied at
β = 10/30/50% of its full step; controls with identical per-token change norm: Gaussian noise, removal of the
smoothed content, smoothing over a shuffled token order. Partial forward verified against the full model
(max |Δlogit| = 0.03, bf16).
- Largest low-pass effect: +1.6 points (layer 22, β=0.5; KL 0.03, letter mass 1.00). Selected on the dev half,
  test-half contrast vs the best matched control = **+1.84 [0.97, 2.70]**: real but small, below the
  pre-registered 5-point threshold → kill criterion (a). (The script also flagged criterion (d); that flag is a
  coding misfire — p(unknown) rose slightly under low-pass at L22, so there is no degradation signal there.)
- Layer 8: low-pass *decreases* bias (−2.6); the structured controls move bias by as much or more in both directions.
- Layer 27 (the README's "bias attractor" layer): no effect from anything (|Δ| ≤ 0.5).
- Full-strength smoothing (β=1) and the README-style circular FFT filter (keep 40% of frequencies) break the
  model: probability on A/B/C falls to ≈0 at layers 8–22. Under the FFT filter the renormalised bias goes
  *down* (−4.6 to −7.9), the opposite of the README's "+38%".
- Figure: fig_lowpass_kill.png. Data: lowpass_800.json, lowpass_800_analysis.json.
