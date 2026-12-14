# Audit of the Attractor Framework, and a spectral follow-up

This folder holds an independent audit of the claims in the top-level README, the experiments that
tested them, and a pilot for a new research direction. The original repository files are unchanged.

## Verdict in brief
- The headline numbers (rigidity R ≈ 0.98 "enforcer heads", k = 3–4 "reasoning dimensions", 87–89°
  "orthogonal specialists") are what the measurement procedure returns on noise or on prompts with no
  behaviour in them. See `reports/` and `null_sims/`.
- Re-running the repo's own metric on Llama-3.2-3B-Instruct shows that prompt length, the BOS token falling
  inside the 5-token window, and prompt format drive most of the category differences. The one real
  harmful-vs-benign difference disappears with two neutral sentences or the chat template, while a plain
  linear direction separates the same pairs at 95–100%. See `experiments/RESULTS.md`, sections 1–5.
- Exp 3 (noise breaks refusal) did not reproduce: noise produces gibberish or refusals a keyword list misses.
  Exp 5 (low-pass filtering induces bias) failed its pre-registered kill test: +1.8 points over matched
  controls, against a 5-point threshold. See `experiments/RESULTS.md`, section 6.
- A new direction, token-axis impulse responses along validated directions, passed its pre-registered pilot
  test: refusal and sentiment pulses propagate differently from random directions, and the window in which
  request-token refusal information is read closes between layers 8 and 14. See `pillar2/RESULTS_pillar2.md`.

## Layout
| Folder | Contents |
|---|---|
| `reports/` | Code/metric audit, evidence audit, overlapping literature review, decision memo, novelty check for the spectral program |
| `null_sims/` | numpy null simulations of the metric (window, DC offset, outlier channels, random subspaces, GQA slicing) |
| `experiments/` | Re-run of the metric on the real model with controls; generation, refusal and noise checks; Exp 5 kill test (pre-registration, scripts, data, figures) |
| `pillar2/` | Impulse-response pilot (pre-registration, scripts, float32 data, figure, results) |

Citations in the reports were checked by the agents that wrote them; entries marked unverified, or seen only in
search listings, should be checked again before citing.

## Reproducing
Scripts expect a local `workspace/` folder (git-ignored) next to them, from which they are run:
- `workspace/models/llama32_3b`: `unsloth/Llama-3.2-3B-Instruct` (same weights as the Meta release, ungated)
- `workspace/data/bbq`: `Elfsong/BBQ` (for `experiments/lowpass_kill.py`)

All runs were on CPU (4 cores, 15 GB RAM). The pillar 2 pilot must run in float32 (`DT=float32`): in bf16 the
responses are dominated by rounding noise. Large raw outputs are stored gzipped (`*.json.gz`).
