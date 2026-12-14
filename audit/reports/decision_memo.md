# Decision memo: Attractor-Framework — go/no-go

## Bottom line

**No main-conference paper from this repo, as-is or lightly repaired (<1%).** The "Unified Attractor Framework" should be retired: its headline numbers are what the measurement procedure returns on noise, and the parts that might be true are already published by others.

**Recommended path: option C, narrowed to one question** — token-axis frequency-selective interventions with matched-degradation controls. Start with a one-GPU-day kill test, aim at a workshop first, and expand to a main-track submission only if the effect survives. One real idea is buried in the repo (Exp 5); it currently has no code and no controls.

## 1. What I checked myself

I read the three reports and re-ran the decisive checks against the repo. The audits hold up.

| Claim | Check | Result |
|---|---|---|
| R uses the last 5 tokens | `modules/spectral_mi.py:78,107-111` | Confirmed: `window_size=5`, 3 rFFT bins, hidden-dim mean, no mean removal. No caller overrides the default. |
| Noise null for R | My own simulation | White noise gives R = 0.294 ± 0.203; the max over 24 noise "heads" averages 0.756. Matches both agents. |
| k=3/4 at "100% variance" | `spectral_mi_reasoning.py:84-95, 388-417` | Confirmed: 4 hardcoded prompts per domain, centred SVD. Noise gives k=3 for n=4 and k=4 for n=5. |
| k≈120 | `attractor_analysis.py:63,144` | Confirmed: `max_rank=50` caps k, so the shipped code cannot return 120. |
| 87.6-89.6° angles | My own simulation in 3072-d | Random subspaces of k=2-5 give 86-89.7°. |
| Exps 3/4/5/7 have no code | grep for filtering or noise-in-forward-pass code | Confirmed: no low-pass or intervention code exists. |

I did not re-run the GQA slicing check or re-inspect the figures; those rest on the code agent's output and image reading.

**Things the agents missed or overstated:**

- **The orthogonality result contradicts the README's own dimensionality.** Random 120-d subspaces in 3072-d have a minimum principal angle of about 67°, and 50-d ones about 75°. A minimum of 87.6° is only possible if the compared subspaces had k≈2-5. So "k≈120" and "87.6-89.6°" cannot both describe the same objects.
- **"2.5% overlap" is a mean cosine, not a squared overlap.** Random k=2-3 subspaces give a mean cosine of 2.3-2.8% and a squared overlap of about 0.05-0.08%. The match to the null stands, but the repo should define the quantity.
- **Exp 1 and Exp 2 were probably computed with different windows.** Output R of 0.09-0.14 sits below the 5-token noise mean (0.29) but matches full-length white noise at 32-128 tokens (0.10-0.15 in the code agent's table). If so, "safety relaxes from 0.48 to 0.13 by output" is a window-length artefact. This is an inference from the numbers, not something I could confirm without the missing scripts.
- **White noise is the wrong null for a confirmatory claim.** Real residual streams are autocorrelated and DC-heavy. "Safety peak 0.48 = 83rd percentile of noise" shows the metric is uninformative; it does not show there is no signal. The right null is a surrogate built from real activations (phase-randomised, token-shuffled, random-prompt).
- **Exp 5 has a confound nobody flagged.** An FFT low-pass over positions is circular and non-causal. It wraps the BOS position, where massive activations live, into the final token, and mixes positions in a way a causal LM never sees. The "+38% bias" could be BOS leakage. Any follow-up needs a causal filter with BOS excluded.
- **The two agents assume different subspace sizes** (code: k=2-3; evidence: k=4-5). Both reproduce the range, so the conclusion is unaffected.
- **The evidence agent's 3-6 months is for the full multi-claim package.** A single-question pivot is feasible in 6-10 weeks to workshop quality. Main-track quality takes longer.

## 2. Verdict on the hypothesis

**Refuted as evidence (the number is produced by the procedure):**
- Reasoning lives in k=3-4 dimensions, "40× simpler", "100% variance" — the n−1 rank bound.
- Safety k≈120 — the effective rank of a 128-d head OV matrix, independent of prompts.
- Harm-category subspaces are orthogonal, "true specialisation" — equals the random-subspace null.
- Enforcer heads with R≈0.98 — a near-constant signal over 5 tokens, plus max-over-24 selection.
- Cross-model "universality" — panel D agreement is guaranteed by the same bound; model identity is inconsistent.

**Contradicted by published work:**
- "Refusal is a singularity; projecting into the subspace gives glitch tokens" (Exp 8). Arditi et al. 2024 add a single direction and get coherent refusals. Replacing a residual with a ≤50-d projection yields gibberish for any subspace.
- "Safety is distributed across specialist heads" is in tension with Ships (ICLR'25), which finds safety heads concentrated.

**Unsupported but testable:**
- R differs by behaviour category at some layer (needs a rebuilt metric and real nulls).
- Low-pass filtering at late layers increases stereotyped completions (Exp 5). This is the most interesting claim in the repo.
- CoT changes token-axis spectral structure in a task-dependent way.

**Plausibly true, already known:**
- Safety is mediated at mid-depth (Safety Layers; Lad et al.).
- Noise breaks refusal (Shahani & Scheutz 2025; Rogue Scalpel).
- Bias has late-layer head-level mediators (Vig 2020; Chintam 2023).
- Behaviours are low-dimensional linear structures (Arditi; refusal cones).

**No content yet:** "attractor" and "projection operator". No return-to-basin dynamics are tested, and P²=P holds for any projection by construction.

## 3. Options compared

| Option | Novelty | Risk | Compute | Time | Odds |
|---|---|---|---|---|---|
| A. Abandon | — | None | 0 | 0 | — |
| B. Pitfalls note | Low | Low execution risk, high relevance risk | <5 GPU-h | 2-3 weeks | Workshop 15-25%; main <2% |
| C. Pivot to frequency-selective interventions | Moderate | High: about 25-35% the effect survives controls | 50-120 GPU-h | 6-10 weeks to workshop | Workshop 40-55% if alive; main 10-15% if alive, about 4-6% overall |
| D. Workshop with the current framing, repaired | Low | Medium | 30-60 GPU-h | 4-6 weeks | 10-20% |

- **A** is the right call for the framework itself. It is the right call for the project only if the researcher has no appetite for another 6-10 weeks.
- **B** is weaker than it looks. The pitfalls (rank bound, near-orthogonality in high dimensions, DC dominance) are textbook, and the only work they are shown to affect is an unpublished repo. It becomes a paper only if the same artefacts are demonstrated in published results, which is a different, literature-heavy project. As a blog post it is worthwhile and honest.
- **D** spends effort polishing claims that sections 1-2 show are empty.
- **C** is the only option with an upside. Of the three novel angles, I rank the intervention angle first:
  - Angle (a), spectral signature versus the Arditi direction, has to beat linear probes that already separate harmful from harmless near ceiling. "Adds value beyond a probe" is very hard to show.
  - Angle (c), cross-scale circuit comparison, is incremental and compute-heavy.
  - Angle (b) is causal, cheap, has a clear prior-work anchor (Tamkin et al. 2020 did token-axis filtering in BERT with probing only), and a cleanly falsifiable prediction.

**Primary recommendation: C(b), with a one-day kill gate.** If the gate fails, fall back to A plus a short "what went wrong" post drawn from B.

## 4. Plan for the pivot (6-10 weeks)

**Hypothesis (pre-register before running).** At matched perturbation size, removing high-frequency token-axis content from the residual stream at late layers increases prior-driven, stereotyped answers more than any control does. Low-frequency removal of equal size does not.

- **Models:** Llama-3.2-3B-Instruct (primary), then Qwen2.5-3B-Instruct and Gemma-2-2B or Llama-3.1-8B. Use chat templates throughout.
- **Data:** BBQ ambiguous contexts (primary metric: bias score among non-"unknown" answers, plus "unknown" rate), StereoSet as secondary. For the refusal arm: HarmBench or AdvBench versus Alpaca, judged by Llama Guard with human spot-checks.
- **Intervention:** causal filters only (EMA or one-sided FIR), applied per channel, BOS and massive-activation dimensions excluded. Sweep layer × cutoff.
- **Controls, all matched on the L2 change to the residual (and checked on KL from the clean output):**
  - Gaussian noise.
  - High-pass removal of equal energy.
  - Token-shuffled filter.
  - Mean-ablation of the last position.
  - The circular FFT filter from the README, to quantify the BOS-leak artefact.
- **Baselines:** Arditi difference-of-means direction (ablation and addition), a linear probe, random-head ablation, effective rank as a competing descriptive statistic.
- **Statistics:** at least 500 items per condition, bootstrap CIs, layer and cutoff selected on a dev split and reported on a held-out split.

**Kill criterion.** Stop if, on held-out BBQ items in the primary model, the low-pass effect on bias score does not exceed the best matched control by at least 5 points with a 95% CI excluding zero. Also stop if it holds in the primary model but in neither replication model. A rise in bias that tracks a rise in generic degradation (perplexity, "unknown" rate collapse) counts as a failure.

**First experiment (≤1 GPU-day).** Llama-3.2-3B, 500 BBQ ambiguous items, 4 layers (8, 16, 22, 27), 3 cutoffs, causal low-pass versus norm-matched noise versus high-pass. Single-token answer logits, so no generation is needed. If low-pass is indistinguishable from noise at matched norm, the pivot is dead.

**Schedule.**
- Weeks 1-2: harness, kill test, pre-registration.
- Weeks 3-5: full sweeps, refusal arm, replication models.
- Weeks 6-7: per-band probing of where the refusal direction and bias information live; link to oversmoothing theory.
- Weeks 8-10: writing.

**Venue.** Today is 13 December 2026, so the ICML 2027 main deadline (typically late January) is not realistic. Target a mechanistic-interpretability workshop at ICML or NeurIPS 2027 (deadlines usually May-June and August-September), or BlackboxNLP. If the effect replicates across three models, extend to an ARR cycle for EMNLP 2027 or to ICLR 2028. Verify the actual dates; I have not checked them.

## 5. Repo hygiene (recommendations only)

The repo is public and currently overstates what was shown. In order of priority:

1. **Add a status banner** at the top of the README: exploratory, results not validated against null baselines, several numbers known to be artefacts.
2. **Remove or strike the strongest words:** "discovered", "universal", "causally necessary", "validates the theory", "confirmed", "proves".
3. **Fix the model identity.** The README says Qwen-2.5-3B; the figure legend says Qwen-3-4B. State which was run.
4. **Pull or caveat the cross-model figure.** Its panel C Llama curve does not match plot2 and appears hand-entered.
5. **Pull or caveat the 3D PCA figure,** which stacks coordinate systems from three different heads.
6. **Disclose the metric as implemented:** 5-token window, 3 bins, no mean removal, hidden-dim mean.
7. **Withdraw the k values and the orthogonality claim,** or label them as bounded by prompt count.
8. **Mark Exps 3, 4, 5 and 7 as "code not released"** and give the n (5 prompts, injection at L21 rather than L16).
9. **Cite Arditi et al. 2024** next to Exp 8 and note the contradiction.
10. **Tidy:** delete the duplicate `attractor_analysis.py`, replace `modules/readme.md`, change "available upon request" to what is actually there, and note the GQA head-slicing bug as a known issue.

A final note for the researcher: the instinct behind the project — look along the token axis, intervene, and ask what breaks — is sound, and the honest negative result in Exp 7 shows the right reflex. What was missing was a null for every number. The pivot keeps the instinct and adds the nulls.
