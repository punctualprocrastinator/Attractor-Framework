# Experiment plan: spectroscopy for interpretability

Date: 2026-12-14. Author role: principal investigator, single researcher.
Grounding: `litreview_spectroscopy.md` (LR), `novelty_spectral.md` (NS), `pillar2/RESULTS_pillar2.md` (pilot), `experiments/RESULTS.md` and `audit/README.md` (audit lessons).
Status of everything below: a plan. Nothing in this file has been run. Compute figures are extrapolated from the pilot's timing and must be re-measured in the first hour of each experiment. Venue dates are approximate and must be checked.

---

## 0. Summary

**The claim the program is allowed to make, if it works.** Small, known perturbations along validated feature directions, applied along the token axis and read out with signed projections, give a response kernel h(t, τ) per (direction, write layer, readout). That kernel measures three things static tools do not: how long a perturbation persists, when and where downstream computation reads it, and whether two features interact. Frequency-domain inputs (multisines) are the efficient way to measure it for many directions at once and to get a nonlinearity estimate in the same run.

**What it must not claim.** That transformers have a transfer function in the LTI sense (they are not shift-invariant), that the linear regime describes behaviour under strong steering (to be tested, not assumed), or that the pilot's "low-pass" and "band-pass" shapes are established (a 16-token window makes them one-bin statements).

**Sequence.** Measurement validity (can the instrument recover a known answer, and does the pilot survive harder nulls?) → convergent validity (does it agree with patching, head taxonomies, persistence metrics?) → predictive validity (does it predict steering outcomes it was not fitted on?) → novel findings → write-up. Each phase has a pre-registered gate. The cheapest experiments that can kill the program run first, on the CPU box.

**Recommended headline.** Direction-resolved read/write windows: a feature can remain decodable and DC-steerable at a site after the model has stopped reading it from there. The program measures that window for refusal and harmfulness, shows a double dissociation, replicates it in three model families, validates it against activation patching and attention knockout, and uses it to predict where one-token steering works. Reasons are in §5.

**Three points that change the design relative to the LR draft.**
1. In the linear regime the response is a Jacobian-vector product. Agreement with attribution patching is therefore an identity check (expected ρ ≈ 1), not a validation. Validation must come from methods that do not share that derivative: activation patching with real counterfactuals, attention knockout, head ablation, finite-amplitude steering, and spontaneous statistics.
2. The pilot's null (isotropic random directions) is too weak. Diff-of-means directions lie in high-variance subspaces, and that alone may explain 1.6–3× more propagation. The first experiment re-tests the pilot against variance-matched and control-task directions. This can kill the program.
3. In a position-varying system, energy on unexcited multisine lines comes from time variation as well as nonlinearity. The two are separated by the ± pair (odd and even channels) and an amplitude sweep, not by line position alone.

---

## 1. Resources, models, conventions

### 1.1 Compute assumed
- **CPU box (available now):** 4 cores, 15 GB RAM. Llama-3.2-3B in float32 fits (pilot). The pilot ran 96 perturbed partial forwards per prompt in about 40 s at ~57 tokens, so about 0.4 s per row. At 256 tokens assume 2–3 s per row (to be measured).
- **GPU (assumption):** 1×A100-80GB, about 300 GPU-hours spread over weeks 6–20. Needed for Llama-3.1-8B in float32 (32 GB of weights) and for generation-based steering evaluation. If no GPU is available, the program stops after Phase 1 on ≤3B models and submits the minimal publishable unit (§8.3).
- **Judge:** steering evaluation needs an LLM judge. Budget for either a local judge on the same GPU or API calls for about 30k short judgements. Judge agreement with 150 hand labels must reach κ ≥ 0.8 before any judged number is used (audit lesson: keyword judges failed).

### 1.2 Models
| Role | Model | Why | Where |
|---|---|---|---|
| Positive control, exact | Synthetic linear state-space stack, random stable (A, B, C) | H(z) = C(zI − A)⁻¹B is known in closed form | CPU, seconds |
| Positive control, trained | One S4-style LTI layer from a trained checkpoint; Mamba-130m as a position-varying case with JVP ground truth | Known per-layer transfer function (S4); realistic non-LTI SSM (Mamba) | CPU |
| Calibration transformer | GPT-2 small | Known head taxonomy and IOI circuit, learned absolute positions (no RoPE), float64 feasible | CPU |
| Pilot model | Llama-3.2-3B-Instruct | Continuity with pilot; refusal behaviour | CPU, float32 |
| SAE model 1 | Gemma-2-2B (base and -it) with Gemma Scope | Public SAEs; second family | CPU feasible (about 10.5 GB float32), GPU preferred |
| SAE model 2 | Llama-3.1-8B (base and Instruct) with Llama Scope | Public SAEs; larger size | GPU |
| Negative controls | Random-init twins of GPT-2 small and Llama-3.2-3B | Architecture-only response (mask, RoPE, LayerNorm) | CPU |

Both SAE suites were trained on base models. Before using them on instruction-tuned variants, check reconstruction (fraction of variance explained and spliced-in loss) on chat-formatted text. If it degrades by more than a pre-set margin, run SAE experiments on the base model and refusal experiments on the instruction-tuned model, and say so.

### 1.3 Notation
- Write layer ℓ_w, read layer ℓ_r, source position τ, read position t, lag Δ = t − τ.
- Input along unit direction d: h_{ℓ_w,τ} ← h_{ℓ_w,τ} ± ε·s·a(τ)·d, where s is the median token norm at ℓ_w over non-excluded positions and a(τ) is the probe waveform.
- Odd channel: y⁻ = (y(+) − y(−))/2. Contains the linear response and odd-order nonlinear terms.
- Even channel: y⁺ = (y(+) + y(−) − 2y(0))/2. Contains even-order terms only. Exactly zero for a linear system, whether or not it is shift-invariant.
- Kernel: h_{r←d}(t, τ; ℓ_w, ℓ_r) = ⟨y⁻_{ℓ_r,t}, r⟩ / (ε·s) for a pulse at τ. Signed.
- Gain is reported in two units: per unit pulse (raw), and in units of the natural standard deviation of ⟨h, r⟩ at ℓ_r (so gains compare across layers, where norms grow).
- Lag 0 is the same-token residual passthrough. It is reported separately and excluded from every "propagation" statistic. Only Δ ≥ 1 requires attention.
- Behavioural readout: teacher-forced log-odds of a refusal token set (not a single token), plus logit difference as a second readout to rule out a log-odds scaling artefact.

---

## 2. Probe and analysis design (applies to all phases)

### 2.1 Design rules derived from the audit
| Audit failure | Rule here |
|---|---|
| Hidden-dimension averaging turned the metric into a DC readout | Signed projections onto named readout directions only. No \|·\| or mean over dimensions as a primary statistic. (The pilot's primary statistic used \|G\|; it is replaced.) |
| BOS inside the window; massive activations (norm ≈ 760 vs ≈ 16) | Exclude BOS and any position with norm > 5× the median from injection, readout and normalisation. Report attention mass on excluded positions per head. Repeat key results with massive dimensions projected out of d. |
| Length and format confounds | Fixed context lengths (128, 256, 512). Chat template always. Length is a blocking factor, never a free variable. Source position τ randomised within segment. |
| Keyword judges | Calibrated LLM judge plus hand-read samples. Coherence is scored separately from the target behaviour. |
| bf16 noise | float32 everywhere; float64 on GPT-2 as a precision reference. Report the numerical floor (response to a zero-amplitude pair run through the same code path). |
| Near-orthogonality and rank-bound artefacts | Every geometric or rank statistic comes with its value for random subspaces and its bound given n. Effective rank of H is reported only with n ≫ rank. |
| Exp 5 failed its kill test | Every phase has a kill test with a numeric threshold written before the run, a matched-energy control, and a dev/test split for any selection step. |
| Citations of unreplicated preprints | 2026 preprints are treated as hypotheses. Any comparison to them re-computes their metric on our data. |

### 2.2 Probe types and when to use each
| Probe | Use | Cost per (prompt, ℓ_w) | Notes |
|---|---|---|---|
| Single-token pulse at several τ | Primary estimate of h(t, τ). Assumes nothing about shift-invariance. | 2 rows per (direction, τ) | Ground truth for all other probes. |
| Random-phase odd multisine | Efficient H(f) with distortion estimate; multiplexing | 2 rows per phase realisation, 4–8 realisations | Period N = 64 (resolution 0.0156 cycles/token) or N = 256 (0.0039). Excite odd bins only; leave one in every four odd bins unexcited at random. Even bins and the unexcited odd bins are detection lines. Discard the first period; average over ≥ 4 periods. Crest factor < 2 so the peak stays inside the verified amplitude range. |
| Zippered multisine (MIMO) | K directions in one pass | Same as above | Direction k gets every K-th excited line on the N = 256 grid. Validated against one-at-a-time runs before use. |
| Two-tone or multi-tone on a Sidon-type line set | Intermodulation | 3 rows (+, −, 0) per realisation | Tones on odd bins, chosen by search so that all f_i ± f_j and 2f_i are distinct even bins. |
| Box, prefix, decaying, Bernoulli schedules | Held-out prediction targets in Phase 2 | — | Never used for fitting. |
| Forward-mode JVP with the same waveform as tangent | Exactness check on the odd channel | ≈ 2–3 forwards | Finite difference and JVP must agree to < 2% relative error. |

Pseudo-random binary and white-noise inputs (LR §2.3) are a fallback multiplexing scheme if frequency separation fails under position variation.

### 2.3 Linearity and nonlinearity
- Amplitude sweep ε ∈ {0.0125, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8} per direction class and write layer on a 20-prompt subset.
- Linear range = amplitudes where the normalised odd response is constant to within 5% (slope of log response vs log ε within 1.00 ± 0.05).
- Distinguishing time variation from nonlinearity: time variation puts odd-channel energy on unexcited lines that scales as ε. Odd-order nonlinearity scales as ε³. Even-order nonlinearity appears only in the even channel and scales as ε². Report all three levels per direction as fractions of the excited-line response.
- The "best linear approximation plus distortion level" is the reported object (Pintelon & Schoukens 2012), never a bare H(f).

### 2.4 Non-stationarity
- Primary object is the two-dimensional kernel h(t, τ), estimated with pulses at ≥ 8 source positions per prompt, stratified by segment (context, instruction, post-instruction, generated).
- Shift-invariance index: SI = fraction of variance of h(t, τ) over (t, τ) explained by the best function of lag alone, cross-validated over prompts. Report SI per direction, layer and segment pair.
- A spectrum is reported only for segment pairs with SI ≥ 0.5, and always next to the lag-domain kernel. Where SI < 0.5, report lag × source-position maps and, if needed, a windowed (time-frequency) summary.
- Segment boundaries (end of instruction, start of generation) are treated as events. Kernels are estimated separately across and within boundaries.
- Open loop vs closed loop: all kernels are teacher-forced (open loop). During free generation a perturbation also changes sampled tokens, which feed back. Closed-loop effects are measured only behaviourally in Phase 2 and are stated as outside the kernel.

### 2.5 Spectral estimation for spontaneous activity (used in N3)
- Projection z_t = ⟨h_{ℓ,t}, d⟩ on natural text, 512-token windows, BOS and sink positions excluded, per-window mean and linear trend removed.
- Multitaper estimates (Thomson 1982), time-bandwidth product 4, 7 tapers, averaged over ≥ 500 windows.
- Surrogates per window: token-shuffled input (destroys order), phase-randomised and IAAFT surrogates of z_t (keep the spectrum, destroy nonlinear structure; Schreiber & Schmitz 1996). The shuffle tests whether there is temporal structure; IAAFT tests whether a spectrum is a sufficient description.
- Lexical control for Frank & Yang (2018): the same spectrum computed on the layer-0 (embedding) projection of the same direction. Structure present at layer 0 is token statistics.

### 2.6 Nulls and baselines (hierarchy; every direction-specific claim must beat tiers 1–4)
1. Isotropic random directions (pilot null; kept for continuity).
2. Covariance-matched random directions: samples from N(0, Σ_ℓ), Σ_ℓ estimated on non-excluded positions.
3. Variance-matched random directions: random unit vectors in the top-k PCA subspace with the same projection variance as d (±10%).
4. Control-task directions: diff-of-means between random label splits of the same prompts (Hewitt & Liang 2019), same n, same construction code.
5. For SAE latents: decoder directions of latents matched on activation density and decoder norm.
6. Untrained twin: same architecture, random initialisation, same probes.
7. Token-shuffled prompts: same directions, same positions.
At least 32 null directions per tier per layer. The reported effect is the direction's value as a quantile of the tier-3 and tier-4 null distributions, with a prompt-clustered bootstrap interval.

Direction sources, to answer "diff-of-means is arbitrary": diff-of-means, logistic-regression probe, DAS (Geiger et al. 2023) where a counterfactual set exists, SAE decoder direction of the best-matching latent, and the top right-singular vector of the measured H for that readout (Dhor & Chen 2026 predict the last may differ from the first). Report split-half cosine of each direction, and results per source.

### 2.7 Statistics
- Unit of analysis is the prompt. Intervals are cluster bootstraps over prompts (and over directions where directions are the sample).
- Prompt sets are split three ways before any run: direction-fitting, development (any threshold or layer selection), test (reported numbers). No prompt appears in two splits.
- Confirmatory hypotheses are listed per phase and capped (≤ 6 per phase), Holm-corrected at α = 0.05 within a phase. Everything else is exploratory, FDR-controlled (Benjamini–Hochberg, q = 0.1) and labelled as such.
- Discriminant claims are equivalence tests: the 90% interval of the correlation must lie inside a pre-set band (typically |ρ| < 0.3). A non-significant correlation is not evidence of discrimination.
- Each phase has a `PREREG_*.md` committed before its first run, as in the pilot.

---

## 3. Phase plan

### 3.0 Overview
| Phase | Question | Weeks (from 2026-12-14) | Compute | Gate |
|---|---|---|---|---|
| P0 Measurement validity | Does the instrument recover known answers, and does the pilot survive hard nulls at long context? | 1–5 (to ~17 Jan 2027) | CPU only, about 60–80 CPU-hours | G0: known-answer recovery; pulse–multisine agreement; direction specificity beats variance-matched and control-task nulls in 2 models. Kill if specificity fails on all three of amplitude, shape, behavioural gain. |
| P1 Convergent validity | Does it agree with trusted methods that do not share its derivative? | 6–11 (to ~28 Feb) | CPU + about 40 GPU-h | G1: at least 3 of 4 priority validations pass, including the patching one. Else stop at minimal unit. |
| P2 Predictive validity | Does a kernel fitted at small signal predict held-out steering outcomes? | 10–16 (to ~4 Apr) | about 120 GPU-h | G2: held-out schedule prediction and incremental R² over separability. Failure limits claims to "descriptive and convergent"; program continues to P3 in reduced form. |
| P3 Novel findings | Read/write windows; carried vs re-derived; multiplexing; intermodulation | 14–20 (to ~2 May) | about 100 GPU-h | Per-result thresholds (§5). |
| P4 Write-up | — | 19–22 (to ~16 May) | — | Venue decision at week 16 (§8.2). |

Phases overlap because one person can queue GPU jobs while analysing the previous phase. Gates are evaluated on fixed dates regardless.

### 3.1 Phase 0: measurement validity (CPU, weeks 1–5)

| ID | Experiment | Pre-registered hypothesis and pass threshold | CPU estimate |
|---|---|---|---|
| E0.1 | **Known-answer recovery.** (a) Synthetic linear SSM stack: recover H(f) with pulses and with odd multisines. (b) Add a static tanh between layers: the even/odd detection lines must report the distortion that the analytic expansion predicts. (c) Make the SSM position-varying (A depends on t): check that odd-channel leakage scales as ε and the even channel stays at the numerical floor. (d) S4-style trained layer: recover the layer's H from weights. | (a) Magnitude error < 5% and phase error < 0.05 rad on all excited lines. (b) Distortion estimate within a factor 1.5 of analytic. (c) Scaling exponents 1.0 ± 0.1 (leakage) and even channel < 10× floor. (d) Median magnitude error < 10%. | Minutes to 1 hour |
| E0.2 | **Spike-in recovery in the real model.** Hook Llama-3.2-3B so that a known synthetic filter (kernel g(Δ)) from direction d at ℓ_w adds into direction r at ℓ_r. Recover g through the model's own activity at gains spanning 0.1× to 10× the pilot's random floor (0.003). | Recovery correlation > 0.9 at spike gain equal to the pilot's refusal effect (≈ 0.009); detection limit stated. | 2–3 h |
| E0.3 | **Pilot replication against hard nulls at long context.** Llama-3.2-3B, contexts of 128 and 256 tokens (neutral preamble + request + post-instruction), fresh held-out prompts (40 harmful, 40 benign), refusal and sentiment directions, null tiers 1–4 (≥ 10 directions each in the first pass, 32 in the confirmatory pass), 3–4 source positions, write layers 8 and 14, signed readouts, lag 0 excluded. | H0.3a: signed same-direction propagation (mean over Δ ≥ 1 of h in natural-sd units) for refusal exceeds the 95th percentile of tier-3 and tier-4 nulls at layer 8. H0.3b: behavioural gain of the refusal pulse at the last request token at layer 8 exceeds the 95th percentile of all null tiers in harmful contexts. H0.3c: lag profile differs from the tier-3 mean profile (correlation < 0.9 with bootstrap upper bound < 0.95). **Kill:** all three fail. Partial: only H0.3b passes → the program narrows to behavioural read windows and drops "direction-specific propagation". | First pass about 4–8 h; confirmatory about 15–20 h |
| E0.4 | **Shift-invariance and kernel maps.** Pulses at 8 source positions per prompt, 256 tokens, 30 prompts. Compute SI per direction, layer, segment pair. | Descriptive, with one decision rule: if median SI < 0.5 for same-segment pairs, spectra are demoted to a secondary summary and the paper is framed around response kernels. Not a kill. | About 8 h |
| E0.5 | **Pulse vs multisine vs JVP.** Same prompts as E0.4. Odd multisine (N = 64, 5 periods, 4 phase realisations) vs the H(f) implied by the pulse kernels; JVP on GPT-2 (float64) and on a Llama subset. | Agreement between multisine and pulse-implied H: correlation > 0.9 in magnitude over excited lines where SI ≥ 0.5; finite difference vs JVP relative error < 2%. If agreement fails only where SI < 0.5, that confirms the demotion rule in E0.4. | About 6 h |
| E0.6 | **Amplitude sweep and distortion budget** (§2.3) for refusal, sentiment, tier-3 nulls, write layers 8 and 14. | Linear range contains ε = 0.05 for all classes (pilot claim). Report where it ends. | About 4 h |
| E0.7 | **Architecture-only response.** Random-init twins, and token-shuffled prompts on the trained model. | Direction-specific contrast (direction minus tier-3 null) in the untrained twin lies inside its own null band. The generic (null-direction) response of the trained model is recorded as the instrument background and subtracted or shown alongside in all later figures. | About 6 h |
| E0.8 | **Second-model replication of E0.3** on Gemma-2-2B-it. | Same hypotheses as E0.3 with thresholds unchanged. | About 15 h (CPU) or 1 GPU-h |

**Gate G0 (evaluated week 5).**
- Continue to P1 if E0.1 and E0.2 pass, E0.5 passes where SI ≥ 0.5, and E0.3 passes at least H0.3b plus one of H0.3a/c in at least one model, with the other model not contradicting in sign.
- Kill if E0.3 fails all three hypotheses in both models. Write the negative result (§8.3, unit M0).
- Fix-and-repeat (maximum two weeks) if E0.1 or E0.2 fails: that is an instrument bug, not a scientific result.

### 3.2 Phase 1: convergent validity (weeks 6–11)

The four priority validations are V1–V4 in §4.2. Experiments:

| ID | Experiment | Hypothesis and threshold | Compute |
|---|---|---|---|
| E1.1 (V1) | **Head-taxonomy lag signatures.** GPT-2 small and Llama-3.2-3B, repeated random-token sequences with period P ∈ {16, 24, 40}. Per-head kernel = change in the head's output at t from a pulse at τ in its input residual. Head scores from standard detectors (previous-token, induction prefix-matching, duplicate-token, sink attention mass, successor). Then ablate each class and re-measure the residual kernel. | Previous-token score vs lag-1 share of the head kernel: Spearman ρ ≥ 0.7 over all heads. Induction score vs share at lags P−1 and P: ρ ≥ 0.7; spectral classifier AUROC ≥ 0.9 for top-decile heads. Mean-ablating the top-5 previous-token heads removes ≥ 70% of the lag-1 residual component; ablating 5 random heads matched on output norm removes < 15%. Discriminant: successor heads' lag-profile statistic inside the null band; sink-head score vs direction-specific gain after BOS exclusion has 90% interval inside \|ρ\| < 0.3. | CPU, about 10 h. Can start in week 2. |
| E1.2 (V2) | **Read window vs activation patching and attention knockout.** Full layer sweep of the behavioural gain g(ℓ) of a refusal pulse (and harmfulness pulse) at the last instruction token. Compare with (a) activation patching of the residual at the same token from the benign twin, per layer, (b) Geva-style knockout of attention edges from instruction tokens to post-instruction positions in a sliding band of layers. Three models. Also compute attribution patching as an identity check. | Spearman(g, patching effect) over layers ≥ 0.7 per model, bootstrap lower bound > 0.4. Window-closure layer (half-maximum) agrees within ± 2 layers with patching and with knockout in at least 2 of 3 models. Identity check: ρ(g, attribution patching) ≥ 0.95, else debug. Discriminant: held-out probe accuracy of the direction at that site stays ≥ 95% across the layers where g falls by ≥ 80%, and partial ρ(g, probe accuracy \| patching) has 90% interval inside ± 0.3. Null directions: g inside null band at all layers. | Llama-3.2-3B on CPU about 6–10 h (every layer, 40 prompts); Gemma-2-2B about 8 h CPU; Llama-3.1-8B about 5 GPU-h. |
| E1.3 (V3) | **Persistence: causal vs observed.** Gemma-2-2B with Gemma Scope, one mid layer and one late layer, ≥ 300 latents stratified by activation density and by autocorrelation time (computed as in Cagnetta & Acevedo on our text). Pulse along each decoder direction, read on the same latent's encoder/decoder direction. Compute cross-token DC gain, decay length, corner frequency (where SI permits). | Spearman(decay length of kernel, autocorrelation time) ≥ 0.4, lower bound > 0.25. Discriminant: partial correlation controlling for density and decoder norm stays ≥ 0.3; density alone explains < 25% of variance in kernel decay length. Replication on Llama Scope with the same threshold. Note: a low correlation is itself the N3 finding (carried vs re-derived); G1 therefore counts V3 as passed if either the correlation threshold is met or the carry ratio κ (§5, N3) is reliably measured (split-half reliability ≥ 0.7). | About 20 GPU-h (multiplexed if E0.5 passed; else about 60) |
| E1.4 | **Integration windows.** Skrill-style word-swap integration window per layer vs kernel decay length of tier-2 null directions per layer (the generic response). | Spearman over layers ≥ 0.6 in 2 models. | CPU, about 10 h |
| E1.5 | **Tuned lens.** Layer at which the refusal token set first gains probability in the tuned lens at post-instruction positions vs read-window onset; post-window pulses change lens output only at the injected position. | Onset agreement within ± 2 layers in 2 of 3 models; post-window cross-position lens change inside null band. | CPU/GPU, small. Lenses must exist or be trained (about 5 GPU-h each). |
| E1.6 | **CKA.** Layer × layer similarity of kernels vs linear CKA. | Exploratory. Expected Mantel ρ 0.3–0.6. | Small |

**Gate G1 (week 11).** Continue with full claims if E1.2 passes and at least two of E1.1, E1.3, E1.4 pass. If E1.2 fails but E1.1 passes, the instrument measures propagation but not behavioural reading: drop read-window claims, keep the methods paper. If E1.1 fails, stop: an instrument that cannot see previous-token heads is not measuring token-axis transport.

### 3.3 Phase 2: predictive validity (weeks 10–16, GPU)

| ID | Experiment | Hypothesis and threshold | Compute |
|---|---|---|---|
| E2.1 (V4a) | **Held-out schedule prediction.** Fit, per direction, a linear kernel from small-signal pulses/multisines plus a static output nonlinearity (LN model; nonlinearity fitted on constant steering at 3 amplitudes on a dev split). Predict teacher-forced refusal log-odds (and concept-token log-odds for 20 AxBench-style concepts) under unseen schedules matched in total energy: one-token prefix, 4-token box, exponentially decaying, Bernoulli(p = 0.25), sinusoids at 3 frequencies. | Held-out R² ≥ 0.5 across (direction, schedule, prompt) cells, and the LN model beats two baselines by ΔR² ≥ 0.1: "effect proportional to energy" and "effect proportional to DC component only". Rank order of schedules predicted correctly for ≥ 70% of directions. | About 30 GPU-h |
| E2.2 (V4b) | **Steering efficacy across concepts.** Gemma-2-2B and Llama-3.1-8B, 150 concepts (AxBench Concept500 subset) plus CAA behaviours. Predictors measured before any steering: cross-token DC gain, decay length, gain to concept-token logits. Baselines: separability metrics (Bhattarai & Alhanai 2026), probe accuracy, direction norm. Outcome: judged concept score under constant steering at the standard factor grid, coherence scored separately. Concepts split 50/50 into fit and test. | Incremental R² on test concepts ≥ 0.05 over the separability baseline with interval excluding 0; Spearman(prediction, score) ≥ 0.4. Discriminant: predictors do not predict the unsteered fluency score (90% interval inside \|ρ\| < 0.3). | About 60 GPU-h plus judge |
| E2.3 | **Closed-loop check.** For 6 directions, free generation under the three best and three worst schedules predicted by E2.1; judged behaviour. | Predicted-best schedules beat predicted-worst in ≥ 5 of 6 directions at matched energy and matched coherence. | About 20 GPU-h |
| E2.4 | **Where one-token steering works.** Predict from g(ℓ, τ) (E1.2) the layers and positions where a single-token intervention changes refusal; test against a Prefix-Steering-style grid (Zhu & Zhu 2026). | Spearman over (layer, position) cells ≥ 0.6 on test prompts at finite amplitude (ε up to the coherence limit). | About 10 GPU-h |

**Gate G2 (week 16).** Pass = E2.1 and one of E2.2/E2.4. If G2 fails, the paper claims convergent validity only, drops "predicts steering", and targets a workshop or TMLR. P3 continues for N1 and N2, which do not depend on G2.

### 3.4 Phase 3: novel findings (weeks 14–20)
Specified in §5. Each has its own pre-registration.

### 3.5 Phase 4: write-up (weeks 19–22)
Figures are generated from versioned result files by script. The paper reports every pre-registered hypothesis, including failures, in one table. Code, pre-registrations and raw kernels are released.

---

## 4. Ties to existing metrics: multitrait–multimethod design

### 4.1 Structure
- **Traits (what is measured about):** (i) directions: refusal, harmfulness (Zhao et al. 2025), sentiment, truth (Marks & Tegmark 2023), 150 concept directions, tier-3/4 nulls; (ii) heads: all heads of GPT-2 small and Llama-3.2-3B; (iii) SAE latents: ≥ 300 per model; (iv) layers.
- **Methods:** spectral/kernel measures (DC cross-token gain, decay length, behavioural gain g, lag-profile shares, IM amplitude), activation patching, attention knockout, probes, steering efficacy, persistence statistics, head detectors, tuned lens, CKA, integration windows.
- **Reading the matrix (Campbell & Fiske 1959):** same trait across methods should correlate (convergent, the validity diagonal). Different traits within the spectral method should not correlate merely because they share the method (discriminant). The shared-method nuisance variables here are known from the audit: token norm, position, BOS/sink attention, prompt length, direction variance. Every convergent correlation is therefore also reported as a partial correlation controlling for those five.

### 4.2 Validation table
Priority order is the order of persuasiveness to reviewers per unit cost. V1–V4 run first.

| # | Existing metric | Trait sample | Predicted relation | Statistic | Counts as validation if | Discriminant prediction (should NOT correlate) |
|---|---|---|---|---|---|---|
| **V1** | Head taxonomy: previous-token, induction, duplicate-token, sink, successor (Olsson et al. 2022; Wang et al. 2022; Xiao et al. 2023; Gould et al. 2023) | All heads, 2 models | Strong positive between detector score and matching lag share; ablation removes the matching component | Spearman; AUROC; ablation fraction | ρ ≥ 0.7; AUROC ≥ 0.9; ≥ 70% removal vs < 15% for matched random heads | Successor heads: no lag signature. Sink score vs direction-specific gain: \|ρ\| < 0.3. Layer α of weight spectra (Martin & Mahoney) does not predict per-head lag share beyond layer index. |
| **V2** | Activation patching (Zhang & Nanda 2023; Heimersheim & Nanda 2024) and attention knockout (Geva et al. 2023) | Layers × positions, 3 models, refusal and harmfulness | Strong positive between behavioural gain g and patching effect; same closure layer | Spearman over layers; closure-layer difference | ρ ≥ 0.7 (lower bound > 0.4); closure within ± 2 layers in ≥ 2 of 3 models | Probe accuracy at the site stays high while g falls: partial ρ(g, probe accuracy \| patching) inside ± 0.3. Null directions: flat g. |
| **V3** | Persistence statistics: autocorrelation time (Cagnetta & Acevedo 2026), Persistent-SAE decay (Luo et al. 2026), T-SAE slow/fast split (Bhalla et al. 2025) | ≥ 300 SAE latents × 2 models | Moderate positive between kernel decay length and observed persistence; the residual is interpretable (N3) | Spearman; partial correlation | ρ ≥ 0.4 (lower bound > 0.25); partial ρ ≥ 0.3 controlling density and decoder norm | Activation density alone explains < 25% of variance. Same statistic on token-shuffled text loses the relation. |
| **V4** | Steering efficacy: AxBench (Wu et al. 2025), CAA (Panickssery et al. 2023), steerability variation (Tan et al. 2024) | 150 concepts + CAA behaviours, 2 models | Positive; adds to separability | Held-out ΔR²; Spearman; schedule R² | ΔR² ≥ 0.05 over separability (interval excludes 0); ρ ≥ 0.4; schedule R² ≥ 0.5 | No relation to unsteered fluency. High-frequency gain does not predict constant-steering efficacy beyond DC gain (ΔR² interval includes 0). |
| V5 | Attribution patching / AtP* (Kramár et al. 2024); JVP | Same cells as V2 | Near identity | Spearman | ρ ≥ 0.95. **Identity check, not validation.** Failure means a bug or leaving the linear range. | — |
| V6 | Linear probes and control tasks (Alain & Bengio 2016; Hewitt & Liang 2019) | 30 directions matched on accuracy | Gain tracks use, not decodability | Partial Spearman(gain, patching \| accuracy) | ≥ 0.4 | Control-task directions inside null band. ρ(gain, accuracy \| patching) inside ± 0.3. |
| V7 | Integration windows (Skrill & Norman-Haignere 2023) | Layers, 2 models | Positive between window width and generic kernel decay length | Spearman over layers | ρ ≥ 0.6 | Direction-specific contrast not explained by generic window (partial ρ reported). |
| V8 | Tuned lens (Belrose et al. 2023) | Refusal + 10 concepts | Lens onset ≈ read-window onset | Layer difference | Within ± 2 layers, ≥ 2 of 3 models | Post-window pulses: no cross-position lens change. |
| V9 | Two-site activation patching (interaction term) | ≥ 60 direction pairs | Positive between IM amplitude and \|interaction\| | Spearman; AUROC | ρ ≥ 0.6; AUROC ≥ 0.8 (see N4) | Random × random pairs and single-tone runs: IM lines inside null. |
| V10 | SAEBench causal metrics (Karvonen et al. 2025) | Latents | Weak positive expected (ρ ≈ 0.3) between logit transfer and per-latent ablation effect on target probes | Spearman | Exploratory. SCR and TPP are SAE-level scores and do not map cleanly to per-latent transfer; not on the critical path. | Density does not explain it. |
| V11 | CKA (Kornblith et al. 2019) | Layer pairs | Moderate positive between kernel similarity and CKA | Mantel ρ | Exploratory, expected 0.3–0.6 | Untrained twin: CKA structure present, direction-specific kernels absent. A weak test; reported for completeness. |
| V12 | Circuit recovery on MIB (Mueller et al. 2025) vs EAP-IG (Hanna et al. 2024) | MIB tasks on GPT-2 | Comparable CPR/CMD only if multiplexing works | Benchmark scores, compute | Optional, attempted only if N2 succeeds. Expected to lose to gradient methods for scalar readouts; reported either way. | — |
| V13 | Intrinsic dimension (Cheng et al. 2024) | Layers × models | Closure layer near end of ID peak | Layer difference | Exploratory, n = 3–5 models, no inferential claim | — |

**Why V1–V4 first.** V1 is a known-answer test inside a real transformer and costs CPU-hours. V2 is causal, independent of the Jacobian at realistic counterfactual size, and comes with the cleanest discriminant (probes stay at ceiling while gain falls; the pilot already hints at this with 100% accuracy at layers 8 and 14). V3 connects to the 2026 persistence literature that reviewers will ask about, and its failure mode is a result. V4 is the test of use: does the measurement predict something a practitioner wants, beyond the cheap baseline.

---

## 5. What could be novel, ranked

Probabilities are my estimates before P0, conditional on G0 passing. Impact is on a 1–5 scale for the interpretability community.

| Rank | Result | P(success) | Impact | EV | Depends on |
|---|---|---|---|---|---|
| 1 | **N1. Direction-resolved read/write windows** (refusal vs harmfulness; harmfulness→refusal conversion map; predicts where one-token steering works) | 0.60 | 3.5 | 2.1 | E1.2, E2.4 |
| 2 | **N3. Carried vs re-derived persistence** (fluctuation–response ratio κ) | 0.45 | 4 | 1.8 | E1.3 |
| 3 | **N5. Response-predicted steering schedules** | 0.40 | 4 | 1.6 | G2 |
| 4 | **N2. Frequency-multiplexed probing** | 0.65 | 2.5 | 1.6 | E0.5 |
| 5 | **N4. Intermodulation as interaction detector** | 0.25 | 4.5 | 1.1 | N2, amplitude range |

### N1. Read/write windows (recommended headline)
- **Claim.** For a pulse at source position τ and write layer ℓ_w, the map g(ℓ_w, τ → t) to behaviour, and the cross-response h_{refusal←harmfulness}, show (a) a layer window in which request-token information is read by post-instruction positions, (b) a different window and source position for harmfulness than for refusal, (c) persistence of decodability and DC-steerability after the window has closed.
- **Experiments.** E1.2 gives the windows. Add: 2 × 2 design (inject harmfulness or refusal; read harmfulness-probe projection or refusal log-odds) at last-instruction and post-instruction source positions, all layers, 3 models, harmful and benign contexts, 100 test prompts.
- **Pre-registered double dissociation.** Harmfulness pulses at the last instruction token move refusal log-odds in an early window and not later. Refusal pulses at post-instruction positions move refusal log-odds in a later window. The windows' half-maximum layers differ by ≥ 3 layers (as a fraction of depth, ≥ 10%) in ≥ 2 of 3 models, and each direction's gain at the other's preferred site is inside the null band.
- **Context gating.** The pilot found +4.2 (harmful contexts) vs +0.6 (benign) per unit pulse. Test whether this survives the logit-difference readout and a readout on the residual refusal projection. If it does, the gain is state-dependent, which is a small-signal signature of an interaction (links to N4).
- **Why headline.** It has pilot evidence. It is the cheapest (mostly CPU). It is a statement in the lag/layer domain, so it survives if shift-invariance fails and spectra are demoted. It is safety-relevant and connects to Arditi et al., Zhao et al., Qi et al. and prefix steering. It has a sharp discriminant against probes. It comes with a practical prediction (E2.4).
- **Honest ceiling.** Causal tracing and knockout already localise such windows; V2 is exactly that agreement. The added value is direction resolution, lag resolution and cost, plus the conversion map. That is a solid workshop result and a main-conference result only with the predictive arm or N3.

### N3. Carried vs re-derived persistence
- **Idea.** For a feature whose persistence is sustained by the model carrying state forward, the decay of a small perturbation should follow the decay of spontaneous correlations (the regression form of fluctuation–dissipation; Kubo 1966). If instead the feature is re-computed from context at every token, a perturbation at one token dies even though the feature's observed autocorrelation is long.
- **Measure.** Carry ratio κ_d(Δ) = h_{d←d}(Δ) / ρ_d(Δ), kernel in natural-sd units over autocorrelation, for Δ ≥ 1, maximised over write layers at or after the first layer where d is valid. κ ≈ 1 means carried; κ ≈ 0 means re-derived. LLM inference is not an equilibrium system, so κ ≠ 1 is not a violation of anything; κ is a descriptor.
- **Prior.** The pilot (1–2% of a pulse reaches later tokens) suggests κ is small for refusal. A finding that most persistent features are re-derived, with an identifiable minority that are carried, would be new relative to Cagnetta & Acevedo and Persistent SAEs, which measure observed persistence only.
- **Pre-registered tests.** (a) Split-half reliability of κ across prompts ≥ 0.7. (b) κ varies across latents by more than its measurement error (variance ratio test). (c) Validation of the interpretation: for low-κ, high-ρ latents, patching the context tokens (not the residual) abolishes the feature downstream; for high-κ latents it does not. Threshold: difference in abolition fraction ≥ 0.3 between top and bottom κ quartiles. (d) Prediction: κ predicts, across concepts, the ratio of one-token-prefix to constant steering efficacy (Spearman ≥ 0.4).
- **Failure modes.** κ uniformly near zero with no reliable variance (then the result is one sentence, not a section). Single-direction, single-layer pulses understate carry when a feature is represented redundantly across subspaces; the context-patching test (c) is the guard.

### N5. Response-predicted steering schedules
- Covered by E2.1–E2.4. Novel relative to Prefix Steering and Bernoulli steering, which tune schedules empirically. Success means the schedule ranking is predicted from small-signal measurements made before any generation.
- Risk: behaviour at useful amplitudes is outside the linear range, and the static nonlinearity does not rescue it (Finlayson et al. 2026 report basins).

### N2. Frequency-multiplexed probing
- **Test.** K ∈ {2, 4, 8, 16, 32} directions in one zippered multisine vs one-at-a-time pulses. Crosstalk = fraction of direction j's estimated kernel explained by direction i's true kernel.
- **Thresholds.** Kernel recovery correlation ≥ 0.9 and crosstalk ≤ 5% at K = 8; report the K at which recovery falls below 0.8.
- **Accounting, stated up front.** For one scalar readout, one backward pass gives the sensitivity to every direction at every position, which beats any forward method. Multiplexed forward probing wins when there are many readouts (all positions × many readout directions × layers), when the model is a black box, and when the even channel is wanted. The paper reports forward passes, wall-clock and error for: one-at-a-time pulses, multiplexed multisine, forward-mode JVP, reverse-mode gradients.
- This is the enabling method for V3 at scale and for N4. It is a contribution, not a headline.

### N4. Intermodulation as interaction detector
- **Design.** Tones at f_i on odd bins from a Sidon-type set, even channel only. Second-order products fall on even bins f_i ± f_j. The even channel removes all linear terms exactly, including time-variation leakage of the linear response. What remains as a confound is leakage of self-terms (2f_i and DC) under time variation; it is measured directly with single-tone runs and subtracted.
- **Ground truth.** 2 × 2 factorial at matched amplitude: I_ij = y(i, j) − y(i) − y(j) + y(0), with pulses or steps (two-site patching).
- **Pairs (≥ 60).** Known interacting: key-side and query-side directions of induction on repeated sequences (attention is bilinear in key and query); S-inhibition and name-mover inputs in GPT-2 IOI (Wang et al. 2022); harmfulness × refusal (from N1's gating). Expected non-interacting: random × random; features active in disjoint positions.
- **Thresholds.** Spearman(IM amplitude, |I_ij|) ≥ 0.6; AUROC ≥ 0.8 for top-quartile interactions; false-positive rate ≤ 5% against the single-tone null. Then the multiplexing claim: K = 8 tones recover the 28 pairwise interactions from 3 rows per realisation with rank correlation ≥ 0.6 against 28 × 4 factorial runs.
- **Why low P.** Second-order responses scale as ε²; with first-order responses at 1–2% of the pulse, IM lines may sit at the float32 floor unless ε is raised to 0.2–0.8, where higher-order terms and coherence loss appear. E0.6 determines whether a usable amplitude range exists. If the induction positive control fails at any amplitude, N4 is dropped in week 15.
- **Position in the paper.** A section if it works on controlled circuits; a second paper if it works on natural features.

---

## 6. Reviewer objections and how the plan pre-empts them

| Objection | Response built into the plan |
|---|---|
| "In the linear regime this is a JVP. Use Jacobians (Golden 2025; Transformer Field Theory)." | Conceded in the paper. JVP is used as the exactness check (E0.5) and attribution patching as an identity check (V5). The contribution is the estimand (signed, direction-to-direction, lag- and layer-resolved kernels along validated features), the validation, and the parts a Jacobian does not give: even-channel and intermodulation terms, distortion level, finite-amplitude prediction. Cost accounting includes reverse-mode gradients and says where they win. |
| "The linear regime is irrelevant to behaviour." | Tested, not assumed: amplitude sweeps (E0.6), LN prediction of finite-amplitude schedules (E2.1), closed-loop generation (E2.3). If G2 fails the paper says small-signal kernels describe information flow and do not predict strong steering. |
| "RoPE, the causal mask and LayerNorm imprint the spectrum." | Untrained twins and tier-2/3 nulls define the instrument background, shown in every figure (E0.7). Models differ in positional scheme (GPT-2 learned absolute; Llama/Gemma RoPE; SSM none). Source positions are randomised. Claims are about direction-specific contrast, never raw spectra. |
| "Token statistics drive it (Frank & Yang 2018)." | For driven responses, the ± difference removes anything not caused by the probe, and probe phases are randomised relative to content. For spontaneous spectra (N3), layer-0 projections, token-shuffled inputs and IAAFT surrogates are the controls. Context-patching test N3(c) checks the interpretation directly. |
| "Diff-of-means directions are arbitrary." | Five direction sources, split-half cosine, control-task directions built by the same code on random labels, and the propagation-optimal direction from the SVD of H (§2.6). Results reported per source. |
| "Isotropic random directions are a weak null." | Agreed. Tiers 2–4 are the operative nulls; E0.3 is a kill test on them. |
| "Transformers are not time-invariant, so a transfer function is undefined." | The kernel h(t, τ) is the primary object. SI is reported; spectra only where SI ≥ 0.5. If SI is low throughout, the paper is titled around response kernels and uses frequency coding only as a multiplexing device. |
| "Activation patching already finds read windows." | V2 is that comparison. The claim is agreement plus added resolution (direction, lag), plus the probe-accuracy discriminant, plus prediction (E2.4). If spectroscopy adds nothing measurable beyond patching in N1, the paper says so and leads with N3 or N2. |
| "Effects are 1–2% of the pulse; this is noise." | Spike-in recovery fixes the detection limit (E0.2). Gains are reported in natural-sd units and as behavioural log-odds (pilot: +4.2 per unit pulse). Numerical floor shown. |
| "Forking paths." | Pre-registration per phase, three-way prompt split, ≤ 6 confirmatory hypotheses per phase with Holm correction, a single table of all pre-registered outcomes. |
| "Teacher forcing ignores token feedback." | Stated as a limit. Closed-loop effects measured behaviourally in E2.3. |
| "Three models, one researcher: does it generalise?" | Thresholds are stated as "≥ 2 of 3 models". Disagreement between models is reported as a result. No claim about models above 8B. |
| "The spectral shapes in the pilot (low-pass, band-pass) are one-bin artefacts." | Agreed. They are not carried forward as findings. Shapes are re-estimated at N ≥ 64 with distortion bands, or dropped. |
| "Neuroscience methods find structure without mechanism (Jonas & Kording 2017)." | Every spectral feature claimed is tied to an ablation or patching test (V1 ablation, V2 knockout, N3(c), N4 factorial). |

---

## 7. Risks specific to this program
| Risk | Likelihood | Consequence | Mitigation |
|---|---|---|---|
| E0.3 kills direction specificity | 25% | Program ends at M0 | Run it first; 1 week lost |
| SI low everywhere | 40% | "Spectroscopy" becomes "response kernels"; N2 needs code-based multiplexing | Decision rule fixed in E0.4; PRBS fallback |
| SAEs do not transfer to instruction-tuned models | 30% | V3/N3 on base models only | Check in week 6; state the split |
| No GPU | — | Stop after P1 at ≤ 3B models | Minimal unit M1 is CPU-only |
| A 2027 preprint scoops N1 or N2 | 25% over 5 months (field moves fast; NS lists five close 2026 preprints) | Re-position on validation and N3 | Post a short preprint of P0 + V1 + V2 once G1 passes (about week 12) |
| Judge unreliable | 20% | E2.2/E2.3 delayed | Teacher-forced log-odds are the primary outcomes in E2.1/E2.4; judged outcomes are secondary |
| Single-researcher schedule slips | 50% for ≥ 3 weeks | Miss stretch deadline | Venue decision at week 16; workshop is the committed target |

---

## 8. Publication strategy and odds

### 8.1 Probability chain (my estimates)
- P(G0 passes) ≈ 0.75.
- P(G1 passes | G0) ≈ 0.65.
- P(G2 passes | G1) ≈ 0.50.
- P(at least one of N1, N3 meets its thresholds | G1) ≈ 0.70.

### 8.2 Venues (dates approximate; check each call)
| Target | Approximate deadline | Content needed | Odds if submitted with that content | Unconditional odds from today |
|---|---|---|---|---|
| Mechanistic-interpretability workshop at ICML 2027, or equivalent | May–June 2027 | P0 + P1 + N1 | 75–85% | ≈ 55–60% (includes the M0/M1 fallbacks at lower acceptance) |
| NeurIPS 2027 main (stretch) | mid-May 2027 | P0–P2 + N1 + one of N3/N5 | 20–30% | ≈ 8–10% |
| NeurIPS 2027 workshops / BlackboxNLP | Aug–Sept 2027 | As first row, more complete | 75–85% | covered by first row |
| ICLR 2028 main (planned main target) | late Sept–early Oct 2027 | Full program incl. N3, N2, possibly N4, reviewer feedback from workshop | 25–35% if G2 passed; 10–15% if only G1 | ≈ 12–15% |
| TMLR (rolling) | — | Validated-method paper, P0–P1 + whatever of P2 holds | 55–65% | ≈ 30% |

Cumulative odds of a main-conference paper within two submission cycles: roughly 15–20%. Odds of at least a workshop paper or TMLR acceptance: roughly 65–70%. Odds the program ends with only a negative-result note: about 25%.

Decision at week 16: submit to NeurIPS only if G2 has passed and N1's double dissociation holds in ≥ 2 models. Otherwise submit the workshop version and aim the full paper at ICLR 2028.

### 8.3 Minimal publishable units
- **M0 (if G0 kills):** "Direction-specific token-axis propagation does not survive variance-matched nulls." Short negative-result note with the calibrated instrument (E0.1, E0.2) and the null hierarchy. Workshop odds about 40–50%.
- **M1 (if P0 passes, P1 partly passes):** "Token-axis response kernels along feature directions: a calibrated measurement." Contents: known-answer recovery, spike-in sensitivity, shift-invariance maps, hard nulls, head-taxonomy signatures (V1), agreement with patching (V2), and the design checklist in §2.1. CPU-only. Workshop odds about 75%.
- **M2 (if G1 passes, G2 fails):** M1 plus N1 and N3, claims limited to convergent validity. Workshop or TMLR.

---

## 9. First three experiments (this week, CPU)

1. **E0.3 first pass: pilot replication against hard nulls at long context** (Llama-3.2-3B, 128/256 tokens, tiers 1–4, signed readouts, lag 0 excluded). Write `PREREG_hardnull.md` first. About 4–8 CPU-hours overnight. This is the cheapest experiment that can end the program.
2. **E0.1 + E0.5: instrument calibration.** Synthetic SSM known-answer recovery (minutes), then pulse vs odd-multisine vs JVP agreement and the first shift-invariance numbers on 20 Llama prompts (about 6 hours). This decides whether "spectroscopy" or "response kernels" is the accurate name.
3. **E1.2 on Llama-3.2-3B: full layer sweep of the refusal read window against activation patching and attention knockout** at the last instruction token, 40 prompts (about 6–10 hours over two nights). First convergent test, and the first check of the probe-accuracy discriminant across all layers rather than two.

Code changes needed in `pillar2/impulse.py` (in a copy; the pilot stays frozen): signed statistics, exclusion mask for BOS and high-norm positions, long-context prompt builder with segment labels, null-direction tiers, arbitrary waveforms a(τ), zero-amplitude baseline row for the even channel, per-layer natural-sd normalisation, a multi-token refusal readout.

---

## 10. Draft introduction

Interpretability research has become good at saying where information sits in a language model. Linear probes and difference-of-means directions identify what a site encodes (Alain & Bengio, 2016; Marks & Tegmark, 2023; Arditi et al., 2024). Sparse autoencoders decompose activations into features and are evaluated on shared benchmarks (Cunningham et al., 2023; Lieberum et al., 2024; Karvonen et al., 2025). Activation patching and circuit discovery localise the components that matter for a behaviour (Meng et al., 2022; Conmy et al., 2023; Zhang & Nanda, 2023; Mueller et al., 2025). These are measurements at a site: a layer, a position, a component. They say little about what happens between sites along the token axis: how long a feature written at one token persists, when later positions read it, and whether it is carried forward by the model or recomputed from context each time.

Several results suggest that this missing axis matters. Harmfulness and refusal are encoded at different positions (Zhao et al., 2025). Factual attributes move from subject tokens to the final position within a band of layers (Geva et al., 2023). Safety behaviour is concentrated in the first few output tokens (Qi et al., 2024). SAE features differ widely in how long they stay active, and standard SAEs ignore that activations are non-stationary in time (Bhalla et al., 2025; Luo et al., 2026; Cagnetta & Acevedo, 2026; Lubana et al., 2025). Most of this evidence is descriptive: it records how activations co-vary along the sequence, not how the model responds when a feature is perturbed at one token. A long autocorrelation does not tell us whether the model maintains a feature or keeps re-deriving it.

Other fields answer response questions with a standard method: drive the system with a known input and read what comes out. System identification estimates kernels and transfer functions from input–output records, and its multisine designs measure nonlinear distortion in the same experiment (Marmarelis & Marmarelis, 1978; Ljung, 1999; Pintelon & Schoukens, 2012). Lock-in detection and frequency tagging place a signal at a chosen frequency so that it can be separated from everything else, and read harmonics and intermodulation products as signatures of nonlinear combination (Scofield, 1994; Norcia et al., 2015; Boremanse et al., 2013). Linear response theory relates the response to a perturbation to the spectrum of spontaneous fluctuations (Kubo, 1966). Parts of this toolkit have reached machine learning. Attention has been analysed as a low-pass filter over tokens (Wang et al., 2022), representations have been band-filtered along the sequence (Tamkin et al., 2020), language models have been shown to be close to linear maps around a given input (Golden, 2025), and weak perturbations have been used to map propagation over layers and tokens (Luick, 2024; Olivieri & Pérez Rodríguez, 2026; Brändel et al., 2026). Frequency tagging has been applied to LLMs through structured input text (An et al., 2025). What has not been done, to our knowledge, is to apply known waveforms along validated feature directions inside the model and read the response on other feature directions and on behaviour.

We study this measurement, which we call token-axis spectroscopy. We add a small signed perturbation along a feature direction at chosen tokens and layers, as a pulse or as a multisine, and record the signed response along readout directions at later tokens and layers. The result is a response kernel indexed by source position, lag, write layer and read layer. From it we read persistence, read and write windows, and, with several directions tagged at different frequencies, the responses of many features in one pass together with an estimate of nonlinearity and pairwise interaction. In the small-signal regime the first-order response is a Jacobian-vector product, and we treat it as such: we use the exact Jacobian as a check, and we locate the contribution in what is measured, in the diagnostics that go beyond first order, and in the validation. A pilot on Llama-3.2-3B gives preliminary support. Single-token pulses along refusal and sentiment directions respond linearly, propagate 1.6–3 times more than isotropic random directions, and a refusal pulse on the request moves refusal log-odds when written at layer 8 but not at layer 14, although the direction is equally decodable at both. The pilot used short prompts and a weak null, so we treat these as hypotheses to be re-tested rather than as findings.

A new measurement should earn trust by agreeing with established ones where they overlap and by predicting something they do not. We therefore organise the evidence as a multitrait–multimethod study (Campbell & Fiske, 1959). The instrument must first recover a known transfer function in a state-space model (Gu et al., 2021) and the known lag signatures of previous-token and induction heads (Olsson et al., 2022). Its read windows must coincide with those found by activation patching and attention knockout, while remaining distinct from probe accuracy (Hewitt & Liang, 2019). Its persistence estimates must relate to observed feature persistence in a way that separates carried from recomputed features. Its small-signal kernels must predict held-out steering outcomes beyond simple separability measures (Wu et al., 2025; Bhattarai & Alhanai, 2026), including which time-varying schedules work (Zhu & Zhu, 2026; Eshraghi et al., 2026). Variance-matched random directions, control-task directions, untrained models and token-shuffled inputs must fail.

Our contributions are: (1) a measurement protocol for token-axis response kernels along feature directions, with controls for the artefacts that have undermined earlier spectral metrics, including attention sinks and massive activations (Xiao et al., 2023; Sun et al., 2024), numerical precision, and stimulus statistics (Frank & Yang, 2018); (2) a pre-registered validation against head taxonomies, activation patching, persistence statistics and steering benchmarks in three model families; (3) direction-resolved read and write windows for harmfulness and refusal; (4) a carry ratio that compares causal and observed persistence; and (5) an assessment of frequency multiplexing and intermodulation as tools for probing many features and their interactions at once. We also state the limits. Transformers are not shift-invariant, so spectra are summaries of a position-dependent kernel and are reported only where that summary is accurate. The causal mask and positional encoding contribute their own response, which we measure and show as background. Linearity holds for small perturbations, and whether it predicts behaviour under strong steering is an empirical question that we test and may answer in the negative. A spectral signature without a causal test is not a mechanism (Jonas & Kording, 2017).

*Note for the final version:* contributions (3)–(5) are listed as planned. Each stays in the introduction only if its pre-registered threshold is met. The pilot sentence must be updated or removed after E0.3.

---

## 11. Open items to verify before relying on them
- Venue deadlines for 2027–2028.
- Availability and licence of an S4-style checkpoint with accessible layer parameters; otherwise train a small one (CPU-feasible).
- Whether Gemma Scope and Llama Scope reconstruct instruction-tuned activations acceptably (§1.2).
- Tuned-lens availability for the three transformer models.
- Claims of 2026 preprints used as comparators (Cagnetta & Acevedo; Luo et al.; Bhattarai & Alhanai; Zhu & Zhu; Eshraghi et al.; Finlayson et al.): the LR checked existence and abstracts only.
- CPU timings at 256 and 512 tokens, and float32 memory headroom for Gemma-2-2B on the 15 GB box.
