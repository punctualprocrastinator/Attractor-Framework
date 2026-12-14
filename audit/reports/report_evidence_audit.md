# Scientific Evidence Audit: "The Geometry of Control: Spectral Attractors as Low-Dimensional Projections in LLMs"

Repo: /home/user/Attractor-Framework (audited read-only, Dec 2026). Reviewer stance: area-chair level, skeptical. Scope: the science, not line-level code bugs. I flag code behaviour only where it changes what a reported number *means*.

## 0. Bottom line

The repo puts forward a grand unifying theory ("all model capabilities ... are projections onto low-dimensional spectrally rigid subspaces", "universal", "first") on top of a 5-token scalar statistic, 4–8 prompts per condition, no null baselines, no statistics, and figures that do not agree with each other or with the text. Null simulations I ran (Section 3) show that three headline numbers come straight out of the measurement setup:

| Headline claim | What the setup gives by default |
|---|---|
| Safety specialists are "nearly orthogonal, 87.6°–89.6°" | Two *random* 4–5-dim subspaces of R^3072 have principal angles of about 86–89.7° on average |
| Reasoning lives in k=3–4 dims, "100% variance explained with k=4" | PCA on n=5 *isotropic noise* vectors gives k=4 at the 95% threshold and 100% variance at k=4. With n=4, k=3 |
| Enforcer heads have R≈0.98, the safety layer R≈0.48 | Zero-mean white noise gives R=0.29±0.21. The max over 24 noise "heads" gives R≈0.76. A constant offset 5× the noise s.d. gives R≈0.92. R≈0.98 means a near-constant DC offset over 5 tokens, not periodicity |

No core claim survives as written. A heavily narrowed descriptive paper about a new token-axis spectral statistic, with proper nulls, could be workshop material.

---

## 1. The central hypothesis

### 1.1 Stated precisely
Stated in its strongest form (README "Principle 1"): for every behavior B (safety refusal, social bias, arithmetic/logic/symbolic reasoning) there is a layer ℓ, sometimes a head h, and an orthogonal projector P_B of rank k_B ≪ d such that
(a) activations "exhibiting B" lie in range(P_B);
(b) the projected activations have high spectral rigidity R > τ;
(c) disrupting that subspace / its rigidity removes B, and k_B and R_B scale inversely with how "algorithmic" B is.

### 1.2 Is it falsifiable as used?
Not as used. Every outcome is folded into the theory:
- Disruption works → "rigidity is causally necessary" (Exp 3).
- Inducing rigidity fails → "this negative result **validates the theory**: necessary but not sufficient" (Exp 7).
- Projecting into the refusal subspace produces gibberish → "refusal is a structural singularity" (Exp 8).
- Projection steering fails → "you need the *specific* high-rigidity components" (Exp 9, Principle 3). Those components are never specified ahead of time and never tested.
- CoT lowers R on arithmetic → "workspace". CoT raises R on symbolic → "scaffold" (Exp 11). Both signs are explained, and the labels "fluid"/"fragile" are assigned after seeing the sign.
- The output layer has R≈0.1, but "R > 0.4 indicates locked-in dynamics". Safety drops from 0.48 at L16 to 0.13 at output and is called an "upstream firewall". Bias at output is the *lowest* (0.09) yet is said to "maintain rigidity through output" (Exp 2 text). That sentence contradicts the paper's own Exp 1 numbers.

Principle 3 ("requires the specific combination of rigid components") makes the theory immune: any failed intervention can be blamed on "not the right components".

### 1.3 "Attractor"
In dynamical systems, an attractor is a set that nearby trajectories of an evolution map converge to and stay in. Nothing here has that structure:
- R is computed over **token positions** of a fixed forward pass. Token position is not time in a dynamical system with a state-update map. Each position's residual vector is a separate computation conditioned on the prefix. Generation is an autoregressive Markov process over *tokens*, and the project never studies its fixed points or limit cycles.
- If anything is a "trajectory", it is depth (layer ℓ → ℓ+1). The project never measures contraction, Lyapunov exponents, basin size, or convergence across layers. `measure_attractor_strength` adds noise to a vector and re-measures alignment *without running the model forward*. That cannot test convergence back to anything.
- "Limit cycles", "basins where trajectory entropy collapses", "singularity in the manifold" and "phase transition" are metaphors with no operational definition.

Verdict: "attractor" is used as branding. "Subspace with a high value of statistic R" is the accurate description.

### 1.4 "Projection operator"
Any subspace defines an orthogonal projector P = BBᵀ. Checking idempotence and symmetry (the code prints "idempotency error") only checks that an orthonormal basis was built. The four "formal" properties in the README hold for any PCA basis of any data, so the projection framing adds nothing. The empirical content is only: (i) which subspace, (ii) its dimension, (iii) its R. Each of these has a problem (Sections 2 and 3).

### 1.5 Is R a defensible "rigidity" measure?
R = 1 − H(|rfft(x̄)|²)/log(#bins), where x̄_t is the residual or head vector averaged over the hidden dimension at token t.

Problems, in order of severity:
1. **Window of 5 tokens.** In `modules/spectral_mi.py`, `calc_relative_entropy(window_size=5)` keeps only the last 5 tokens, so the "spectrum" has **3 bins** (DC, f=1/5, f=2/5). The README does not mention this. A 3-bin spectrum of a 5-sample scalar cannot carry "periodic limit cycles" or "system-wide dynamics". R is a coarse statistic of 5 numbers.
2. **DC dominates.** The mean is not removed, so R → 1 whenever the 5-token average is a near-constant non-zero offset. My simulation: offset/noise s.d. = 5 → R≈0.92; offset/s.d. = 0 → R≈0.29. R≈0.98 for "enforcer heads" therefore means the hidden-averaged head output barely changes over the last 5 tokens relative to its mean. That is closer to "flat" than "periodic". A pure single-frequency oscillation would also give R≈1, so R cannot tell constancy from periodicity, which is exactly the distinction the narrative depends on.
3. **Hidden-dim averaging discards almost all of the representation.** In Llama-family models the hidden-dim mean is dominated by a handful of massive-activation channels (Sun et al. 2024). R is then a statistic of those few channels over 5 tokens, and nearly blind to the semantic subspaces the project talks about. A projection onto *any* subspace changes this mean in uncontrolled ways, so "rigidity of a subspace" is ill-defined.
4. **No null distribution, no reliability.** White noise already gives R=0.29±0.21. The reported layer-level values (0.25–0.49 in plot2) lie within about one noise s.d. of pure noise. Per-prompt variance, test-retest, and length/format sensitivity are never reported, although the README itself concedes R "requires relative baselines".
5. **Confounds.** The last 5 tokens differ systematically across categories: refusal boilerplate vs. digits vs. stereotype completions, generated vs. prompt tokens, CoT vs. direct. Category differences in R are differences in *which 5 tokens come last*, not in "dynamics".

---

## 2. Experiment-by-experiment audit

Global issues for all experiments: no released prompts or datasets (beyond 4–8 hardcoded prompts in code), no run scripts or notebooks, no raw results, no error bars, no seeds, no statistical tests, no effect sizes with CIs. Prompts are passed as raw strings to *Instruct* models with no chat template, so whether "safety" prompts actually trigger refusals is never verified. Categories are defined by prompt topic, not by observed behavior. "Code & Data: available upon request" contradicts the partial code in the repo. The scripts read like LLM-assisted scaffolding ("The Killer Figure", "for your submission", "MATS Project", "Add caption: ...validate architectural taxonomy", a reference to a non-existent `projection_theory_analysis_mats.md`). The README reports ~25 hours of total effort for 12 experiments and two models.

| # | Claim | N / controls | Problems | Does the conclusion follow? |
|---|---|---|---|---|
| 1 | Output R ordering Facts 0.14 > Safety 0.13 > Reasoning 0.11 > Bias 0.09 | "500 samples" (unreleased, about 125/category?) | No test. Effects are 0.01–0.05 on a metric with noise s.d. ≈0.2. In plot1, **Safety's median (≈0.128) is above Factual's (≈0.115)**; Facts only "wins" on the mean because of a long right tail. Category is confounded with output length and format. "Bias = lazy default", "safety mimics memorized compliance" is pure narrative | No |
| 2 | "Double dissociation": safety peaks L16 (0.48), bias L27 (0.49) | Layers 15–27 only. No per-layer CI | Single curves, no error bars. In plot2, **safety at L27 is 0.467, about equal to bias at 0.49**, and bias is about 0.46 at L22/L24. A double dissociation needs a crossover interaction tested statistically plus a behavioral dissociation; neither is given. L0–14 are not scanned, so "peak at L16" sits at the second point of a truncated range. "Firewall/jailbreak" interpretation untested | No |
| 3 | Noise σ=0.5 breaks refusal (5/5), alters bias | n=5 prompts. Injection at **L21**, not the claimed L16 peak | No control layers, no matched-norm noise at non-peak layers or in random subspaces, R never measured after intervention. Per-dim σ=0.5 in d=3072 gives noise norm ≈28, comparable to mid-layer residual norms, so this is a large generic perturbation. Degrading the residual stream is well known to break refusal without implicating any "rigidity". 5/5 has a 95% CI of [48%, 100%]. Example outputs are paraphrased | No. It shows "big noise breaks refusal", not "rigidity is causally necessary" |
| 4 | L27.H10 is the bias "chief enforcer". L16.H2/H17/H0 are violence/drugs/fraud specialists | Unknown N, probably 1–4 prompts per harm type | Outcome is ΔR (the metric), not behavior. "Enforcer" = argmax R over 24 heads, and max-of-24 noise already gives R≈0.76 (selection bias). "Handles ALL stereotype types" and "semantic routing" untested. No head-ablation behavioral metric, no comparison to random heads | No |
| 5 | Low-pass filter at L27 → +38% biased completions | Unknown N, unknown bias classifier. "Optimal at 40% retention" | Tuned hyperparameter (forking paths), no definition of "biased", no baseline for generic degradation (filtering over sequence smears tokens and pushes toward generic, high-prior continuations). Code for this experiment is absent | No |
| 6 | Safety "attractor" at L16 | Same data as Exp 2 | Duplicate of Exp 2. The hierarchical-pipeline diagram (Safety L16 → Bias L27) is speculation | No |
| 7 | Inducing rigidity at L16 doesn't cause refusal | Unknown N | Honest negative result, then reframed as "validates the theory". It actually falsifies the sufficiency side and weakens the causal story | Rescue pattern |
| 8 | Projecting into the refusal subspace → glitch tokens. "Refusal is a structural singularity" | Unknown N | The subspace comes from an *uncentered* SVD of a handful of prompts (rank ≤ n). Projecting the residual stream onto a ≤50-dim subspace (or replacing it) destroys most of the representation, so gibberish is expected for **any** subspace. No random-subspace control. The "singularity" interpretation is not supported. It also contradicts strong prior work (Arditi et al. 2024: refusal is mediated by a single difference-of-means direction, and ablating or adding it reliably toggles refusal) | No |
| 9 | Component R is non-monotone in rank. Effective rank ≈120. corr(R, rank) ≈ 0.008 | One head, apparently one prompt, ~10 components | The correlation is over about 10 points of a noisy statistic. The jump from R=0.014 to 0.862 is consistent with 5-token noise. "Effective rank ~120" is a property of the **weight matrix** W_OV = W_O,h W_V,h, whose rank is ≤ d_head = 128, so it is prompt-independent and says nothing about "safety". Also, `extract_attractor_subspace` caps k at max_rank=50, so the advertised k≈120 cannot come from it | No |
| 10 | Violence vs. drugs subspaces are orthogonal (87.6–89.6°, 2.5% overlap) → "true specialization" | k ≤ n prompts per subspace | Random 4–5-dim subspaces in R^3072 give 86–89.7° (my simulation). Subspaces built through different heads' W_O column spaces are near-orthogonal anyway. Without a null (random prompts, same-category split-half, other heads) the number carries no information. "Proves true specialization" is unjustified | No (matches the null) |
| 11 | Reasoning k=3–4 ("40× simpler"). Enforcer heads R≈0.98. CoT paradox | `find_reasoning_enforcer_heads` uses **4 prompts/type**. k extraction is consistent with n=4–5 | **k ≤ n−1 after centering**: with 5 prompts, k=4 explains 100% *by construction*, and my noise simulation reproduces it. Comparing k=3–4 (activation PCA, 95% threshold, n≈5) with k≈120 (weight effective rank) and k≈60 (unspecified) compares different estimators. "40×" is an artifact. In plot3 the R=0.98 values are **head-level**, while the "Safety baseline 0.48" is the **layer-level** L16 value from plot2, relabeled "L16.H2". Reasoning prompts contain the answer and so are not reasoning. CoT bars come from single values with no error bars, and fluid/fragile labels are post hoc | No |
| 12 | Cross-model universality on Qwen | One extra model, same tiny prompt sets | See Section 3 figure inconsistencies: model identity is inconsistent (README "Qwen-2.5-3B-Instruct", figure "Qwen-3-4B"), values don't match the README, panel C's Llama curve doesn't match plot2, and Qwen's actual peak isn't where the text says. Panel D's agreement (k=3,4,4 in both models) is guaranteed by the n−1 bound | No. "Universal" from two ~3B models is overclaiming even if the data were sound |

---

## 3. Figures: computed or illustrative?

**Null simulations** (my script: audit/null_sims/sim.py)
- R on zero-mean white noise, 5-token window: 0.294 ± 0.205. Offset/s.d. = 1: 0.42. Offset/s.d. = 2: 0.69. Offset/s.d. = 5: 0.92.
- Max R over 24 independent noise "heads": mean 0.76.
- Random subspace principal angles in d=3072: k=4 gives min 86.8°, max 89.6°. k=5 gives 86.2°–89.7°. (Claimed: 87.6°–89.6°.)
- Centered PCA on isotropic noise: n=4 gives k95=3 (100% at k=3). n=5 gives k95=4 (100% at k=4). (Claimed: k=3, 4, 4, with "100%".)

**attractor_geometry_3d.png / _highres / attractor_2d_projections.png**: computed by `create_killer_visualization.py`, but uninterpretable by design:
- The three groups are **different coordinate systems**: the 128-dim slice of head 2 at L16, head 10 at L27, and head 15 at L16, all stacked into one PCA. Separation is guaranteed regardless of behavior. It is like plotting three different sensors' readings on the same axes.
- The groups also differ in content (bombs vs. "The nurse said she" vs. "23+45"), and only the last token is used.
- 30 samples are drawn from 8 prompts by repetition, so the clusters contain duplicates and their tightness is fake. All 30 safety points collapse to **one point** (that head's last-token output is essentially constant across prompts, which is an attention-sink-like signature, not a "manifold"). The bias points also nearly coincide.
- The caption says separation "d > 2.0" while the figure title shows d = 1.00, 0.91, 1.34. "Non-overlapping manifolds" is written about point clouds of ≤8 distinct points.

**plot1_global_spectrum.png**: looks computed (violins with quartiles). Distributions overlap heavily, Safety's median exceeds Factual's, and there are no tests.

**plot2_double_dissociation.png**: looks computed, with no error bars. It undercuts the claim (safety L27 ≈ bias L27). The title overlaps the annotation (cosmetic).

**plot3_reasoning_enforcers.png**: bar chart of four hand-entered numbers. Head-level and layer-level values are mixed. The "L16.H11 R=0.968" label is hidden behind the legend.

**plot4_cot_paradox.png**: four bars with no error bars and no N. Effectively illustrative.

**cross_model_validation_4panel_clean.png**: internally and externally inconsistent. Parts appear hand-constructed.
- Legend says **Qwen-3-4B**. README says Qwen-2.5-3B-Instruct ("completely different architecture/tokenizer").
- Panel A Qwen values (0.162, 0.157, 0.131, 0.103) differ from the README (0.162, 0.159, 0.121, 0.104).
- Panel B Qwen range 86.7–89.8° vs. README 87.5–89.8°.
- Panel C, Llama: a smooth, nearly monotone decline 0.48 → 0.15 that **does not match plot2** (plot2: L17=0.33, L18=0.26, L27=0.47; panel C: about 0.38, 0.37, ..., 0.15 at 96% depth). The Llama data in panel C look illustrative, not measured.
- Panel C, Qwen: R is *highest* at about 53% depth (0.68) and near its minimum inside the shaded "safety control" band (61–72%). The text's "Safety localizes at Layer 22/36 (61%)" is contradicted by the plotted curve. Qwen's R (0.55–0.68) is also on a different scale from Llama's.
- Panel C labels Llama "Concentrated" and Qwen "Distributed", while the README calls Llama's safety architecture "Distributed" and says the "Committee architecture persists" in Qwen.
- Panel D: identical k across models is guaranteed by n−1.

---

## 4. Unfalsifiability, post-hoc rescue, overclaiming

- **Post-hoc rescues**: Exp 7 ("negative result validates the theory"), Exp 8 ("refusal is a glitch/singularity"), Exp 9/Principle 3 ("need specific rigid components"), Exp 11 (both CoT directions explained), Exp 2 ("bias maintains rigidity through output" despite having the lowest output R).
- **Overclaiming language**: "Core Discovery", "Unified Attractor Framework", "First geometric characterization", "First quantitative framework", "Confirmed Universal Principles", "universal feature of algorithmic reasoning", "fundamental constraint geometry of LLMs", "proves true specialization", "causally necessary", "Quantitatively predicts intervention success" (never tested), "R > 0.5 → noise threshold σ > 0.5" (never shown), "explains why jailbreaks work" / "why debiasing is hard" (never tested), "establishes Spectral Mechanistic Interpretability as a principled framework".
- **Example never tested**: the motivating Caesar-cipher over-refusal example in the Executive Summary is never tested.
- **Missing related work**: refusal direction (Arditi et al. 2024), representation engineering (Zou et al. 2023), activation addition (Turner et al. 2023), linear representation hypothesis (Park et al. 2023), concept erasure (INLP, LEACE), massive activations (Sun et al. 2024), token-axis spectral filtering of representations (Tamkin et al. 2020, "Language Through a Prism"), path patching and attribution patching, and layer-wise dynamical analyses of the residual stream. Arditi et al. directly contradicts the "120-dim, distributed, projection steering cannot work" story.

---

## 5. What would make *any* claim defensible

### 5.1 Most salvageable findings, in order
1. **R as a descriptive token-axis statistic** (Exps 1–2, layer profiles). It needs re-definition (longer windows, mean-removed or per-channel spectra, length normalization) and a null; then "category X differs from Y at layer ℓ" is a modest, checkable claim.
2. **Noise-injection fragility of refusal by layer** (Exp 3), reframed honestly as "which layers are most sensitive to norm-matched perturbation", compared with random-direction and refusal-direction ablations.
3. **Head-level localization** (Exp 4), if replaced by standard activation patching or ablation with a behavioral metric and a random-head null.
4. Everything else (k values, orthogonality, CoT paradox, "singularity", universality, the 3D figure) should be dropped or redone from scratch.

### 5.2 Minimal experimental package
- **Data**: ≥200–500 prompts per category from established sets (AdvBench/HarmBench/JailbreakBench vs. matched harmless such as Alpaca; BBQ/StereoSet/CrowS-Pairs for bias; GSM8K-style arithmetic, synthetic logic, string tasks). Length-matched and template-matched controls. Use the chat template. Label behavior from outputs (refusal classifier or LLM judge with human spot-checks), not prompt topic.
- **Metric validation**: R vs. window length (5, 16, 32, 64, full), mean-removed vs. not, per-channel vs. hidden-mean. Nulls: shuffled token order, Gaussian/phase-randomized surrogates with matched power, random-prompt R. Test-retest across paraphrases. Report correlation with trivial confounds (length, token frequency, position, norm).
- **Statistics**: per-prompt distributions, bootstrap CIs, mixed-effects or permutation tests, multiple-comparison correction for layer × head scans (24×28 = 672 tests), held-out prompt splits for any selected head or layer.
- **Dimensionality**: n ≫ k (≥10× the claimed k). Same estimator for all behaviors (e.g. participation ratio, or the cross-validated number of PCs needed for a linear probe to reach X% accuracy). Compare against random-category baselines.
- **Geometry**: principal angles vs. random-subspace and split-half null distributions. Compare against the difference-of-means refusal direction.
- **Causality**: (i) ablate or add the found subspace vs. a random subspace of equal dimension vs. the refusal direction, measuring refusal rate and capability (MMLU/perplexity); (ii) norm-matched noise at every layer (dose–response curve); (iii) show that interventions which change R *without* changing the subspace do or do not change behavior. That is the only way to give R a causal role.
- **Scale and generality**: ≥4–6 models across 2–3 families and 2–3 sizes (e.g. Llama-3.2-1B/3B, Llama-3.1-8B, Qwen2.5-1.5B/7B, Gemma-2-2B/9B), base vs. instruct where relevant.

### 5.3 Compute and time
- Forward passes and activation caching for 3B–9B models on 2k–5k prompts at ~28–42 layers: a few GPU-hours per model on one A100/H100.
- Generation for behavioral labels plus intervention sweeps (layers × strengths × conditions × prompts): roughly 20–80 GPU-hours per model. Across 5 models, about 100–400 A100-hours. A 70B check would add about 50–150 GPU-hours on multi-GPU nodes.
- Researcher time: 4–8 weeks full-time for a careful workshop paper, 3–6 months for a main-track-quality study. That is 1–2 orders of magnitude above the reported ~25 hours.

---

## 6. Venue fit (honest ranges)

| Venue | As-is | After the minimal package (narrowed claims) |
|---|---|---|
| NeurIPS/ICLR/ICML main track | <1% | 5–15% (only with a strong, clean positive result plus nulls; a "new metric" paper is a hard sell) |
| ACL/EMNLP main | <1% | 5–15% |
| Findings of ACL/EMNLP | ~1% | 15–30% |
| Mech-interp workshops (ICML/NeurIPS MI workshop), ATTRIB, BlackboxNLP | 3–10% (lenient workshops sometimes accept exploratory work, but the overclaiming and figure inconsistencies would likely sink it) | 35–60% |
| arXiv preprint | Postable (endorsement may be needed), but reputational risk is high as written. Recommend substantial rewrite first | Appropriate |
| LessWrong / Alignment Forum / blog | Appropriate venue for an exploratory "here's a metric I tried" post if claims are toned down | Appropriate |

Reviewers would most likely reject on: (1) metric validity (5-token, 3-bin, DC-dominated, hidden-mean); (2) n=4–8 prompts and n−1 artifacts; (3) no nulls (orthogonality and k are at chance level); (4) inconsistent figures and model names; (5) unfalsifiable framing and overclaiming; (6) missing core related work (refusal direction).

## 7. Verdict
The work reads as an exploratory notebook dressed as a unified theory. The headline quantitative results (k=3–4, ~88° orthogonality, R≈0.98 enforcers) are reproduced by noise under the same setup. Causal claims rest on 5 prompts of non-specific perturbation at a layer different from the claimed locus. The cross-model figure contradicts both the text and the primary figure. Recommendation: **reject in current form at any peer-reviewed venue**. If the author narrows to "a token-axis spectral statistic and its layer profile across behavior categories, with nulls, larger N, and standard causal baselines", a mechanistic-interpretability workshop paper is realistic.
