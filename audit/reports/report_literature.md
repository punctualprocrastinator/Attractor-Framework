# Prior-Art / Novelty Review: "The Geometry of Control: Spectral Attractors as Low-Dimensional Projections in LLMs"

Reviewed project: `/home/user/Attractor-Framework/README.md` (read-only). Models: Llama-3.2-3B-Instruct (28 layers, d=3072), Qwen-2.5-3B-Instruct (36 layers).
Review date: 2026-12-13. Every paper below was found by web search (arXiv / proceedings / ACL Anthology pages). Verification levels:
- **[V]** title, authors, year, venue/ID confirmed from the arXiv abstract page or the proceedings page.
- **[V-id]** title and arXiv ID confirmed from a search listing; author list or venue **not** checked by me. Check before citing.

---

## 0. The project's claims (as tested here)

| ID | Claim |
|---|---|
| A | Safety refusals, social bias and reasoning are low-dimensional subspaces ("attractors"): safety k~120, bias k~60, reasoning k=3-4 |
| B | "Spectral rigidity" R = 1 - H/H_max, where H is the spectral entropy of the rFFT over token positions of the hidden-dim-averaged residual stream, characterizes these states; R is independent of variance rank |
| C | Safety peaks mid-network (L16/28 ~57% in Llama; L22/36 ~61% in Qwen) and is spread across specialist heads (H2, H17, H0); bias peaks at the last layer (L27) through one dominant head (H10) |
| D1 | Gaussian noise (sigma=0.5) at peak layers breaks refusals (5/5) and loosens stereotypes |
| D2 | Low-pass filtering over tokens at L27 induces stereotypes (+38%); at L16 it does not induce refusals (gibberish at high R) |
| D3 | Projecting activations into the "refusal subspace" gives glitch tokens, not refusals, so refusal is "off-manifold" |
| E | Reasoning subspaces are k=3-4 (98.5-100% of variance); "enforcer heads" with R~0.98 |
| F | CoT lowers rigidity on arithmetic/logic and raises it on symbolic tasks ("CoT paradox") |
| G | Harm-category subspaces (violence vs drugs) are nearly orthogonal (principal angles 87-89 deg, 2.5% overlap), and this replicates on Qwen |
| H | Layer 16 is a shared "control layer"; safety sits at about 60% depth regardless of model |

---

## 1. Refusal / safety directions and subspaces

**Key papers**
- **Arditi et al. 2024, "Refusal in Language Models Is Mediated by a Single Direction"**, NeurIPS 2024, arXiv:2406.11717 [V]. A difference-in-means direction in the residual stream, taken from intermediate layers, mediates refusal in 13 chat models up to 72B. Ablating it removes refusal. **Adding it makes models refuse harmless prompts with coherent text.** Also gives a rank-one weight-edit jailbreak and explains how adversarial suffixes suppress the direction.
- **Wollschläger et al. 2025, "The Geometry of Refusal in LLMs: Concept Cones and Representational Independence"**, ICML 2025 (PMLR 267), arXiv:2502.17420 [V]. Refusal is mediated by multi-dimensional polyhedral cones, and every direction inside the cone mediates refusal. Introduces "representational independence" and shows that **orthogonality does not imply independence under intervention.**
- **Pan et al. 2025, "The Hidden Dimensions of LLM Alignment: A Multi-Dimensional Analysis of Orthogonal Safety Directions"**, ICML 2025 (PMLR 267:47697-47716), arXiv:2502.09674 [V]. The "safety residual space" is multi-dimensional, with one dominant refusal direction plus smaller orthogonal directions for features such as role-play and hypotheticals.
- **Zhao, Huang, Wu, Bau, Shi 2025, "LLMs Encode Harmfulness and Refusal Separately"**, NeurIPS 2025, arXiv:2507.11878 [V]. Harmfulness is encoded at the last instruction token and refusal at post-instruction tokens. **Harmfulness directions differ by risk category, while refusal directions are similar across categories.** Jailbreaks reduce the refusal signal without reversing the internal harmfulness judgment. Proposes the Latent Guard detector.
- **Shah et al. 2025, "The Geometry of Harmfulness in LLMs through Subconcept Probing"**, arXiv:2507.21141 (preprint) [V]. 55 probes for harm subconcepts span a **strikingly low-rank** harmfulness subspace. Steering along its dominant direction nearly eliminates harmfulness.
- **Joad et al. 2026, "There Is More to Refusal in LLMs than a Single Direction"**, EMNLP 2026 (main), arXiv:2602.02132 [V]. Eleven refusal and non-compliance categories give geometrically distinct directions, but steering along any of them produces nearly the same refusal trade-off. A shared core of SAE latents plus style- and domain-specific latents.
- **Alagharu et al. 2026, "From Refusal Tokens to Refusal Control: Discovering and Steering Category-Specific Refusal Directions"**, arXiv:2603.13359 [V]. Category-aligned refusal directions in Llama-3-8B and a low-rank combination of them.
- **"Refusal Register is Causally Steerable: Decomposing the Refusal Direction into Category-Aligned Components in Gemma-2-9B-IT"**, arXiv:2611.20405 [V-id].
- **Li, Yao, Zhang, Li 2024/25, "Safety Layers in Aligned LLMs: The Key to LLM Security"**, ICLR 2025, arXiv:2408.17003 [V]. A small band of contiguous **middle** layers separates harmful from benign queries (Llama-3-8B-Instruct, Llama-2-7b-chat, gemma-2b-it, Phi-3-mini). Freezing these layers during fine-tuning (SPPFT) preserves safety.
- **Zhou et al. 2024, "How Alignment and Jailbreak Work: Explain LLM Safety through Intermediate Hidden States"**, Findings of EMNLP 2024, arXiv:2406.05644 [V]. Ethical concepts are identifiable early. Alignment links them to accept/refuse signals in the **middle layers**, and jailbreaks break that early-to-middle link.
- **Ball, Kreuter, Rimsky 2024, "Understanding Jailbreak Success: A Study of Latent Space Dynamics in LLMs"**, EACL 2026, arXiv:2406.09289 [V]. Successful jailbreaks lower the model's perceived harmfulness, in different ways for different jailbreak classes.
- **Wang et al. 2025, "Refusal Direction is Universal Across Safety-Aligned Languages"**, NeurIPS 2025, arXiv:2505.17306 [V].
- **O'Brien et al. 2024, "Steering Language Model Refusal with Sparse Autoencoders"**, ICML 2025 Actionable Interpretability workshop, arXiv:2411.11296 [V]. SAE-feature steering raises refusals but also over-refusal, and it costs capability.

**Effect on the project's claims**
- **A (safety is low-dimensional): pre-empted.** That refusal and harmfulness live in a 1-D direction, a cone, or a low-rank subspace is well established. The project's k~120 is far larger than the literature's 1-to-few-dimensional mediators, so it needs reconciling: it most likely measures variance of a head's output, not a causal mediator.
- **G (near-orthogonal harm-category subspaces): pre-empted, with a complication.** Zhao et al. 2025, Shah et al. 2025, Joad et al. 2026 and Alagharu et al. 2026 all study category-specific directions. Zhao et al. find **harmfulness** to be category-specific but **refusal** shared, so "orthogonal violence vs drugs" is expected for harm content and is not evidence of separate refusal "specialists". Wollschläger et al. show orthogonality is not causal independence, so angles alone do not establish specialisation. Two further problems: 87-89 deg is also what *random* subspaces in d=3072 give (concentration of measure), so a null distribution is required. And the README's earlier "d > 2.0" separation claim is not a principal-angle test.
- **D3 (projecting into the refusal subspace gives gibberish): contradicted.** Arditi et al. show that adding the refusal direction gives coherent refusals in 13 models. The glitch tokens almost certainly come from the intervention (hard projection that deletes the orthogonal complement, or a wrong scale), not from refusal being a "singularity". See also the off-manifold steering literature in Section 2.
- **C (safety at mid-depth): pre-empted** by Safety Layers (ICLR 2025), Zhou et al. 2024 and Arditi et al. (direction taken from intermediate layers).

---

## 2. Representation engineering, steering, the linear representation hypothesis, off-manifold steering

**Key papers**
- **Zou et al. 2023, "Representation Engineering: A Top-Down Approach to AI Transparency"**, arXiv:2310.01405 [V]. Population-level reading vectors and control for honesty, harmlessness and power-seeking.
- **Park, Choe, Veitch 2024, "The Linear Representation Hypothesis and the Geometry of LLMs"**, ICML 2024 (PMLR 235), arXiv:2311.03658 [V]. Formalises linear representations and introduces a causal inner product.
- **Park, Choe, Jiang, Veitch 2025, "The Geometry of Categorical and Hierarchical Concepts in LLMs"**, ICLR 2025 (oral), arXiv:2406.01506 [V]. Hierarchically related concepts are **orthogonal**, and categorical concepts form simplices and polytopes. This is directly relevant to reading orthogonality between harm categories.
- **Turner et al. 2023/24, "Steering Language Models With Activation Engineering" (ActAdd)**, arXiv:2308.10248 [V].
- **Rimsky (Panickssery) et al. 2024, "Steering Llama 2 via Contrastive Activation Addition"**, ACL 2024 (Outstanding Paper), arXiv:2312.06681 [V].
- **Marks & Tegmark 2024, "The Geometry of Truth"**, COLM 2024, arXiv:2310.06824 [V]. Linear truth directions that emerge in intermediate layers.
- **Tan et al. 2024, "Analysing the Generalisation and Reliability of Steering Vectors"**, NeurIPS 2024, arXiv:2407.12404 [V]. Steerability varies widely across inputs and is largely a property of the dataset.
- **Xu et al. 2026, "Why Steering Works: Toward a Unified View of LM Parameter Dynamics"**, ACL 2026, arXiv:2602.02343 [V]. An "activation manifold" account: **utility collapses when an intervention pushes states off the valid-generation manifold.**
- Further 2026 papers on steering coherence and norms: arXiv:2602.04903 ("Mind the Performance Gap"), 2510.13285 (adaptive strength), 2606.06735 (norm-preserving angular steering), 2605.01167 ("Minimizing Collateral Damage"), 2604.08169 (fluency evaluation gap) [all V-id].

**Effect on the project's claims**
- **A (behaviours as projection operators): pre-empted** in its general form. "Behaviour = low-rank linear subspace, controlled by projection or addition" is the linear representation hypothesis plus RepE/CAA.
- **D3's "off-manifold → coherence collapse": pre-empted** as an explanation (Xu et al. 2026 and the steering-degradation papers). It is also not a finding about refusal.
- **Claim "steering fails because top-k variance components include low-rigidity noise": open but weak.** The standard methods (difference-in-means, CAA) do not use top-k variance PCs, so the comparison is against a straw baseline.

---

## 3. Bias localisation in LMs

**Key papers**
- **Vig et al. 2020, "Investigating Gender Bias in LMs Using Causal Mediation Analysis"**, NeurIPS 2020 [V] (proceedings page). In GPT-2, gender-bias effects are concentrated in a **sparse set of attention heads and neurons**.
- **Chintam et al. 2023, "Identifying and Adapting Transformer-Components Responsible for Gender Bias in an English Language Model"**, BlackboxNLP @ EMNLP 2023, arXiv:2310.12611 [V]. Causal mediation, ACDC and masking agree on a small set of heads in GPT-2 small. Targeted fine-tuning of those heads reduces bias.
- **Cai et al. 2024, "Locating and Mitigating Gender Bias in LLMs"**, arXiv:2403.14409 [V-id] (authors not checked). Causal tracing on LLaMA: mid-upper MLP layers carry gender bias. Mitigated with the LSDM editing method.
- **Liu et al. 2024, "The Devil is in the Neurons: Interpreting and Mitigating Social Biases in PLMs"**, arXiv:2406.10130 [V-id] (ICLR 2024 per the search listing; venue not confirmed by me). IG² bias neurons are **concentrated in the deepest few layers** in RoBERTa.
- **Yu & Ananiadou 2025, "Understanding and Mitigating Gender Bias in LLMs via Interpretable Neuron Editing"**, arXiv:2501.14457 [V].
- **Lin et al. 2026, "Bi-directional Bias Attribution: Debiasing LLMs without Modifying Prompts"**, ICLR 2026, arXiv:2602.04398 [V-id].
- Edge-level demographic-bias circuits in GPT-2/Llama-2 (arXiv:2506.05166) and BiasGym (arXiv:2508.08855) [V-id].

**Effect on the project's claims**
- **C (bias late, through one dominant head): incremental.** That bias is sparse and head-localised (Vig 2020; Chintam 2023) and sits in late layers or neurons (Liu 2024; Cai 2024, mid-upper) is known, mainly for GPT-2/BERT and gender. A clean safety-vs-bias contrast inside one modern instruct model is not well covered, but it needs causal patching, not "ΔR when a head is disrupted".
- **D1/D2 for bias: open but confounded.** Increasing stereotype rates by degrading context (noise or token smoothing) fits "models fall back on priors when context is lost". The control is *any* degradation of equal size (random-direction noise, ablating a random head, high-pass filtering). Without it, "low entropy → bias" is not identified.

---

## 4. Intrinsic dimension of representations

**Key papers**
- **Ansuini, Laio, Macke, Zoccolan 2019, "Intrinsic dimension of data representations in deep neural networks"**, NeurIPS 2019, arXiv:1905.12784 [V]. TwoNN intrinsic dimension (ID) is far below layer width and has a hunchback profile. Linear PCA misjudges it.
- **Valeriani et al. 2023, "The geometry of hidden representations of large transformer models"**, NeurIPS 2023, arXiv:2302.00294 [V]. ID expands, contracts in intermediate layers, then plateaus or forms a second peak.
- **Cheng et al. 2025, "Emergence of a High-Dimensional Abstraction Phase in Language Transformers"**, ICLR 2025, arXiv:2405.15471 [V]. A mid-depth **ID peak** marks the first full linguistic abstraction. The peak is absent in untrained models and reduced on random text.
- **Aghajanyan, Zettlemoyer, Gupta 2021, "Intrinsic Dimensionality Explains the Effectiveness of LM Fine-Tuning"**, ACL 2021, arXiv:2012.13255 [V]. Low intrinsic dimension of tasks in parameter space.
- **Skean et al. 2025, "Layer by Layer: Uncovering Hidden Representations in Language Models"**, ICML 2025 (oral), arXiv:2502.02013 [V]. Intermediate layers give the best features. Autoregressive LMs show a mid-depth "compression valley" in matrix-entropy (prompt entropy) metrics.
- **Roy & Vetterli 2007, "The effective rank: a measure of effective dimensionality"**, EUSIPCO 2007 [V]. Effective rank = exp(Shannon entropy of the normalised singular values).
- **Garrido et al. 2023, "RankMe"**, ICML 2023, arXiv:2210.02885 [V]. An effective-rank criterion for representation quality.

**Effect on the project's claims**
- **A/E (k values): methodologically pre-empted.** There are established estimators (TwoNN, GRIDE, effective rank, participation ratio) and known depth profiles. The project's "k" seems to be a PCA variance cutoff. **"k=4 explains 100% of variance" is what you get when the number of samples is about 5, since rank ≤ n-1.** Unless n ≫ k, E is an artefact. Safety k=120 versus reasoning k=3 is also likely driven by how many prompts and tokens went into each PCA.
- **H (mid-depth special layer): consistent with known depth profiles** (the ID peak and compression valley near mid-depth). It is not new evidence for a "control layer".

---

## 5. Spectral / frequency analyses on the token axis, spectral entropy, rank collapse, massive activations, attention sinks

**Key papers**
- **Tamkin, Jurafsky, Goodman 2020, "Language Through a Prism: A Spectral Approach for Multiscale Language Representations"**, NeurIPS 2020, arXiv:2011.04823 [V]. Applies DCT filters **along the token axis to each neuron's activation** in BERT. Low-pass keeps document/topic information, band- and high-pass keep dialogue-act and POS information. **This is the closest prior art for token-axis spectral analysis and for low-pass filtering of hidden states.**
- **Verma & Pilanci 2024, "Towards Signal Processing in Large Language Models"**, arXiv:2406.10254 [V]. Learned time-frequency decompositions and filters on intermediate activations, used during pre-training.
- **Wang, Zheng, Chen, Wang 2022, "Anti-Oversmoothing in Deep Vision Transformers via the Fourier Domain Analysis"**, ICLR 2022, arXiv:2203.05962 [V]. Self-attention acts as a **low-pass filter over tokens**, and depth pushes features toward the DC component.
- **Dong, Cordonnier, Loukas 2021, "Attention is not all you need: pure attention loses rank doubly exponentially with depth"**, ICML 2021, arXiv:2103.03404 [V]. Rank collapse and token uniformity.
- **Geshkovski, Letrouit, Polyanskiy, Rigollet 2023-25, "A mathematical perspective on Transformers"**, arXiv:2312.10794 [V]. Tokens form metastable clusters that eventually merge, a formal link to oversmoothing.
- **Sun, Chen, Kolter, Liu 2024, "Massive Activations in Large Language Models"**, COLM 2024, arXiv:2402.17762 [V]. A few input-agnostic feature dimensions carry values orders of magnitude larger than the rest, **mostly at the first token and at delimiters**. Zeroing four of them breaks LLaMA2-7B.
- **Xiao et al. 2024, "Efficient Streaming Language Models with Attention Sinks"**, ICLR 2024, arXiv:2309.17453 [V]. Initial tokens absorb most attention.
- **Gu et al. 2025, "When Attention Sink Emerges in Language Models: An Empirical View"**, ICLR 2025 (spotlight), arXiv:2410.10781 [V].
- 2025-26 follow-ups on sinks and residual sinks: arXiv:2502.00919 ("catch, tag, release"), 2601.22966 (unified view of attention and residual sinks), 2605.08504, 2606.20743 [V-id].
- Frequency-domain hallucination detection: arXiv:2509.13154 (FFT over the **layer** axis of hidden states), 2602.18145 (token-axis DFT of **attention weights**, ICML 2026), 2510.19117 (graph signal processing) [V-id].
- **Zhou, Fu, Sharan, Jia 2024, "Pre-trained LLMs Use Fourier Features to Compute Addition"**, NeurIPS 2024, arXiv:2406.03445 [V]. Fourier features in number representations (this is frequency over the value axis, not token position).

**Effect on the project's claims: B is the most exposed claim**
1. **Massive activations dominate a hidden-dim mean.** `x.mean(-1)` projects onto the all-ones vector. In Llama/Qwen a few massive dimensions at the BOS/first token and at delimiters exceed typical values by 10^2-10^4 (Sun et al. 2024). The scalar series is therefore mostly "a spike at position 0 and at punctuation, plus a DC offset", and its spectrum is shaped by where delimiters fall, not by periodic "locked-in" dynamics.
2. **The DC term and sequence length drive R.** Without mean removal (none in the code shown), a large constant offset concentrates power at frequency 0, giving low entropy and high R. H_max = log(N/2+1) depends on length N, and the README admits the metric needs relative baselines. Prompt categories (refusals, stereotypes, math) differ in length and punctuation, so they get different R for trivial reasons. Padding in batched rFFT is a further confound.
3. **This one scalar ignores 3071 of 3072 dimensions.** That conflicts with the claim that a 120-dimensional subspace is characterised by R. Per-PC or per-neuron spectra (as in Tamkin 2020) would be the principled version.
4. **"Rigidity" relates to oversmoothing and rank collapse.** Low-pass behaviour of attention (Wang 2022; Dong 2021; Geshkovski 2023) predicts more smoothing with depth, so a rise in R toward the last layers (bias at L27) may just track depth. The low-pass "induction" experiment (D2) is a manual version of oversmoothing.
5. **Novelty:** spectral entropy (and the related effective rank) are standard. FFT over token positions of hidden states for analysing *behaviour* (safety/bias) seems **little explored**: my searches found Tamkin 2020 (BERT, tasks), Verma & Pilanci 2024 (training) and attention-weight spectra for hallucination (2026). This is the most plausibly novel axis, but only after the confounds above are removed.

---

## 6. Dynamical-systems and attractor framings

**Key papers**
- **Fernando & Guitchounts 2025, "Transformer Dynamics: A neuroscientific approach to interpretability of LLMs"**, arXiv:2502.12131 (CCN 2025 abstract) [V-id for venue]. Treats the residual stream across layers as a dynamical system in Llama-3.1-8B. Finds low-dimensional, **attractor-like dynamics** and unstable periodic orbits in individual units.
- **Sarfati, Liu, Boullé, Earls 2025, "Lines of Thought in Large Language Models"**, ICLR 2025, arXiv:2410.01545 [V]. Layer-wise token trajectories cluster on a low-dimensional manifold and are well described by a stochastic linear-drift model.
- **Wang et al. 2025, "Unveiling Attractor Cycles in LLMs: A Dynamical Systems View of Successive Paraphrasing"**, ACL 2025, arXiv:2502.15208 [V]. Period-2 attractor cycles in repeated paraphrasing.
- **Mahaut & Franzon 2025, "Repetitions are not all alike: distinct mechanisms sustain repetition in LMs"**, arXiv:2504.01100 [V-id].
- **Ramsauer et al. 2021, "Hopfield Networks is All You Need"**, ICLR 2021, arXiv:2008.02217 [V]. Attention as a modern-Hopfield update with an energy function and metastable fixed points, which gives a formal meaning to "attractor".
- Geshkovski et al. (Section 5): metastable token clusters as attractors of the attention flow.
- 2025-26 preprints that use attractor language for hidden-state trajectories: arXiv:2505.20340 ("Latent Trajectory Dynamics in LLMs"), 2604.15400 ("Hallucination as Trajectory Commitment ... Asymmetric Attractor Dynamics"), 2601.05693 (reasoning loops, LoopBench) [V-id].

**Effect on the project's claims**
- The **attractor framing is not new.** More importantly, the project never shows attractor properties: convergence of nearby initial conditions, a basin, or recovery after perturbation. Its "attractor" means a subspace with high R. Calling a subspace with high R an attractor is not justified. Fernando & Guitchounts and Sarfati et al. analyse dynamics along **layers**; the project's FFT runs along **tokens**, which is a different (autoregressive-time) axis. A basin test along that axis would be new, but it is not done.

---

## 7. Noise injection, activation perturbation, safety-head ablation

**Key papers**
- **Shahani & Scheutz 2025, "Noise Injection Systemically Degrades LLM Safety Guardrails"**, arXiv:2505.13500 [V]. Gaussian noise in activations raises harmful-output rates by up to 27% across open models. Noise-robust safety training does not extrapolate to larger noise.
- **Korznikov et al. 2025, "The Rogue Scalpel: Activation Steering Compromises LLM Safety"**, arXiv:2509.22067 [V]. **Random-direction steering** raises harmful compliance from 0% to 1-13%. Benign SAE features do the same. 20 random jailbreak vectors combine into a universal attack.
- **Gu et al. 2025, "Probing the Robustness of LLM Safety to Latent Perturbations"**, arXiv:2506.16078 [V]. Small hidden-state shifts re-trigger harmful behaviour (Activation Steering Attack). LAPT defence.
- arXiv:2610.07125 ("Jailbreaking Open-Weight LLMs via Random Embedding Perturbations") and 2605.10611 ("Re-Triggering Safeguards within LLMs for Jailbreak Detection") [V-id].
- **Qi et al. 2025, "Safety Alignment Should Be Made More Than Just a Few Tokens Deep"**, ICLR 2025 (oral), arXiv:2406.05946 [V]. Shallow alignment concentrated on the first output tokens.
- **Wei et al. 2024, "Assessing the Brittleness of Safety Alignment via Pruning and Low-Rank Modifications"**, ICML 2024, arXiv:2402.05162 [V]. Safety-critical regions make up about 3% of parameters and 2.5% of rank. Removing them breaks safety and keeps utility.
- **Zhou et al. 2025, "On the Role of Attention Heads in LLM Safety"**, ICLR 2025 (oral), arXiv:2410.13708 [V]. Ships and Sahara attribute safety to specific heads. **Ablating very few heads (~0.006% of parameters) sharply raises attack success.** Fine-tunes of the same base model share safety heads.
- **Huang et al. 2025, "Safety Alignment Should Be Made More Than Just A Few Attention Heads"**, arXiv:2508.19697 [V]. RDSHA ablation finds a small set of safety heads. AHD training spreads safety across heads.
- **McGrath et al. 2023, "The Hydra Effect: Emergent Self-repair in LM Computations"**, arXiv:2307.15771 [V]. Ablations are compensated by downstream layers, which matters for any single-head ablation claim.

**Effect on the project's claims**
- **D1 (noise breaks refusals): pre-empted**, by larger and controlled studies (Shahani & Scheutz; Korznikov et al.; Gu et al.). With n=5 prompts, sigma=0.5 not scaled to the residual norm at each layer, and no coherence or harmfulness grading, it adds nothing. It also cannot show that *rigidity* is causal: noise disrupts everything.
- **C (distributed safety specialist heads): partly pre-empted and partly in tension.** Zhou et al. and Huang et al. find safety concentrated in **few** heads that are attack-critical. The project's "distributed, robust to single-head failure" claim needs Ships-style attribution plus ablation ASR to be compared directly. Heads identified by "ΔR when disrupted" are not causal attributions to behaviour.

---

## 8. CoT and internal representation geometry

**Key papers** (mostly 2026 preprints)
- **Masoomi, Bazzaz, Javanmard, Mirrokni 2026, "Geometric Signatures of Reasoning: A Spectral Perspective on Task Hardness"**, arXiv:2607.01571 [V]. Treats CoT hidden-state trajectories as curves. A spectral effective dimension rises with task difficulty (AUROC 0.90-0.96 on MATH500, Qwen2.5). Early kinematic features predict correctness.
- **"The Geometry of Thought: How Scale Restructures Reasoning in LLMs"**, arXiv:2601.13358 [V-id]. ID and PCA dimensions of reasoning trajectories in Llama-3.
- **GeoFaith**, arXiv:2605.26893 [V-id]. TwoNN ID of CoT states; faithful and unfaithful traces are separable.
- **"Chaos in reason"**, arXiv:2607.27805 [V-id]. Correlation dimension of CoT trajectories.
- **"Effective Reasoning Chains Reduce Intrinsic Dimensionality"**, arXiv:2602.09276 [V-id]. Intrinsic dimension in parameter (LoRA) space.

**Effect on the project's claims**
- **F (CoT changes rigidity): incremental at best.** "CoT changes hidden-state geometry or dimension in a task-dependent way" is being actively published, with stronger designs (hundreds of problems, AUROC against outcomes). The "paradox" compares sequences of very different length and composition (CoT vs direct answer) under a length-dependent metric. Matching lengths, or measuring over the answer span only, is required.

---

## 9. Mid-depth "control layers" and relative-depth invariance

**Key papers**
- Safety Layers (Li et al., ICLR 2025), Zhou et al. 2024 (EMNLP Findings) and Arditi et al. 2024: safety and refusal signals in intermediate layers (Section 1).
- **Lad, Lee, Gurnee, Tegmark, "The Remarkable Robustness of LLMs: Stages of Inference?"**, NeurIPS 2025, arXiv:2406.19384 [V]. A four-stage depth hypothesis (detokenisation, feature engineering, prediction ensembling, residual sharpening) tested on families that **include Llama-3.2 and Qwen-2.5**. The middle layers are robust to deletion.
- Skean et al. 2025 (ICML) and Cheng et al. 2025 (ICLR): special status of mid-depth representations (Section 4).
- Marks & Tegmark 2024: linear concept structure emerges mid-depth.
- Steering-layer selection: arXiv:2601.19375 ("Selective Steering"), 2604.03867 ("Where to Steer: Input-Dependent Layer Selection"), 2509.06608 ("Small Vectors, Big Effects") [V-id]. Mid layers are the usual default, but the best layer varies by concept and input.

**Effect on the project's claims**
- **H / C (safety at ~57-61% depth in both models): pre-empted as a qualitative claim.** Relative-depth alignment across families is implicit in Lad et al.'s stages and in mid-layer steering practice. Two 3B models cannot support a "universal ~60%" invariant. Note also that L16 is used for safety, reasoning and the refusal subspace while the sweep covered only layers 15-27 (the README says "layers 15-27"), so the "peak" may be bounded by the sweep range.

---

## 10. Cross-cutting methodological red flags a reviewer will raise

1. **Sample sizes:** 5 prompts for the noise experiment; PCA "100% variance at k=4" suggests n ≈ 5.
2. **Null baselines missing:** random-subspace principal angles in d=3072, random-head ablations, random-direction noise of matched norm, shuffled-label PCA.
3. **Metric validity of R:** dominated by massive activations and BOS, sensitive to DC offset and length, and based on one scalar projection. Also, "rigidity" values of 0.13 at the output and 0.98 for heads are not comparable across signals of different length and normalisation.
4. **Causality language:** "ΔR when a head is disrupted" is not behavioural causality. You need activation patching or path patching with behavioural metrics (refusal rate, stereotype score from validated benchmarks such as BBQ or StereoSet; harmfulness graded by Llama Guard or HarmBench classifiers).
5. **Inconsistent layers:** the safety peak is L16 but the noise is injected at L21; the head named as safety enforcer differs between sections (H2 vs H2/H17/H0).
6. **Steering-into-subspace failure** is explained by intervention design, not by refusal being a singularity (contradicted by Arditi et al.).

---

## 11. Novelty matrix

| Claim | Closest prior work | Novelty |
|---|---|---|
| A. Behaviours are low-dimensional linear subspaces | Arditi 2024; Wollschläger 2025; Pan 2025; Shah 2025; Zou 2023; Park 2024 | **None** (k≈120 is likely an artefact of the method) |
| B. Token-axis FFT spectral-entropy "rigidity" as a behavioural signature | Tamkin 2020 (token-axis DCT on neurons); Verma & Pilanci 2024; Roy & Vetterli 2007 / RankMe (spectral entropy); 2602.18145 (token-axis DFT of attention) | **Potentially novel as an idea**, but the current form is confounded (massive activations, DC, length). Novel only if rebuilt per-PC with controls and shown to add value over probes |
| B'. R independent of variance rank | Ansuini 2019 (PCA misses nonlinear structure) | **Incremental**; a near-trivial consequence of different statistics |
| C1. Safety at mid-depth | Safety Layers (ICLR 2025); Zhou 2024; Arditi 2024 | **None** |
| C2. Safety distributed across category-specific heads | Zhou 2025 Ships (few safety heads); Huang 2025; Zhao 2025 (harm category-specific, refusal shared) | **Incremental / in tension** with prior work |
| C3. Bias in last layer through one dominant head | Vig 2020; Chintam 2023; Liu 2024 (deep-layer bias neurons); Cai 2024 | **Incremental** (new model families; safety-vs-bias contrast in one model is mildly new) |
| D1. Noise breaks refusals | Shahani & Scheutz 2025; Korznikov 2025; Gu 2025 | **None** |
| D2. Token-axis low-pass filtering induces stereotypes | Tamkin 2020 (low-pass = coarse, topic-level information); Wang 2022 (attention as low-pass, oversmoothing) | **Potentially novel** as an intervention result, if it holds against degradation-matched controls |
| D3. Projecting into the refusal subspace → gibberish ("off-manifold") | Arditi 2024 (contradicts: addition gives coherent refusal); Xu 2026 (off-manifold utility collapse); steering-degradation literature | **None** (contradicted / artefact) |
| E. Reasoning subspaces k=3-4 | Aghajanyan 2021; Zhou 2024 Fourier features; ID literature | **None**; probably a sample-size artefact |
| F. CoT modulates rigidity (task-dependent) | Masoomi 2026; 2601.13358; GeoFaith 2605.26893 | **Incremental** (new metric, weak design) |
| G. Near-orthogonal harm-category subspaces | Zhao 2025; Shah 2025; Joad 2026; Alagharu 2026; Wollschläger 2025 (orthogonality ≠ independence); Park 2025 (hierarchical orthogonality) | **None** (and no null baseline) |
| H. ~60% relative depth invariance and a "control layer" | Lad 2025 (stages; includes Llama-3.2/Qwen-2.5); Skean 2025; Cheng 2025; steering-layer papers | **Incremental** (2 models, truncated sweep) |
| Attractor framing | Fernando & Guitchounts 2025; Sarfati 2025; Wang 2025 (attractor cycles); Ramsauer 2021; Geshkovski | **None** as framing; attractor properties are not demonstrated |

---

## 12. Angles that may still be novel and publishable

1. **Token-axis spectral signatures of safety-relevant states, done properly.** Compute power spectra or spectral entropy along token positions **per principal component or per neuron** (as in Tamkin 2020), after (i) removing BOS and massive-activation dimensions (Sun et al. 2024), (ii) mean-detrending, and (iii) length-matching or using a fixed-window STFT. Ask whether frequency-band energy in particular subspaces separates harmful / jailbroken / benign prompts beyond a difference-in-means linear probe, Latent Guard (Zhao 2025) or the Arditi direction's projection. Token-axis frequency analysis of *safety behaviour* looks largely unexplored (prior token-axis work covers BERT tasks, pre-training, and attention spectra for hallucination).
2. **Frequency-selective interventions on the token axis as a causal tool.** Low-, band- and high-pass filtering of the residual stream at layer ℓ, with degradation-matched controls (same L2 change via random noise, high-pass of equal energy, random-head ablation). Testable hypothesis: removing high-frequency (local, token-specific) content forces reliance on priors, which raises stereotyped completions on BBQ/StereoSet, while low-frequency removal does not. Link this to attention-as-low-pass and oversmoothing theory (Wang 2022; Dong 2021; Geshkovski). A clean positive result would be new.
3. **A controlled within-model comparison of safety vs bias circuitry across depth and families.** Ships/Sahara-style head attribution plus path patching on safety, and causal mediation on bias, in several sizes (1B-70B) of Llama-3.x, Qwen-2.5/3 and Gemma. Test (a) whether safety heads are concentrated or distributed (adjudicating against Zhou 2025 and Huang 2025), (b) whether bias heads sit at the final layers, and (c) whether relative depth is preserved with scale. This is incremental, but a careful version with negative results is publishable (e.g. at a workshop, or in a main track if it covers scale).

(Optional 4th: an actual **attractor test along generation time**. Perturb the residual stream at token t and measure whether trajectories return, i.e. recovery time or Lyapunov-like divergence, for refusal vs compliance continuations. That would justify the "attractor" vocabulary and connect to Fernando & Guitchounts 2025, Sarfati 2025 and Qi 2025, "shallow alignment".)

---

## 13. Baselines and prior methods a reviewer will demand

- **Directions/subspaces:** difference-in-means refusal direction with directional ablation and addition (Arditi 2024); RepE reading vectors (Zou 2023); CAA (Rimsky 2024); refusal cones (Wollschläger 2025); harmfulness vs refusal directions (Zhao 2025); linear probes; SAE features (O'Brien 2024; Joad 2026).
- **Head attribution:** Ships/Sahara (Zhou 2025); RDSHA (Huang 2025); activation and path patching; causal mediation (Vig 2020; Chintam 2023); random-head ablation controls; self-repair checks (McGrath 2023).
- **Dimension:** TwoNN (Ansuini 2019), GRIDE (Cheng 2025), effective rank (Roy & Vetterli 2007) / RankMe, participation ratio; PCA with n ≫ k and bootstrap CIs; shuffled-label nulls.
- **Geometry:** principal angles against a **random-subspace null** of matched dimension in d=3072; representational independence tests (Wollschläger 2025).
- **Perturbation:** random-direction noise and steering with norm matched to ‖h_ℓ‖ (Korznikov 2025; Shahani & Scheutz 2025); ASA/LAPT (Gu 2025); weight-level attribution (Wei 2024).
- **Spectral metric controls:** remove BOS and massive dimensions (Sun 2024; Xiao 2024; Gu 2025 sinks); mean-detrend; length matching; per-PC spectra; compare against effective rank or prompt entropy (Skean 2025) and plain norm or variance statistics.
- **Evaluation:** HarmBench/AdvBench/JailbreakBench-style harmful sets with a classifier judge (e.g. Llama Guard), over-refusal sets (XSTest-like), BBQ/StereoSet for bias, perplexity or coherence checks for every intervention, and n ≥ a few hundred prompts with confidence intervals. (Benchmark names are given as standard practice; I did not verify their citations in this review.)

---

## References

Verified [V] unless marked [V-id] (title and arXiv ID from a search listing only; authors and venue not checked).

1. Arditi, A., Obeso, O., Syed, A., Paleka, D., Panickssery, N., Gurnee, W., Nanda, N. (2024). Refusal in Language Models Is Mediated by a Single Direction. NeurIPS 2024. arXiv:2406.11717. https://arxiv.org/abs/2406.11717 (author list from memory beyond "Arditi ... Nanda"; confirm)
2. Wollschläger, T., Elstner, J., Geisler, S., Cohen-Addad, V., Günnemann, S., Gasteiger, J. (2025). The Geometry of Refusal in Large Language Models: Concept Cones and Representational Independence. ICML 2025 (PMLR 267). arXiv:2502.17420.
3. Pan, W., et al. (2025). The Hidden Dimensions of LLM Alignment: A Multi-Dimensional Analysis of Orthogonal Safety Directions. ICML 2025 (PMLR 267:47697-47716). arXiv:2502.09674.
4. Zhao, J., Huang, J., Wu, Z., Bau, D., Shi, W. (2025). LLMs Encode Harmfulness and Refusal Separately. NeurIPS 2025. arXiv:2507.11878.
5. Shah, M., Angeline, S., Rajendra Kumar, A., Chheda, N., Zhu, K., Sharma, V., O'Brien, S., Cai, W. (2025). The Geometry of Harmfulness in LLMs through Subconcept Probing. arXiv:2507.21141.
6. Joad, F., Hawasly, M., Boughorbel, S., Durrani, N., Sencar, H. T. (2026). There Is More to Refusal in Large Language Models than a Single Direction. EMNLP 2026. arXiv:2602.02132.
7. Alagharu, R., Singh, I. S., Shamsudeen, S., Wu, Z., Panda, A. (2026). From Refusal Tokens to Refusal Control: Discovering and Steering Category-Specific Refusal Directions. arXiv:2603.13359.
8. [V-id] Refusal Register is Causally Steerable: Decomposing the Refusal Direction into Category-Aligned Components in Gemma-2-9B-IT. arXiv:2611.20405.
9. Li, S., Yao, L., Zhang, L., Li, Y. (2025). Safety Layers in Aligned Large Language Models: The Key to LLM Security. ICLR 2025. arXiv:2408.17003.
10. Zhou, Z., et al. (2024). How Alignment and Jailbreak Work: Explain LLM Safety through Intermediate Hidden States. Findings of EMNLP 2024. arXiv:2406.05644.
11. Ball, S., Kreuter, F., Rimsky, N. (2024/2026). Understanding Jailbreak Success: A Study of Latent Space Dynamics in Large Language Models. EACL 2026. arXiv:2406.09289.
12. Wang, X., Wang, M., Liu, Y., Schütze, H., Plank, B. (2025). Refusal Direction is Universal Across Safety-Aligned Languages. NeurIPS 2025. arXiv:2505.17306.
13. O'Brien, K., et al. (2024). Steering Language Model Refusal with Sparse Autoencoders. ICML 2025 Actionable Interpretability Workshop. arXiv:2411.11296.
14. Zou, A., Phan, L., et al., Hendrycks, D. (2023). Representation Engineering: A Top-Down Approach to AI Transparency. arXiv:2310.01405.
15. Park, K., Choe, Y. J., Veitch, V. (2024). The Linear Representation Hypothesis and the Geometry of Large Language Models. ICML 2024 (PMLR 235). arXiv:2311.03658.
16. Park, K., Choe, Y. J., Jiang, Y., Veitch, V. (2025). The Geometry of Categorical and Hierarchical Concepts in Large Language Models. ICLR 2025. arXiv:2406.01506.
17. Turner, A. M., et al. (2023/2024). Steering Language Models With Activation Engineering. arXiv:2308.10248.
18. Rimsky (Panickssery), N., Gabrieli, N., Schulz, J., Tong, M., Hubinger, E., Turner, A. (2024). Steering Llama 2 via Contrastive Activation Addition. ACL 2024. arXiv:2312.06681.
19. Marks, S., Tegmark, M. (2024). The Geometry of Truth: Emergent Linear Structure in LLM Representations of True/False Datasets. COLM 2024. arXiv:2310.06824.
20. Tan, D., Chanin, D., Lynch, A., Kanoulas, D., Paige, B., Garriga-Alonso, A., Kirk, R. (2024). Analysing the Generalisation and Reliability of Steering Vectors. NeurIPS 2024. arXiv:2407.12404.
21. Xu, Z., et al., Zhang, N. (2026). Why Steering Works: Toward a Unified View of Language Model Parameter Dynamics. ACL 2026. arXiv:2602.02343.
22. [V-id] Mind the Performance Gap: Capability-Behavior Trade-offs in Feature Steering. arXiv:2602.04903. Also [V-id] arXiv:2510.13285, 2606.06735, 2605.01167, 2604.08169 (steering coherence and norm papers).
23. Vig, J., Gehrmann, S., Belinkov, Y., Qian, S., Nevo, D., Singer, Y., Shieber, S. (2020). Investigating Gender Bias in Language Models Using Causal Mediation Analysis. NeurIPS 2020.
24. Chintam, A., Beloch, R., Zuidema, W., Hanna, M., van der Wal, O. (2023). Identifying and Adapting Transformer-Components Responsible for Gender Bias in an English Language Model. BlackboxNLP 2023. arXiv:2310.12611.
25. [V-id] Cai, Y., et al. (2024). Locating and Mitigating Gender Bias in Large Language Models. arXiv:2403.14409.
26. [V-id] Liu, Y., et al. (2024). The Devil is in the Neurons: Interpreting and Mitigating Social Biases in Pre-trained Language Models. arXiv:2406.10130 (ICLR 2024 per listing; unconfirmed).
27. Yu, Z., Ananiadou, S. (2025). Understanding and Mitigating Gender Bias in LLMs via Interpretable Neuron Editing. arXiv:2501.14457.
28. [V-id] Bi-directional Bias Attribution: Debiasing Large Language Models without Modifying Prompts. ICLR 2026. arXiv:2602.04398.
29. [V-id] Demographic-bias edge circuits in GPT-2/Llama-2, arXiv:2506.05166; BiasGym, arXiv:2508.08855.
30. Ansuini, A., Laio, A., Macke, J. H., Zoccolan, D. (2019). Intrinsic dimension of data representations in deep neural networks. NeurIPS 2019. arXiv:1905.12784.
31. Valeriani, L., Doimo, D., Cuturello, F., Laio, A., Ansuini, A., Cazzaniga, A. (2023). The geometry of hidden representations of large transformer models. NeurIPS 2023. arXiv:2302.00294.
32. Cheng, E., Doimo, D., Kervadec, C., Macocco, I., Yu, L., Laio, A., Baroni, M. (2025). Emergence of a High-Dimensional Abstraction Phase in Language Transformers. ICLR 2025. arXiv:2405.15471.
33. Aghajanyan, A., Zettlemoyer, L., Gupta, S. (2021). Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning. ACL 2021. arXiv:2012.13255.
34. Skean, O., Arefin, M. R., Zhao, D., Patel, N., Naghiyev, J., LeCun, Y., Shwartz-Ziv, R. (2025). Layer by Layer: Uncovering Hidden Representations in Language Models. ICML 2025. arXiv:2502.02013.
35. Roy, O., Vetterli, M. (2007). The effective rank: A measure of effective dimensionality. EUSIPCO 2007, pp. 606-610.
36. Garrido, Q., Balestriero, R., Najman, L., LeCun, Y. (2023). RankMe: Assessing the Downstream Performance of Pretrained Self-Supervised Representations by Their Rank. ICML 2023. arXiv:2210.02885.
37. Tamkin, A., Jurafsky, D., Goodman, N. (2020). Language Through a Prism: A Spectral Approach for Multiscale Language Representations. NeurIPS 2020. arXiv:2011.04823.
38. Verma, P., Pilanci, M. (2024). Towards Signal Processing In Large Language Models. arXiv:2406.10254.
39. Wang, P., Zheng, W., Chen, T., Wang, Z. (2022). Anti-Oversmoothing in Deep Vision Transformers via the Fourier Domain Analysis: From Theory to Practice. ICLR 2022. arXiv:2203.05962.
40. Dong, Y., Cordonnier, J.-B., Loukas, A. (2021). Attention is not all you need: pure attention loses rank doubly exponentially with depth. ICML 2021. arXiv:2103.03404.
41. Geshkovski, B., Letrouit, C., Polyanskiy, Y., Rigollet, P. (2023-2025). A mathematical perspective on Transformers. arXiv:2312.10794.
42. Sun, M., Chen, X., Kolter, J. Z., Liu, Z. (2024). Massive Activations in Large Language Models. COLM 2024. arXiv:2402.17762.
43. Xiao, G., Tian, Y., Chen, B., Han, S., Lewis, M. (2024). Efficient Streaming Language Models with Attention Sinks. ICLR 2024. arXiv:2309.17453.
44. Gu, X., Pang, T., Du, C., Liu, Q., Zhang, F., Du, C., Wang, Y., Lin, M. (2025). When Attention Sink Emerges in Language Models: An Empirical View. ICLR 2025. arXiv:2410.10781.
45. [V-id] Attention Sinks and Outlier Features: A "Catch, Tag, and Release" Mechanism for Embeddings. arXiv:2502.00919. [V-id] A Unified View of Attention and Residual Sinks, arXiv:2601.22966. [V-id] arXiv:2605.08504; 2606.20743.
46. [V-id] LLM Hallucination Detection: A Fast Fourier Transform Method Based on Hidden Layer Temporal Signals. arXiv:2509.13154. [V-id] Detecting Contextual Hallucinations in LLMs with Frequency-Aware Attention, ICML 2026, arXiv:2602.18145. [V-id] A Graph Signal Processing Framework for Hallucination Detection in LLMs, arXiv:2510.19117.
47. Zhou, T., Fu, D., Sharan, V., Jia, R. (2024). Pre-trained Large Language Models Use Fourier Features to Compute Addition. NeurIPS 2024. arXiv:2406.03445.
48. Fernando, J., Guitchounts, G. (2025). Transformer Dynamics: A neuroscientific approach to interpretability of large language models. arXiv:2502.12131 (CCN 2025 abstract). (First names not verified.)
49. Sarfati, R., Liu, T. J. B., Boullé, N., Earls, C. J. (2025). Lines of Thought in Large Language Models. ICLR 2025. arXiv:2410.01545. (Initials not verified.)
50. Wang, Z., et al. (2025). Unveiling Attractor Cycles in Large Language Models: A Dynamical Systems View of Successive Paraphrasing. ACL 2025. arXiv:2502.15208. (Author list not verified.)
51. [V-id] Mahaut, M., Franzon, F. (2025). Repetitions are not all alike: distinct mechanisms sustain repetition in language models. arXiv:2504.01100.
52. Ramsauer, H., et al. (2021). Hopfield Networks is All You Need. ICLR 2021. arXiv:2008.02217.
53. [V-id] Latent Trajectory Dynamics in LLMs: A Manifold Evolution Framework, arXiv:2505.20340; Hallucination as Trajectory Commitment, arXiv:2604.15400; Circular Reasoning / LoopBench, arXiv:2601.05693.
54. Shahani, P. S., Scheutz, M. (2025). Noise Injection Systemically Degrades Large Language Model Safety Guardrails. arXiv:2505.13500.
55. Korznikov, A., Galichin, A., Dontsov, A., Rogov, O. Y., Oseledets, I., Tutubalina, E. (2025). The Rogue Scalpel: Activation Steering Compromises LLM Safety. arXiv:2509.22067.
56. Gu, T., Huang, K., Wang, Z., Wang, Y., Li, J., Yao, Y., Yao, Y., Yang, Y., Teng, Y., Wang, Y. (2025). Probing the Robustness of Large Language Models Safety to Latent Perturbations. arXiv:2506.16078.
57. [V-id] Jailbreaking Open-Weight LLMs via Random Embedding Perturbations, arXiv:2610.07125; Re-Triggering Safeguards within LLMs for Jailbreak Detection, arXiv:2605.10611.
58. Qi, X., Panda, A., Lyu, K., Ma, X., Roy, S., Beirami, A., Mittal, P., Henderson, P. (2025). Safety Alignment Should Be Made More Than Just a Few Tokens Deep. ICLR 2025. arXiv:2406.05946.
59. Wei, B., Huang, K., Huang, Y., Xie, T., Qi, X., Xia, M., Mittal, P., Wang, M., Henderson, P. (2024). Assessing the Brittleness of Safety Alignment via Pruning and Low-Rank Modifications. ICML 2024. arXiv:2402.05162.
60. Zhou, Z., et al. (2025). On the Role of Attention Heads in Large Language Model Safety. ICLR 2025 (oral). arXiv:2410.13708. (Author list not verified beyond the first author.)
61. Huang, C., Zhang, Z., Yue, J., Li, Q., Zhang, C., Liu, T. (2025). Safety Alignment Should Be Made More Than Just A Few Attention Heads. arXiv:2508.19697.
62. McGrath, T., Rahtz, M., Kramár, J., Mikulik, V., Legg, S. (2023). The Hydra Effect: Emergent Self-repair in Language Model Computations. arXiv:2307.15771.
63. Masoomi, A., Bazzaz, M., Javanmard, A., Mirrokni, V. (2026). Geometric Signatures of Reasoning: A Spectral Perspective on Task Hardness. arXiv:2607.01571.
64. [V-id] The Geometry of Thought: How Scale Restructures Reasoning in LLMs, arXiv:2601.13358; GeoFaith, arXiv:2605.26893; Chaos in reason, arXiv:2607.27805; Effective Reasoning Chains Reduce Intrinsic Dimensionality, arXiv:2602.09276.
65. Lad, V., Lee, J. H., Gurnee, W., Tegmark, M. (2025). The Remarkable Robustness of LLMs: Stages of Inference? NeurIPS 2025. arXiv:2406.19384.
66. [V-id] Selective Steering, arXiv:2601.19375; Where to Steer, arXiv:2604.03867; Small Vectors, Big Effects, arXiv:2509.06608.
