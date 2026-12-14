# Novelty check: token-axis spectral / transfer-function program for LLM interpretability
Date of search: 2026-12-14. Method: web search plus arXiv abstract-page fetches. "Verified" means title, authors, date and ID were checked on the arXiv or proceedings page. Venue is given only where the page or proceedings listing confirms it.

## Verified prior work, grouped by topic

### A. Token-axis spectra, timescales, persistence (Pillar 1)
1. Tamkin, Jurafsky, Goodman. "Language Through a Prism: A Spectral Approach for Multiscale Language Representations." NeurIPS 2020. arXiv:2011.04823. DCT along the token axis of each BERT neuron, then low/band/high-pass filtering. Low-pass helps topic classification, high-pass helps POS tagging and dialog acts (judged by probe performance). Also a "Prism" training layer. Neuron basis, not directions or features. Filtering is applied to frozen representations for probing, not fed back into the model, and there is no behavioural causality.
2. Chien, Zhang, Honey. "Mapping the Timescale Organization of Neural Language Models." ICLR 2021. arXiv:2012.06717. Neuroscience-style per-unit timescales, but in LSTMs, not transformers. Finds a small set of long-timescale "integrator" and "controller" units.
3. Skrill, Norman-Haignere. "Large language models transition from integrating across position-yoked, exponential windows to structure-yoked, power-law windows." NeurIPS 2023 (proceedings pp. 638-654). Uses word swaps to estimate integration windows per layer. Windows shift from exponential to power-law with depth. Verified on the NeurIPS proceedings page; arXiv ID NOT verified.
4. Cagnetta, Acevedo. "Deep Latents, Long Memory: Latent persistence explains temporal correlations in transformer activations." arXiv:2611.18089 (13 Nov 2026), preprint. CLOSEST to Pillar 1. Token-axis autocorrelation of layer activations has slowly decaying tails that grow with depth. In real LLMs, SAE-feature persistence predicts autocorrelation magnitude and increases with depth. Ablating persistent SAE features reduces the autocorrelation. No power spectra and no surrogate nulls are mentioned in the abstract. No refusal or probe directions.
5. Luo, Espinosa Zarlenga, Jamnik. "Persistent Sparse Autoencoders: Learning Feature-Specific Timescales in Language Model Representations." arXiv:2607.17117 (v1 Jul 2026, v3 Nov 2026). No venue on arXiv; a NeurIPS 2026 virtual page appeared in search but I did NOT verify acceptance. Finds that standard SAE features persist: the hidden state stays aligned with a feature after it fires. Learns a decay coefficient per feature, giving fast and slow features. Includes a prompt-injection monitoring case study in which slow features carry the signal.
6. Bhalla, Oesterling, Verdun, Lakkaraju, Calmon. "Temporal Sparse Autoencoders: Leveraging the Sequential Nature of Language for Interpretability." ICLR 2026 (Oral). arXiv:2511.05541. Adds a contrastive loss that encourages high-level features to stay consistent across adjacent tokens, separating slow semantic features from fast syntactic ones.
7. Lubana et al. (16 authors). "Priors in Time: Missing Inductive Biases for Language Model Interpretability." ICLR 2026. arXiv:2511.01836. Argues that SAEs assume temporal independence while LM activations are non-stationary. Its Temporal Feature Analysis splits activations into a slow predictable part and a fast novel part, and handles event boundaries and garden-path sentences.
8. Yang, Bao, Bin, Yang, Chen. "Turbulence-like 5/3 spectral scaling in contextual representations of language as a complex system." arXiv:2604.05536 (Apr 2026), preprint. Power spectrum of embedding-step changes along tokens follows about f^-5/3. Absent under token shuffling and in static embeddings. Covers the whole embedding, not directions or features.
9. Background: He et al. "Fourier Transformer" (arXiv:2305.15099) shows hidden-state energy shifting to low sequence frequencies with depth in RoBERTa. Not re-verified beyond the search snippet.

### B. Perturbation propagation, linear response, stability (Pillar 2)
10. Olivieri, Pérez Rodríguez. "Transformer Field Theory: A Response-Theoretic Approach to Mechanistic Interpretability." arXiv:2605.25225 (May/Jun 2026), preprint. CLOSEST to Pillar 2. Treats the residual stream as a field over (layer, token), a patch as a source, and studies sensitivity fields, Green functions and adjoint patch-site selection on GPT-2 small and medium. Reports a bounded local linear regime and anisotropic propagation in (Δlayer, Δtoken). Per the full text: perturbations are full-residual random or gradient directions, NOT feature directions. Decay with token distance is not quantified, there is no Fourier/frequency analysis, no attractor or stability claims, and the link to steering is framed but not tested.
11. Luick. "Universal Response and Emergence of Induction in LLMs." arXiv:2411.07071 (Nov 2024), preprint. Weak single-token residual perturbations, response measured at downstream positions. Finds a scale-invariant (linear) regime and uses it to trace induction in Gemma-2-2B, Llama-3.2-3B and GPT-2-XL.
12. Brändel, Köhler, Rheinbach. "How Token Influence Decays with Distance: A Green-Function View of Trained Language Models." arXiv:2606.29139 (Jun 2026). The page cites DOI 10.1088/2632-2153/aebb8c (an IOP MLST-style DOI, journal not confirmed). Gradient sensitivity of next-token predictions to earlier input embeddings, resolved by distance, decays as a power law in trained Pythia and Qwen2.5-0.5B but not in random-init models. Input-embedding level only, with no internal directions.
13. Xiang. "A Conditional No-Hair Theorem for Transformers: How Language Models Forget Their Prompt." arXiv:2610.24133 (Oct/Nov 2026). The hidden-state difference between two prompts given a shared continuation decays roughly as a power law in generated tokens. Includes a theoretical bound.
14. Akarlar. "Hallucination as Trajectory Commitment: Causal Evidence for Asymmetric Attractor Dynamics in Transformer Generation." arXiv:2604.15400 (Apr 2026). Patching shows asymmetric, attractor-like basins: corruption needs one step, correction needs a sustained intervention.
15. Ferreira da Silva, Heimersheim. "Evidence for feature-specific error correction in LLMs." arXiv:2606.24964 (Jun 2026). Activation plateaus and an L^p model show less robustness along feature directions than along their mixtures. Measured at one site, with no token-axis decay.
16. Janiak et al. "Characterizing stable regions in the residual stream of LLMs." arXiv:2409.17113 (2024). Full author list not re-verified. Heimersheim and Mendel's activation-plateau work is a LessWrong report, not on arXiv.
17. Fernando, Guitchounts. "Transformer Dynamics: A neuroscientific approach to interpretability of large language models." arXiv:2502.12131 (Feb 2025). Attractor-like dynamics across LAYERS only.
18. Chae. "Infrared Organization and Critical Cognitive Field Formation in Transformer Dynamics." arXiv:2607.10923 (Jul 2026), and "Infrared Universality of Collective Dynamics across Transformer and State-Space Architectures." arXiv:2608.18592 (Aug 2026). Relaxation-time spectra from Jacobian eigenvalues with a flat density of slow modes. Framed through a speculative "Cognitive Field Theory" and not feature-specific.

### C. Position-varying / time-varying steering (Pillar 2b)
19. Zhu, Zhu. "One Token Can Be Enough: Bridging Prompting and Activation Steering with Prefix Steering." arXiv:2610.04967 (Oct 2026). Steering over a short span starting at the last prompt token, down to one token, matches much of full steering. Varies duration and strength, which amounts to a box or impulse input. Search snippets mention linear and exponential decay schedules, which I did not confirm on the abstract page.
20. Avrahami, Nachmani. "ILRR: Inference-Time Steering Method for Masked Diffusion Language Models." AACL-IJCNLP 2026. arXiv:2601.21647. "Spatially Modulated Steering" varies intensity across sequence positions. Search snippets say cosine-like waveforms work best (not confirmed on the abstract page). Applies to masked diffusion LMs, not autoregressive ones.
21. Other unverified snippets: arXiv:2510.01246 (decaying SAE steering coefficient) and arXiv:2510.10205 (PIXEL, position-wise steering strength). Placement studies (all prompt tokens vs. last token vs. generated tokens) show very different usable strengths. I found NO paper that treats steering as a DC input or probes frequency response with sinusoidal or band-limited steering signals in autoregressive LLMs.

### D. Sequence-axis band filtering / ablation (Pillar 3)
- Tamkin et al. 2020 (item 1) is the only clear precedent: sequence-axis filters on neurons, with effects measured by probes.
- Zhou, Fu, Sharan, Jia. "Pre-trained Large Language Models Use Fourier Features to Compute Addition." arXiv:2406.03445 (2024). The low- and high-pass filters here act over the NUMBER/vocabulary basis, NOT the token axis. It is a methodological analogue (frequency-band ablation that changes behaviour), not a precedent.
- Cagnetta & Acevedo (item 4) ablate persistent SAE features, which is feature removal rather than band removal, and measure autocorrelation rather than behaviour.
- I found no paper that removes only the slow or only the fast component of a feature or direction trajectory inside an autoregressive LLM forward pass, with energy matching, and measures behaviour.

### E. Refusal and position or temporal dynamics (Pillar 1/2 refusal angle)
22. Arditi, Obeso, Syed, Paleka, Panickssery, Gurnee, Nanda. "Refusal in Language Models Is Mediated by a Single Direction." arXiv:2406.11717 (2024). NeurIPS 2024 from memory; the arXiv page lists no venue. Extracts the direction per post-instruction position and layer, and briefly shows adversarial suffixes disrupting how the refusal direction propagates across positions.
23. Zhao, Huang, Wu, Bau, Shi. "LLMs Encode Harmfulness and Refusal Separately." arXiv:2507.11878 (v1 Jul 2025, v5 Jul 2026). Harmfulness is encoded at the last instruction token and refusal at the final post-instruction token, so the two are positionally separated.
24. Qi, Panda, Lyu, Ma, Roy, Beirami, Mittal, Henderson. "Safety Alignment Should Be Made More Than Just a Few Tokens Deep." ICLR 2025 (Oral). arXiv:2406.05946. Alignment is concentrated in the first few output tokens, which is a behavioural rather than representational timescale.
25. Kwon. "Breaking Refusal in the First Half: A Mechanistic Study of the Prefill Jailbreak." arXiv:2607.14147 (Jul 2026). Prefill attacks break refusal in an early response window. The harm representation on the prompt side stays intact, and injecting the refusal state reverses 74% of jailbreaks. Per-step projections are flagged as confounded by token content.
- Unverified: COSMIC (arXiv:2506.00085) selects refusal directions over the last five post-instruction positions. A 2026 paper reportedly found that fixed refusal ablation outperforms per-token reprojection; I did not identify it.
- I found NO spectral or timescale characterisation of the refusal direction over long documents or generations.

## Per-pillar assessment

### Pillar 1, timescale atlas
- Closest: Cagnetta & Acevedo 2026; Persistent SAEs 2026; T-SAE and Priors in Time (ICLR 2026); Tamkin 2020; Skrill & Norman-Haignere 2023; Yang et al. 2026.
- Already shown: features or latents have heterogeneous timescales, slow ones become more prevalent with depth, SAE persistence drives activation autocorrelation, and slow/fast decompositions are interpretable. Whole-embedding spectra are power-law and break under shuffling.
- Gap: a per-direction power-spectrum atlas covering refusal, probe directions and SAE features in one framework; formal surrogate nulls (phase-randomised or IAAFT vs. shuffle), which separate linear autocorrelation from nonlinear or event structure; spectral shape (peaks, 1/f slope, knee frequency) rather than a single decay time; and the refusal direction specifically.
- Rating: incremental for SAE features and depth trends. Likely novel for the refusal and probe-direction spectra and for the surrogate-null methodology.

### Pillar 2, transfer functions
- Closest: Transformer Field Theory 2026; Luick 2024; Brändel et al. 2026; Xiang 2026; Akarlar 2026; Prefix Steering 2026; ILRR 2026.
- Already shown: a local linear-response regime exists. Green-function propagation over (layer, token) has been mapped for random and gradient directions. Token influence and prompt memory decay as power laws. Attractor-like asymmetry has been shown for hallucination. Short-span or impulse steering works.
- Gap: impulse responses ALONG VALIDATED FEATURE DIRECTIONS, read out on the same and other directions (a direction-to-direction transfer matrix); a Fourier-domain frequency response (gain and phase vs. token frequency, per layer); a decay-vs-persist test of attractor claims for specific features such as refusal; and steering as DC input with a systematic sinusoidal or band-limited sweep in autoregressive LLMs, which nobody has done.
- Rating: incremental on the linear-response machinery, which TFT and Luick have pre-empted. Likely novel for the frequency-response and non-DC-steering framing applied to feature directions.

### Pillar 3, band-limited interventions
- Closest: Tamkin 2020 (probing after filtering, outside the model); Zhou et al. 2024 (band ablation in number space); Cagnetta & Acevedo (feature ablation).
- Gap: in-forward-pass, energy-matched, causal (or causal-filtered) slow-only and fast-only ablation of a single direction's token trajectory, with behavioural readouts.
- Rating: likely novel.

## Framing recommendation
Frame the program as "causal systems identification of feature dynamics", not as "LLMs have timescales", which is already established. The headline contributions should be:
(i) frequency response and transfer matrices along validated directions, with a specific test of refusal: whether it is a persistent DC state or a transient read-out;
(ii) non-DC steering, showing whether low- and high-frequency steering signals are low-pass filtered, amplified or ignored;
(iii) energy-matched band ablations with behavioural effects.
Treat Pillar 1 as the descriptive base that motivates these, and explicitly position it as extending Cagnetta & Acevedo and Persistent SAEs to non-SAE directions with surrogate nulls.
Two technical points: use causal (one-sided) filters, or state clearly that two-sided filters leak future information; and confirm that the linear regime holds for each direction, citing TFT and Luick.

Required baselines and comparisons:
- autocorrelation decay times as in Cagnetta & Acevedo;
- the learned persistence coefficients from Persistent SAEs;
- the T-SAE and Temporal Feature Analysis slow/fast splits;
- Skrill-style word-swap integration windows;
- random, PCA and gradient directions as controls (cf. TFT, Ferreira da Silva & Heimersheim);
- untrained-model and token-shuffled controls (cf. Brändel, Yang);
- for steering: constant all-token steering, last-token-only steering, Prefix Steering, and decaying schedules;
- for refusal: the Arditi direction, plus the harmfulness direction from Zhao et al. to separate the two.
