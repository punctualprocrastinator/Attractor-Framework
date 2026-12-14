# Literature review: "spectroscopy for interpretability"
Probing LLM internals with frequency-domain inputs and measurements along the token axis, and validating those measurements against established interpretability metrics.

Date: 2026-12-14. Scope: broader than `novelty_spectral.md`. That report checked whether the program is new; this one collects the methods, analogues and validation targets the program should borrow from, and states what each established metric predicts for a spectral measure.

## How citations were verified
- **[A]**: title, authors, first-submission date and the comments / journal-ref field were read from the arXiv abstract page in this session (scripted fetch of `arxiv.org/abs/<id>`). A venue is given only when that field states it. Otherwise the entry says "venue not confirmed".
- **[P]**: title, authors, year, journal, volume and pages were confirmed on a publisher, PubMed/PMC, proceedings or institutional page found by web search in this session.
- **[U]**: not verified. Do not cite without checking.
- Items marked "(also in novelty_spectral.md)" were verified there and re-checked on arXiv here.
- 2026 preprints were checked for existence and abstract content only. Their claims are the authors' claims and have not been replicated.

Pilot recap, used throughout: Llama-3.2-3B-Instruct, float32. ±0.05 × mean-token-norm single-token pulses along diff-of-means refusal and sentiment directions and along random directions. The linear regime holds (doubling the pulse gives corr 1.000). Refusal and sentiment propagate 1.6–3× more than random. At layer 8 the refusal response is low-pass and the sentiment response band-pass (peak ≈0.19 cycles/token, 16-token window). A refusal pulse at layer 8 moves refusal log-odds; at layer 14 it does not, so a "read window" closes between L8 and L14.

---

## 1. Spectral and Fourier methods already in ML interpretability

### 1.1 Fourier features in grokking and in arithmetic/number representations
- Nanda et al. (2023) [A, arXiv:2301.05217] reverse-engineer a one-layer transformer that groks modular addition. It embeds inputs on a few key Fourier frequencies and computes with trigonometric identities. Their "progress measures" (restricted/excluded loss in Fourier space) set the precedent that a frequency basis can be both the explanation and the metric.
- Zhong, Liu, Tegmark, Andreas (2023) [A, arXiv:2306.17844, NeurIPS 2023 per arXiv comment] show that the "Clock" (Fourier) algorithm is not unique: "Pizza" circuits also occur. A spectral signature can therefore be sufficient evidence for a mechanism without being necessary for it.
- Zhou, Fu, Sharan, Jia (2024) [A, arXiv:2406.03445; venue not confirmed] find Fourier features over the number/vocabulary basis in pre-trained LLMs. MLPs use low frequencies (magnitude) and attention uses high frequencies (modular/parity). Low- and high-pass ablations in that basis change behaviour. This is a band-ablation analogue, but the basis is number space, not the token axis.
- Kantamneni & Tegmark (2025) [A, arXiv:2502.00873] report that mid-size LLMs represent numbers as a generalised helix and add with a "clock"-like rotation, validated by causal interventions.
- Engels et al. (2024) [A, arXiv:2405.14860, ICLR 2025 per arXiv comment] find irreducible circular features (days of week, months) in GPT-2 and Mistral and intervene on them causally.
- Gurnee & Tegmark (2023) [A, arXiv:2310.02207; venue not confirmed] linearly probe space and time representations.

Relevance: these works establish that frequency structure is legitimate in interpretability, but always over a feature or vocabulary axis. None treats the token axis as a time axis with a transfer function.

### 1.2 RoPE frequency bands
- Su et al. (2021) [A, arXiv:2104.09864], RoFormer: rotary embeddings rotate each 2-D query/key sub-pair at its own frequency θ_i = base^(−2i/d). Every RoPE model therefore has a built-in bank of token-axis oscillators.
- Barbero et al. (2024) [A, arXiv:2410.06205; venue not confirmed] find that Gemma uses the highest RoPE frequencies to build positional attention patterns (e.g., previous-token or diagonal heads) and the lowest frequencies as semantic channels.
- Liu et al. (2023) [A, arXiv:2310.05209, ICLR 2024], scaling laws of RoPE extrapolation ("critical dimension"); Men et al. (2024) [A, arXiv:2405.14591], the RoPE base bounds context length; Hua et al. (2024) [A, arXiv:2412.17739, ICML 2025], FoPE, which treats each dimension as a mixture of frequencies and analyses spectral damage from linear layers and truncation.

Relevance: a measured token-axis response can be compared with the RoPE frequency allocation of the heads that carry it. A previous-token head implemented on high-frequency RoPE pairs should transmit a lag-1 kernel; low-frequency pairs should carry near-DC content. This is a mechanistic prediction for the frequency response.

### 1.3 Spectral analysis of weights (heavy-tailed self-regularisation, WeightWatcher)
- Martin & Mahoney (2018) [A, arXiv:1810.01075; JMLR version not confirmed here] apply random-matrix theory to weight-matrix eigen-spectra and propose heavy-tailed self-regularisation.
- Martin, Peng, Mahoney (2020) [A, arXiv:2002.06716; "to appear in Nature Communications" per arXiv comment] use power-law exponents (α) of layer spectra to predict model quality without data. This is the basis of the WeightWatcher tool (tool not separately verified).
- Lu et al. (2024) [A, arXiv:2410.10912, NeurIPS 2024], AlphaPruning, use per-layer heavy-tail α to allocate LLM pruning ratios.

Relevance: these are static spectra over the weight-singular-value axis, not dynamics over tokens. They serve as a discriminant control. A token-axis response measure should not be predicted by layer α alone; if it were, it would just be a proxy for weight conditioning.

### 1.4 Spectral bias / frequency principle
- Rahaman et al. (2018) [A, arXiv:1806.08734, ICML 2019]; Xu et al. (2019) [A, arXiv:1901.06523, Commun. Comput. Phys. per comment]: networks fit low input-frequency components first.
- For transformers on Boolean inputs: Bhattamishra et al. (2022) [A, arXiv:2211.12316, ACL 2023] show a bias toward low-sensitivity (low-degree Fourier) functions; Hahn & Rofin (2024) [A, arXiv:2402.09963, ACL 2024] explain why high-sensitivity functions are hard.

Relevance: these papers predict a generic low-pass prior. Directions that respond at mid or high token frequencies (the pilot's sentiment band-pass) are the informative exceptions. Random directions, the null, should show the generic shape.

### 1.5 Attention as a low-pass filter, oversmoothing, rank collapse
- Dong, Cordonnier, Loukas (2021) [A, arXiv:2103.03404]: pure attention loses rank doubly exponentially with depth. Skip connections and MLPs counteract this.
- Wang, Zheng, Chen, Wang (2022) [A, arXiv:2203.05962, ICLR 2022] prove that softmax self-attention is a low-pass filter over tokens and propose high-frequency re-scaling (AttnScale, FeatScale).
- Park & Kim (2022) [A, arXiv:2202.06709, ICLR 2022 Spotlight]: multi-head self-attention acts as a low-pass filter in ViTs, convolutions as high-pass.
- Shi et al. (2022) [A, arXiv:2202.08625, ICLR 2022]: graph-theoretic view of over-smoothing in BERT.
- Noci et al. (2022) [A, arXiv:2206.03126]; Geshkovski et al. (2023) [A, arXiv:2312.10794, Bull. AMS 62 (2025)] model tokens as interacting particles that cluster.
- Wu et al. (2024) [A, arXiv:2405.18781, NeurIPS 2024]: causal masks and LayerNorm change the collapse picture. Causal (and local) masks slow rank collapse, and LayerNorm can prevent it.
- He et al. (2023) [A, arXiv:2305.15099, Findings ACL 2023], Fourier Transformer: hidden-state energy shifts toward low sequence frequencies with depth (also in novelty_spectral.md).
- Lee-Thorp et al. (2021) [A, arXiv:2105.03824, NAACL 2022]: FNet replaces attention with a token-axis FFT, so token-axis Fourier mixing alone is a strong inductive bias.

Relevance: this literature predicts that the average transfer function across layers is low-pass and that a pulse spreads into a DC offset. A spectral measure is interesting only where it departs from that baseline in a direction-specific way. Wu et al. also say the causal mask itself shapes the response, which is a positional confound (§5.3).

### 1.6 Effective rank / RankMe
- Roy & Vetterli (2007) [P, EUSIPCO 2007, pp. 606–610]: effective rank = exp(entropy of normalised singular values).
- Garrido et al. (2022) [A, arXiv:2210.02885, ICML 2023 per journal-ref], RankMe: the effective rank of embeddings predicts downstream SSL performance.

Use: apply effective rank to the direction-to-direction transfer matrix H_ij(ω) (input direction i, readout direction j). A low-rank H means few independent response channels per frequency.

### 1.7 SVCCA / CKA as spectral similarity
- Raghu et al. (2017) [A, arXiv:1706.05806, NIPS 2017]: SVCCA uses an SVD truncation followed by CCA. Kornblith et al. (2019) [A, arXiv:1905.00414, ICML 2019]: CKA, whose linear form is a normalised Hilbert–Schmidt similarity that depends on the eigen-spectra of the Gram matrices.

These are static spectral similarity measures over the sample axis. They are the right convergent and discriminant comparators for "layers with similar transfer functions" (§4.10).

### 1.8 Koopman operator and DMD applied to neural networks and transformers
- Foundations: Koopman (1931) [P, PNAS 17(5):315–318]; Schmid (2010) [P, J. Fluid Mech. 656:5–28], DMD; Brunton, Budišić, Kaiser, Kutz (2022) [P, SIAM Review 64(2):229–340; A, arXiv:2102.12086].
- Applied to training dynamics: Dogra & Redman (2020) [A, arXiv:2006.02361, NeurIPS 2020]; Manojlović et al. (2020) [A, arXiv:2006.11765].
- Applied to sequence networks: Naiman & Azencot (2021) [A, arXiv:2102.07824, AAAI 2023], an operator-theoretic analysis of trained RNNs/LSTMs along the sequence axis.
- Layers as linear operators: Aswani, Jabari, Shafique (2024) [A, arXiv:2409.01308].
- Transformers, depth axis:
  - Kim et al. (2026) [A, arXiv:2602.22988], Residual Koopman Spectral Profiling: whitened DMD on layer-wise residual snapshots predicts training divergence.
  - Dhor & Chen (2026) [A, arXiv:2608.10172] give a controlled Koopman realisation of depth dynamics (EDMDc), an identifiability theorem for its spectrum, and a dissociation theorem: when the realisation is non-normal, the directions carrying activation variance and those carrying information across depth cannot coincide.
  - Kayal & Dashti (2026) [A, arXiv:2611.29113, "Accepted to EACL 2027 Findings" per comment]: DMD of layer-to-layer hidden-state evolution yields per-topic spectral fingerprints across 57 MMLU subjects.

Gap: all transformer Koopman/DMD work found treats depth as time. None fits a Koopman/DMD model along the token axis at a fixed layer, which is what the pulse responses estimate locally. Dhor & Chen's dissociation result gives a testable prediction: diff-of-means directions (high variance) need not be the directions that propagate most. Compare them with propagation-optimal directions, e.g. top singular vectors of H.

### 1.9 Jacobian, linear-response and Green's-function analyses of transformers
- Golden (2025) [A, arXiv:2505.24293, TMLR 10/2025]: for a given input, a "detached Jacobian" gives an almost exactly equivalent linear system for Llama-3, Qwen-3 and Gemma-3, with SVD-based interpretation. This supports the idea that the forward pass is locally linear per input, which justifies linear-response measurements.
- Farnik et al. (2025) [A, arXiv:2502.18147]: Jacobian SAEs sparsify the input-output Jacobian of MLPs.
- Luick (2024) [A, arXiv:2411.07071]: scale-invariant response to weak single-token residual perturbations, used to trace induction in Llama-3.2-3B among other models (also in novelty_spectral.md).
- Olivieri & Pérez Rodríguez (2026) [A, arXiv:2605.25225], Transformer Field Theory: sensitivity fields and Green functions over (layer, token) on GPT-2, using random and gradient directions (also in novelty_spectral.md).
- Brändel, Köhler, Rheinbach (2026) [A, arXiv:2606.29139]: input-embedding sensitivity decays as a power law with token distance in trained models only.
- Xiang (2026) [A, arXiv:2610.24133]: prompt memory decays roughly as a power law.
- Baker, Wang, Hoogland, Murfet (2025) [A, arXiv:2504.18274], "susceptibilities": an explicitly physics-borrowed linear-response quantity. It is the response of weight-posterior expectations to shifts in the data distribution, from singular learning theory, used to attribute structure in small LMs. It is weight-space rather than activation/token-space, but it is the closest ML use of the "susceptibility" vocabulary.

### 1.10 Token-axis timescales (temporal/persistent SAEs, autocorrelation, integration windows)
All verified in novelty_spectral.md and re-checked on arXiv here:
- Tamkin et al. (2020) [A, arXiv:2011.04823, NeurIPS 2020]: DCT band filtering of BERT neurons along tokens.
- Chien, Zhang, Honey (2020) [A, arXiv:2012.06717, ICLR 2021]: LSTM unit timescales.
- Skrill & Norman-Haignere (2023) [P, NeurIPS 2023 proceedings; arXiv ID not found]: word-swap integration windows, exponential then power-law with depth.
- Cagnetta & Acevedo (2026) [A, arXiv:2611.18089]: SAE-feature persistence explains activation autocorrelation.
- Luo, Espinosa Zarlenga, Jamnik (2026) [A, arXiv:2607.17117]: Persistent SAEs with a learned decay per feature.
- Bhalla et al. (2025) [A, arXiv:2511.05541, ICLR 2026 Oral]: Temporal SAEs.
- Lubana et al. (2025) [A, arXiv:2511.01836; arXiv comment says "Preprint"; novelty_spectral.md lists ICLR 2026, not re-confirmed]: Temporal Feature Analysis.
- Yang et al. (2026) [A, arXiv:2604.05536]: f^−5/3 spectra.
- Khajehabdollahi et al. (2023) [A, arXiv:2309.12927, ICLR 2024]: mechanisms of long timescales in RNNs.

---

## 2. Neuroscience analogues worth importing

### 2.1 Intrinsic timescales and temporal receptive windows
- Murray et al. (2014) [P, Nat. Neurosci. 17(12):1661–1663]: the decay of spike-count autocorrelation gives an intrinsic timescale per area, rising from sensory (~50 ms) to prefrontal (~350 ms). This is a descriptive spontaneous-fluctuation measure, the analogue of Pillar 1.
- Hasson et al. (2008) [P, J. Neurosci. 28(10):2539–2550] and Lerner et al. (2011) [P, J. Neurosci. 31(8):2906–2915]: temporal receptive windows estimated by scrambling stimuli at word, sentence and paragraph scales. This is a perturbation-based, stimulus-driven measure. Murray-style (spontaneous) and Hasson-style (driven) timescales are the neural counterparts of the Pillar 1 / Pillar 2 split, and their agreement or disagreement is the question raised in §3.2.

### 2.2 Integration windows in speech and language models
- Norman-Haignere et al. (2022) [P, Nat. Hum. Behav. 6(3):455–469]: the temporal context invariance (TCI) paradigm. Integration windows of 50–400 ms in human auditory cortex; longer windows go with category selectivity.
- Keshishian, Norman-Haignere, Mesgarani (2021) [P, NeurIPS 2021]: TCI applied to DeepSpeech2. Early layers have time-yoked windows and later layers structure-yoked windows. Toolkit: PyTCI.
- Skrill & Norman-Haignere (2023), as above: the same idea in LLMs. These methods can serve as an independent "method" in a multitrait-multimethod design (§4.0). The integration window per layer should match the decay length of the impulse response.

### 2.3 System identification: white noise, Volterra/Wiener kernels, spike-triggered averages
- Marmarelis & Marmarelis (1978) [P, Plenum; Springer reissue DOI 10.1007/978-1-4613-3970-0], *Analysis of Physiological Systems: The White-Noise Approach*: Volterra and Wiener kernels estimated by white-noise cross-correlation.
- Chichilnisky (2001) [P, Network 12(2):199–213]: STA plus a static nonlinearity (LN model).
- Schwartz, Pillow, Rust, Simoncelli (2006) [P, J. Vision 6(4):484–507]: STA and spike-triggered covariance tutorial.
- Precedent on ANNs: Borji & Lin (2019) [A, arXiv:1912.12106; ICLR 2020 poster page seen in search, venue not confirmed on arXiv] apply classification images and spike-triggered analysis to CNNs.
- Steering already used as a quasi-random binary input along tokens: Eshraghi et al. (2026) [A, arXiv:2607.05615], Bernoulli per-token steering. Read as system identification, a Bernoulli-gated steering sequence is a pseudo-random binary input. Cross-correlating it with the output would give the first-order kernel for free.

Import: (i) white-noise or PRBS (pseudo-random binary) inputs along a direction, and recover the first-order kernel h₁(Δt) by cross-correlation in one pass per prompt. (ii) Second-order Wiener kernels h₂(Δt₁, Δt₂) quantify how two pulses interact, i.e. nonlinearity and integration. (iii) An LN model, a linear kernel followed by a static nonlinearity such as refusal log-odds, separates the dynamic part (where and when information travels) from the readout nonlinearity.

### 2.4 Frequency tagging and steady-state evoked responses
- Norcia et al. (2015) [P, J. Vision 15(6):4]: SSVEP review. Drive the system at f, read the response at f and its harmonics with a high signal-to-noise ratio, because the noise is spread across all bins.
- Ding, Melloni, Zhang, Tian, Poeppel (2016) [P, Nat. Neurosci. 19(1):158–164]: syllables at 4 Hz produce cortical peaks at 2 Hz (phrases) and 1 Hz (sentences). These are frequencies that exist only through internal structure-building.
- Frank & Yang (2018) [P, PLoS ONE 13(5):e0197304]: a word-level lexical model reproduces the Ding spectra, so frequency-tagged peaks can come from lower-level stimulus statistics. This is a central caution for us (§5.3).
- Intermodulation (IM) as a nonlinearity and binding marker: Boremanse, Norcia, Rossion (2013) [P, J. Vision 13(11):6] tag two face halves at f1 and f2. IM components (n·f1 ± m·f2) appear only for the integrated whole face. Gordon et al. (2017) [P, eLife 6:e22749], Hierarchical Frequency Tagging, read IM between a bottom-up and a top-down tag as a marker of integration.
- Precedent in LLMs: An et al. (2025) [A, arXiv:2510.13255; NeurIPS 2025 per search listing, not confirmed on arXiv] adapt Ding's paradigm to LLMs (the Hierarchical Frequency Tagging Probe). Stimuli are presented at a fixed structure rate and MLP neurons with peaks at phrase or sentence rates are identified. This is input-side tagging with natural tokens. It does not inject frequency-coded perturbations along feature directions.

Mapping to non-DC steering: add ε·sin(2πf_k t + φ_k)·d_k to the residual at layer ℓ for several directions d_k at distinct f_k. Read the projection of the downstream residual or logits onto any readout direction r, and Fourier-transform it along t. In the linear regime the response at f_k is H_{r,k}(f_k), the transfer from d_k to r. Harmonics 2f_k indicate a single-direction nonlinearity. IM at f_j ± f_k indicates that d_j and d_k interact (a binding/AND-like circuit). This is the most direct import, and no LLM paper doing it was found. novelty_spectral.md came to the same conclusion, and two further searches this session found nothing (closest: position-gated steering, see §5).

### 2.5 Encoding models
- Naselaris, Kay, Nishimoto, Gallant (2011) [P, NeuroImage 56(2):400–410]: a linearising feature space plus a regularised linear map, scored by held-out prediction.
- Schrimpf et al. (2021) [P, PNAS 118(45):e2105646118]: LLM features predict fMRI/ECoG responses to language.

Import: score spectral models by held-out prediction. A transfer-function model fitted on some prompts and frequencies should predict responses to unseen prompts and to non-sinusoidal (e.g., box, prefix) steering schedules. This is predictive validity in the encoding-model sense.

### 2.6 Precedents and cautions for neuroscience methods on ANNs
- Jonas & Kording (2017) [P, PLoS Comput. Biol. 13(1):e1005268]: standard neuroscience analyses applied to a microprocessor find structure but not mechanism. Spectral peaks must be tied to causal tests.
- Sussillo & Barak (2013) [P, Neural Comput. 25(3):626–649]: fixed points and linearisation in RNNs.
- Maheswaranathan et al. (2019) [A, arXiv:1906.10720, NeurIPS 2019]: sentiment RNNs implement line-attractor dynamics. Linearised modes near eigenvalue 1 integrate valence. This is a concrete prior for the pilot's sentiment direction: an integrator should look low-pass, with a pole near 1. The observed band-pass shape in a transformer is therefore not the RNN answer, which makes it interesting.
- Fernando & Guitchounts (2025) [A, arXiv:2502.12131]: neuroscience-style dynamics along layers.
- Also Chien et al., Keshishian et al., An et al. and Borji & Lin, above.

---

## 3. Physics, signal processing and control

### 3.1 Spectroscopy as a measurement paradigm
The template, stated without a specific citation: drive with a known frequency, demodulate the response at that frequency (and harmonics), and read gain/absorption and phase/delay. The lock-in amplifier is its instrument form. Scofield (1994) [P, Am. J. Phys. 62(2):129–133] describes lock-in detection in the frequency domain: multiply by the reference and low-pass filter, which rejects all off-reference noise. The LLM analogue projects the response onto readout direction r, multiplies by e^{−i2πf_k t} and averages over tokens and prompts.

### 3.2 Linear response and fluctuation-dissipation
- Kubo (1966) [P, Rep. Prog. Phys. 29(1):255–284]: in equilibrium, the dissipative part of the response function χ''(ω) is proportional to ω·S(ω)/kT, where S is the spectrum of spontaneous fluctuations.
- ML borrowing: Yaida (2018) [A, arXiv:1810.00004, ICLR 2019 per comment] derives fluctuation-dissipation relations for SGD, a training-dynamics stationarity diagnostic.
- No paper found applying FDT to activation dynamics along tokens. One search this session returned only steering papers.
- Proposed bridge between Pillar 1 and Pillar 2: for direction d, compute S_d(f), the power spectrum of ⟨h_t, d⟩ on natural text after removing the per-prompt mean, using a multitaper estimate and surrogate nulls. Compute χ_d(f) from the pulse or multisine response. LLM inference is not an equilibrium system, so FDT should not hold literally. The ratio T_eff(f) ∝ f·S_d(f)/χ''_d(f) is still a usable descriptor, as "effective temperature" is used for active and biological systems (not verified for this review). A flat T_eff across f means spontaneous fluctuations predict responses, so the cheap descriptive spectra are causal proxies. Structured T_eff marks where they fail. Either outcome is informative.

### 3.3 Transfer functions and MIMO system identification
- Ljung (1999) [P, *System Identification: Theory for the User*, 2nd ed., Prentice Hall].
- Pintelon & Schoukens (2012) [P, *System Identification: A Frequency Domain Approach*, 2nd ed., Wiley-IEEE Press]. Periodic multisine excitation gives leakage-free estimates. Choosing the excited frequency set carefully (e.g., odd harmonics only, with some odd lines left unexcited) lets non-excited lines measure nonlinear distortion and noise in the same experiment. The book's multisine details were not verified on its table of contents; this design is standard in the field.
- Spectral estimation: Thomson (1982) [P, Proc. IEEE 70:1055–1096], multitaper, for short records. Schreiber & Schmitz (1996) [P, Phys. Rev. Lett. 77:635], IAAFT surrogates, which separate linear autocorrelation from nonlinear structure.
- ML architectures that are explicit LTI systems along the token axis: S4 (Gu, Goel, Ré 2021) [A, arXiv:2111.00396, ICLR 2022]; Hyena (Poli et al. 2023) [A, arXiv:2302.10866]; Parnichkun et al. (2024) [A, arXiv:2405.06147], which parameterise SSMs directly by rational transfer functions. Ali, Zimerman, Wolf (2024) [A, arXiv:2403.01590] show that Mamba layers have implicit attention matrices. These models are the positive control: there the token-axis transfer function is known in closed form and the spectroscopy pipeline should recover it.

### 3.4 Koopman
See §1.8. For the token axis, a DMD fit on the time series of a direction's projection gives eigenvalues λ. |λ| near 1 means persistent/integrating and arg λ means oscillatory. These should match the poles of the measured transfer function, a convergent check between descriptive and causal measures.

### 3.5 ML papers that explicitly borrow these tools
- Transformer Field Theory: Green functions and adjoint methods.
- Luick: universal response.
- Brändel et al.: Green functions.
- Baker et al.: susceptibilities.
- Yaida: FDT for SGD.
- Kim et al.: Koopman spectra for stability.
- Dhor & Chen: Koopman identifiability.
- Wang et al. 2022: attention as low-pass, Fourier analysis.
- Yang et al. 2026: turbulence spectra.
- Taimeskhanov & Garreau (2026) [A, arXiv:2612.15310]: steering analysed through an ODE on token frequencies.
- Taimeskhanov, Vaiter, Garreau (2026) [A, arXiv:2602.02712, ICML 2026]: a theory of steering strength.

None combines (a) known-frequency inputs along (b) validated feature directions with (c) lock-in readout and harmonic/IM analysis.

---

## 4. Established metrics and what a meaningful spectral measure must predict

### 4.0 Validation logic
Use Campbell & Fiske's (1959) [P, Psychol. Bull. 56(2):81–105] multitrait-multimethod (MTMM) design, plus predictive validity from encoding models.
- Traits: refusal, harmfulness, sentiment, truth, one SAE latent family, random.
- Methods: spectral gain/phase, activation/attribution patching, probe accuracy, steering efficacy, integration window.
- Convergent validity: the same trait measured by different methods agrees.
- Discriminant validity: different traits measured by the same method do not agree just because they share the method. Spectral measures must not be explained by token norm, position, BOS/sink attention or prompt length; see the failures in `experiments/RESULTS.md`.
- Predictive validity: the spectral measure predicts a held-out causal or behavioural quantity, with incremental R² over the simplest baseline (separability or probe accuracy).
- Faithfulness framing: Jacovi & Goldberg (2020) [A, arXiv:2004.03685, ACL 2020].

### 4.1 Linear probes and difference-of-means directions
- Alain & Bengio (2016) [A, arXiv:1610.01644]; Hewitt & Liang (2019) [A, arXiv:1909.03368, EMNLP 2019] (control tasks); Gurnee et al. (2023) [A, arXiv:2305.01610] (sparse probing).
- Diff-of-means: Marks & Tegmark (2023) [A, arXiv:2310.06824, COLM 2024]; Arditi et al. (2024) [A, arXiv:2406.11717; venue not confirmed], refusal direction; Zhao et al. (2025) [A, arXiv:2507.11878], harmfulness encoded at the last instruction token and refusal at post-instruction tokens.
- Linear representation hypothesis: Park, Choe, Veitch (2023) [A, arXiv:2311.03658, ICML 2024].
- Prediction: probe accuracy measures decodability, not use. A meaningful spectral gain should track causal use. Directions with equal probe accuracy but different patching effects should differ in gain. Directions from Hewitt–Liang control tasks (random labels) should give random-level gain.
- Refusal vs harmfulness: the refusal direction should show the low-pass/persistent response at post-instruction positions and move refusal log-odds. The harmfulness direction should be read earlier, from the last instruction token, with a different read window. The two transfer functions should be separable.

### 4.2 SAEs and their benchmarks
- Cunningham et al. (2023) [A, arXiv:2309.08600]; Gemma Scope (Lieberum et al. 2024) [A, arXiv:2408.05147]; Llama Scope (He et al. 2024) [A, arXiv:2410.20526]; SAEBench (Karvonen et al. 2025) [A, arXiv:2503.09532, ICML 2025]; RAVEL (Huang et al. 2024) [A, arXiv:2402.17700, ACL 2024].
- Prediction:
  - Convergent: a per-latent corner frequency of the impulse response should rank-correlate with Persistent-SAE decay coefficients and Cagnetta–Acevedo autocorrelation.
  - T-SAE "slow" latents should be low-pass and "fast" ones high-pass.
  - Predictive: latents with high causal transfer to the logits should score better on SAEBench's causal metrics (spurious-correlation removal, targeted probe perturbation) than equally interpretable latents with low transfer.
  - Discriminant: activation frequency (density) alone should not explain the spectrum.

### 4.3 Activation and attribution patching, mediation, path patching, circuit discovery, MIB
- Vig et al. (2020) [A, arXiv:2004.12265]; Meng et al. (2022) [A, arXiv:2202.05262, NeurIPS 2022]; Wang et al. (2022) [A, arXiv:2211.00593] (IOI, path patching); Goldowsky-Dill et al. (2023) [A, arXiv:2304.05969]; Zhang & Nanda (2023) [A, arXiv:2309.16042, ICLR 2024]; Heimersheim & Nanda (2024) [A, arXiv:2404.15255]; Conmy et al. (2023) [A, arXiv:2304.14997, NeurIPS 2023], ACDC; Syed, Rager, Conmy (2023) [A, arXiv:2310.10348], EAP; Hanna, Pezzelle, Belinkov (2024) [A, arXiv:2403.17806, COLM 2024], EAP-IG; Kramár et al. (2024) [A, arXiv:2403.00745], AtP*; Geiger et al. (2023) [A, arXiv:2303.02536], DAS; MIB (Mueller et al. 2025) [A, arXiv:2504.13151, ICML 2025].
- Token-axis information-flow precedents: Geva et al. (2023) [A, arXiv:2304.14767, EMNLP 2023] knock out attention edges to show that subject→last-token transfer happens in a band of layers. Ferrando & Voita (2024) [A, arXiv:2403.00824] extract information-flow routes.
- Prediction: the read window should coincide with the layers where attention knockout from the instruction tokens to the final position stops mattering, and with the layer profile of patching effects at the last instruction token. Per-(layer, position) spectral gain to the behavioural readout should rank-correlate with activation-patching effect. On MIB tasks, ranking edges by spectral transfer between components should reach circuit-recovery scores (CPR/CMD) comparable to EAP-IG at lower cost, or the program should report that it does not.

### 4.4 Logit lens and tuned lens
- nostalgebraist (2020) [P, LessWrong post "interpreting GPT: the logit lens"]; Belrose et al. (2023) [A, arXiv:2303.08112].
- Prediction: the layer where a direction's response becomes decodable in the tuned lens (e.g., refusal tokens gain probability) should be the start of its behavioural read window. A pulse after that layer should change lens outputs only at the injected position, not later ones.

### 4.5 Head taxonomies
- Elhage et al. (2021) [P, transformer-circuits.pub/2021/framework]; Olsson et al. (2022) [A, arXiv:2209.11895]; Wang et al. (2022), duplicate-token heads; Xiao et al. (2023) [A, arXiv:2309.17453, ICLR 2024], attention sinks; Gu et al. (2024) [A, arXiv:2410.10781, ICLR 2025]; Sun et al. (2024) [A, arXiv:2402.17762, COLM 2024], massive activations; Gould et al. (2023) [A, arXiv:2312.09230], successor heads; Zheng et al. (2024) [A, arXiv:2409.03752], head survey.
- Predictions:
  - Previous-token heads: the kernel through the head peaks at Δt = 1, giving a broadband, high-frequency transfer. Ablating these heads should remove the lag-1 component of the residual response.
  - Induction heads: on sequences repeated with period P, a pulse at position t should produce a response at t + P (and t + P − 1 via the previous-token composition). On the tagged sequence this appears as a spectral line at 1/P and its harmonics. Luick already traced induction with responses, so this is a calibration, not a discovery.
  - Duplicate-token heads: response at the repeat position read backwards, at lag P from the second occurrence.
  - Attention-sink / BOS heads: near-DC, Δt-independent responses dominated by the sink position. These must be shown not to drive the direction-specific results, given the BOS artefacts in `experiments/RESULTS.md`.
  - Successor heads: a token-identity operation with no lag signature, so a discriminant case. Their effect should appear in the readout direction (ordinal successor), not in the token-axis spectrum.

### 4.6 Steering benchmarks and efficacy metrics
- Turner et al. (2023) [A, arXiv:2308.10248]; Panickssery et al. (2023) [A, arXiv:2312.06681], CAA; Li et al. (2023) [A, arXiv:2306.03341, NeurIPS 2023], ITI; Zou et al. (2023) [A, arXiv:2310.01405], RepE; Tan et al. (2024) [A, arXiv:2407.12404], steerability varies across inputs and behaviours; Im & Li (2025) [A, arXiv:2502.02716]; AxBench (Wu et al. 2025) [A, arXiv:2501.17148].
- Bhattarai & Alhanai (2026) [A, arXiv:2609.14151]: simple separability metrics predict steerability. This is the baseline any spectral predictor must beat.
- Temporal schedules: Zhu & Zhu (2026) [A, arXiv:2610.04967], prefix steering; Eshraghi et al. (2026) [A, arXiv:2607.05615], Bernoulli sparse steering; Gao et al. (2026) [A, arXiv:2605.01844, ICML 2026], where position choice changes sensitivity and stability; Finlayson et al. (2026) [A, arXiv:2610.04183], feature-specific attracting basins along steering directions.
- Prediction:
  - DC gain and persistence of a direction should predict its constant-steering efficacy (AxBench concept score, CAA steerability), with incremental R² over separability.
  - The frequency response should predict which schedules work. Low-pass/persistent directions should tolerate prefix or sparse (Bernoulli) steering, because one pulse persists. Band-pass directions need sustained or appropriately timed input.
  - Measured gain at f should predict the behavioural effect of a sinusoidal or box schedule.

### 4.7 Representational similarity
CKA/SVCCA (§1.7). Prediction: layers with similar transfer functions should have high CKA (convergent). But CKA is static, so token-shuffled inputs or untrained models with matched CKA should show different spectra (discriminant, an "added value" test).

### 4.8 Intrinsic dimension
- Ansuini et al. (2019) [A, arXiv:1905.12784, NeurIPS 2019]; Valeriani et al. (2023) [A, arXiv:2302.00294]; Cheng et al. (2024) [A, arXiv:2405.15471, ICLR 2025], a high-ID "abstraction phase" in mid layers.
- Prediction: the read-window closure (L8→L14 in Llama-3.2-3B, 28 layers) should lie near the ID peak or its end. The effective rank of the transfer matrix H(f) should change across the same layers.

---

## 5. Why spectroscopy helps interpretability, and where it fails

### 5.1 Arguments and evidence
1. **Timing and readout windows.** Patching localises where information is. Probing a pulse at each layer, together with a behavioural readout, gives when it is read. The pilot's L8→L14 closure is this kind of measurement. Prior evidence that reading happens in layer bands comes from attention knockout (Geva et al.) and from the positional split between harmfulness and refusal (Zhao et al.). Spectroscopy adds the latency and duration of the window as a function of Δt.
2. **Persistence vs transient encoding.** Low-frequency gain separates a persistent state, a DC offset carried forward, from a transient or event code (band-pass). Persistent SAEs and Cagnetta–Acevedo show that features differ in persistence descriptively. A transfer function asks whether the model causally maintains a feature or only re-derives it from context.
3. **Frequency multiplexing.** In the verified linear regime, responses superpose. K directions tagged at K distinct frequencies can be probed in one forward pass and demodulated separately, as in SSVEP and multisine MIMO identification. Harmonics and IM give a built-in nonlinearity and interaction check: an IM line at f_i ± f_j on readout r is a direct, cheap signature that directions i and j are combined nonlinearly (Boremanse et al.; Gordon et al.).
4. **Separating write and read.** Inject at layer ℓ (write), read at ℓ' > ℓ on direction r and at the logits (read). Sweeping ℓ and ℓ' gives a write × read map per frequency. Write-side efficacy (does the pulse persist?) and read-side efficacy (does a later component consume it?) can dissociate. The pilot found that refusal at L14 persists in amplitude with a random-like shape yet does not affect behaviour.
5. **Stability analysis.** Pole locations (from DMD or rational fits to H) and gain > 1 at any frequency diagnose amplification. Attractor claims become testable predictions. The pilot found no amplification of single pulses (responses ≈1–2%). Finlayson et al. report basins under larger perturbations, so the linear and nonlinear regimes need to be distinguished.
6. **Efficiency against per-token patching.** A full (Δt, layer) impulse map by single-token patching costs about T × L forward passes per direction per prompt. A multisine with K directions costs about 2 passes (±phase), or a few periods for averaging. Honest comparison: in the linear regime, forward-mode JVPs (Golden; Transformer Field Theory) also give exact responses at one JVP per input direction, so the decisive advantages of multiplexed finite perturbations are (a) one pass for many directions, (b) simultaneous nonlinearity diagnostics via harmonic and IM lines, (c) black-box applicability, and (d) a direct link to deployable steering schedules.
7. **Noise rejection.** Lock-in readout concentrates the signal in one bin, while unrelated activation variance spreads across all bins (Norcia et al.; Scofield). This matters given the low signal levels in the pilot (random floor 0.003).

### 5.2 Positive and negative controls the literature suggests
- Positive: SSMs (S4/Hyena), where H is analytic; induction on repeated random tokens (Luick; Olsson); Fourier/clock tasks (Nanda; Zhong).
- Negative: random directions; untrained models (Brändel; Skrill); token-shuffled inputs (Yang); Hewitt–Liang control-task probe directions.

### 5.3 Known limitations and failure modes
- **Non-stationarity along the sequence.** Transformers are not time-invariant. The kernel h(t, τ) depends on injection position τ, on content, and on the BOS/sink (Xiao et al.; Sun et al.; Gu et al.). Lubana et al. argue that LM activations are intrinsically non-stationary. Mitigations: estimate h(t, τ) at several τ and report shift-invariance error; use time-frequency or bifrequency summaries when it fails; exclude BOS and sink positions.
- **Causal masking.** Responses exist only for Δt ≥ 0, and the mask itself injects position information (Haviv et al. 2022 [A, arXiv:2203.16634, Findings EMNLP 2022]) and shapes oversmoothing (Wu et al. 2024). Two-sided filtering leaks future information.
- **Positional effects.** RoPE frequencies (§1.2) and "lost in the middle" position biases (Liu et al. 2023 [A, arXiv:2307.03172, TACL]) can produce spectral lines unrelated to features. Control by randomising τ and by comparing against random directions at the same positions.
- **Nonlinearity.** Linearity must be verified per direction, layer and amplitude. TFT and Luick report bounded linear regimes, and the pilot verified it at 0.05 and 0.10. Behavioural readouts are nonlinear (log-odds), so use an LN decomposition.
- **Short sequences and frequency resolution.** With N tokens the resolution is 1/N cycles/token and the Nyquist limit is 0.5. In the pilot's 16-token window the "low-pass 0–0.06" band is essentially only the DC bin, and the 0.19 peak is bin 3. These shapes are crude. Use ≥128–512-token contexts, multitaper estimates (Thomson) and surrogate nulls (IAAFT).
- **Stimulus-statistics confounds.** As Frank & Yang showed for Ding et al., spectral peaks can reflect lexical or token statistics rather than structure. Responses must be compared against matched random directions on the same prompts, and against token-shuffled controls.
- **Numerical precision and readout choice.** bf16 rounding swamps the responses (pilot). Hidden-dimension averaging and keyword judges failed in the earlier audit. Use signed projections onto validated readout directions, not |response| averaged over dimensions.
- **Diff-of-means directions may not be propagation-optimal** (Dhor & Chen dissociation). Report results for both diff-of-means directions and the top singular vectors of H.

---

## 6. Validation matrix

| Existing metric / tool | What a meaningful spectral measure should predict | Test design | Tools / models / datasets |
|---|---|---|---|
| Linear probe accuracy; Hewitt–Liang control tasks | Gain tracks causal use, not decodability. Control-task directions give random-level gain. | Match directions on probe accuracy and compare gain and patching effect. Partial correlation of gain with patching, controlling for accuracy. | sklearn probes; Llama-3.2-3B, Gemma-2-2B; Marks–Tegmark truth sets, refusal sets |
| Arditi refusal vs Zhao harmfulness directions | Refusal low-pass and persistent at post-instruction positions with a late read window. Harmfulness read from the last instruction token. Distinct H(f) and windows. | Pulse and multisine on both directions across layers. Readouts: refusal log-odds and harmfulness probe. Double dissociation. | Arditi / Zhao code; AdvBench / HarmBench-style prompts plus benign twins; chat template |
| Activation and attribution patching (incl. AtP*) | Per-(layer, position) spectral gain to behaviour rank-correlates with patching effect. Read-window layers match where patching the last instruction token stops mattering. | Spearman ρ between gain maps and patching maps; Geva-style attention knockout at matched layers. | TransformerLens / nnsight; same prompts |
| Circuit discovery (ACDC, EAP, EAP-IG), MIB | Edge ranking by component-to-component spectral transfer recovers MIB circuits at competitive CPR/CMD and lower cost. | Score edges by transfer at selected f. Compare to EAP-IG on MIB tasks. Report compute. | MIB tasks (IOI, MCQA, arithmetic, ARC); GPT-2, Qwen-2.5-0.5B, Gemma-2-2B, Llama-3.1-8B |
| Logit lens / tuned lens | Tuned-lens decodability of a direction's effect starts at the read-window onset. Post-window pulses change lens output only at the injected position. | Inject pulse, apply tuned lens at each later layer and position, compare with the behavioural window. | tuned-lens package; Llama / Pythia lenses |
| Head taxonomy (previous-token, induction, duplicate, sink, successor) | Previous-token heads give a lag-1, high-frequency kernel. Induction heads give a response at the repeat lag and a line at 1/P on period-P sequences. Sink heads give Δt-independent DC. Successor heads give no lag signature. | Repeated random-token sequences of period P. Head-detector scores vs per-head kernel peak. Ablate a head class and check that the corresponding spectral component disappears. | TransformerLens head detectors; Olsson prefix-matching score; GPT-2, Pythia, Llama-3.2-3B |
| SAE latents (Gemma Scope, Llama Scope, SAEBench) | Corner frequency correlates with Persistent-SAE decay and Cagnetta–Acevedo autocorrelation. High-transfer latents score better on SAEBench SCR/TPP. Activation density does not explain the spectrum. | Inject along decoder directions. Correlate with persistence metrics. Regress SAEBench scores on transfer plus density. | Gemma Scope (Gemma-2-2B), Llama Scope (Llama-3.1-8B), SAEBench |
| Steering benchmarks (AxBench, CAA, Tan et al.) | DC gain predicts steering efficacy with incremental R² over separability (Bhattarai & Alhanai). H(f) predicts which schedules work (prefix, Bernoulli, sinusoidal). | Fit gain on a train split of concepts, predict held-out AxBench concept scores. Run schedules matched in energy. | AxBench (Concept500), CAA behaviours; Gemma-2-2B/9B, Llama-3.1-8B |
| Behavioural causal efficacy | Measured H(f) predicts behavioural change under unseen schedules (box, decaying, multisine). | Encoding-model style: fit on sinusoids, predict box and prefix responses. Report held-out R². | Pilot pipeline, float32 |
| CKA / SVCCA | Layers with similar H have high CKA (convergent). Shuffled or untrained models with matched CKA have different H (discriminant). | Layer × layer similarity of H vs CKA matrix; shuffled and untrained controls. | Standard CKA code |
| Intrinsic dimension / effective rank | Read-window closure lies near the ID peak. Effective rank of H(f) changes across the same layers. | TwoNN ID per layer vs window-closure layer across models. | Cheng et al. setup; several model sizes |
| Integration windows (word-swap, TCI) | Impulse-response decay length matches the word-swap integration window per layer (convergent across methods). | Skrill-style swaps vs kernel decay on the same prompts. | Skrill / Norman-Haignere procedure; PyTCI |
| Koopman / DMD on natural activations | DMD eigenvalues of a direction's projection along tokens match the poles of the fitted H. Spontaneous spectrum relates to response via a measurable T_eff(f) (FDT test). | Fit DMD and multitaper spectra on natural text. Fit rational H from pulses. Compare poles and test whether T_eff is flat. | Natural corpora (e.g., Pile / FineWeb samples) |
| Positive and negative controls | SSMs: recover the analytic H. Random directions, untrained models, token-shuffled inputs: generic low-pass, no direction specificity. | Same pipeline on controls; pre-registered pass/fail thresholds. | Mamba / S4 checkpoints; random-init twins |
| Nonlinearity / interaction (no existing metric; ties to AND-circuits) | IM lines (f_i ± f_j) appear only for direction pairs that patching shows interact. | Odd-odd multisine on pairs; IM power vs pairwise interaction effect from two-site patching. | Multisine design per Pintelon & Schoukens |

---

## 7. Introduction narrative (draft)

Interpretability has strong tools for asking where information is represented: linear probes, difference-of-means directions such as the refusal direction (Arditi et al., 2024), sparse autoencoders (Lieberum et al., 2024; Karvonen et al., 2025), and causal localisation by activation and attribution patching and circuit discovery (Meng et al., 2022; Conmy et al., 2023; Hanna et al., 2024; Mueller et al., 2025). It has weaker tools for asking when that information is written, how long it persists, and when downstream computation reads it. Yet transformers process language along a token axis, and much behaviour depends on timing. Harmfulness and refusal are encoded at different positions (Zhao et al., 2025). Factual recall moves information from subject tokens to the final position only in a band of layers (Geva et al., 2023). Safety alignment is concentrated in the first few output tokens (Qi et al., 2024). Features differ widely in persistence (Bhalla et al., 2025; Luo et al., 2026; Cagnetta & Acevedo, 2026).

Physics, engineering and neuroscience answer such questions with spectroscopy: drive a system with known inputs, often at known frequencies, and read its response. Linear response theory relates a system's response function to its spontaneous fluctuations (Kubo, 1966). System identification turns input-output records into transfer functions and kernels (Marmarelis & Marmarelis, 1978; Ljung, 1999; Pintelon & Schoukens, 2012). In neuroscience, white-noise and spike-triggered analyses recover neural filters (Chichilnisky, 2001; Schwartz et al., 2006). Intrinsic timescales and temporal receptive windows map processing hierarchies (Murray et al., 2014; Hasson et al., 2008; Norman-Haignere et al., 2022). Frequency tagging reads steady-state responses at a stimulus frequency and its harmonics and intermodulation products, which separates inputs and exposes their nonlinear integration (Norcia et al., 2015; Ding et al., 2016; Boremanse et al., 2013).

Pieces of this toolkit have reached machine learning, but along other axes or without feature specificity. Fourier analysis explains grokking and arithmetic in the number basis (Nanda et al., 2023; Zhou et al., 2024). Attention is a low-pass filter over tokens (Wang et al., 2022). Koopman and DMD have been applied along depth (Kim et al., 2026; Dhor & Chen, 2026). Linear-response and Green's-function analyses have mapped how generic perturbations propagate (Luick, 2024; Olivieri & Pérez Rodríguez, 2026; Brändel et al., 2026). Frequency tagging has been applied to LLMs only on the input side, with structured natural stimuli (An et al., 2025). What is missing is spectroscopy of validated feature directions: known-frequency perturbations along refusal, sentiment or SAE directions, read out at known frequencies on other directions and on behaviour.

This combination offers measurements that existing tools do not. A transfer function separates persistent from transient encoding. Sweeping injection and readout layers separates writing from reading and exposes read windows. In the linear regime, superposition allows many directions to be tagged at different frequencies and probed in one forward pass, with harmonics and intermodulation as built-in checks for nonlinearity and feature interaction. This is far cheaper than per-token patching, and it applies directly to designing time-varying steering schedules (Zhu & Zhu, 2026; Eshraghi et al., 2026). Our pilot on Llama-3.2-3B shows that the approach works: refusal and sentiment pulses propagate 1.6–3× more than random directions, with distinct spectral shapes, and the window in which request-token refusal information is read closes between layers 8 and 14.

Such a measure is only useful if it agrees with what we already trust and adds something beyond it. We therefore pre-register convergent, discriminant and predictive tests in a multitrait-multimethod design (Campbell & Fiske, 1959). Spectral read windows must agree with patching and attention-knockout localisation. Previous-token and induction heads must leave their expected lag signatures. Spectral gain must predict steering efficacy on AxBench beyond simple separability (Wu et al., 2025; Bhattarai & Alhanai, 2026). Random directions, untrained models and token-shuffled inputs must fail. We also state the limits openly: transformers are not shift-invariant, the causal mask and positional encodings imprint their own structure, linearity holds only for small perturbations, and short contexts give coarse spectra. These limits set how the measurements must be designed and when they can be trusted.

---

## 8. Gaps confirmed by this review (beyond novelty_spectral.md)
1. No LLM paper injects known-frequency signals along feature directions with lock-in readout, harmonic analysis or intermodulation analysis. The closest work is input-side tagging (An et al. 2025) and position-gated or sparse steering (Eshraghi et al. 2026; Zhu & Zhu 2026; Gao et al. 2026).
2. No token-axis Koopman/DMD of feature-direction projections. All transformer Koopman work found is along depth.
3. No fluctuation-dissipation test linking spontaneous token-axis spectra to causal responses in LMs.
4. No validation of any temporal or spectral interpretability measure against MIB, AxBench or SAEBench.
5. Intermodulation as a feature-interaction detector has no ML precedent found.

---

## References
Verification legend: [A] arXiv abstract page checked this session; [P] publisher, PubMed, proceedings or institutional page checked via search this session; [U] unverified. Venues are given only where confirmed.

1. Alain, G., Bengio, Y. (2016). Understanding intermediate layers using linear classifier probes. arXiv:1610.01644. [A]
2. Ali, A., Zimerman, I., Wolf, L. (2024). The Hidden Attention of Mamba Models. arXiv:2403.01590. [A]
3. An, J., Song, Y., Yang, R., Ding, N., Lu, L., et al. (2025). Hierarchical Frequency Tagging Probe (HFTP): A Unified Approach to Investigate Syntactic Structure Representations in Large Language Models and the Human Brain. arXiv:2510.13255. NeurIPS 2025 per search listing, not confirmed on arXiv. [A]
4. Ansuini, A., Laio, A., Macke, J. H., Zoccolan, D. (2019). Intrinsic dimension of data representations in deep neural networks. NeurIPS 2019. arXiv:1905.12784. [A]
5. Arditi, A., Obeso, O., Syed, A., Paleka, D., Panickssery, N., Gurnee, W., Nanda, N. (2024). Refusal in Language Models Is Mediated by a Single Direction. arXiv:2406.11717. Venue not confirmed. [A]
6. Aswani, N. S., Jabari, S. E., Shafique, M. (2024). Representing Neural Network Layers as Linear Operations via Koopman Operator Theory. arXiv:2409.01308. [A]
7. Baker, G., Wang, G., Hoogland, J., Murfet, D. (2025). Structural Inference: Interpreting Small Language Models with Susceptibilities. arXiv:2504.18274. [A]
8. Barbero, F., Vitvitskyi, A., Perivolaropoulos, C., Pascanu, R., Veličković, P. (2024). Round and Round We Go! What makes Rotary Positional Encodings useful? arXiv:2410.06205. [A]
9. Belrose, N., Ostrovsky, I., McKinney, L., et al. (2023). Eliciting Latent Predictions from Transformers with the Tuned Lens. arXiv:2303.08112. [A]
10. Bhalla, U., Oesterling, A., Verdun, C. M., Lakkaraju, H., Calmon, F. P. (2025). Temporal Sparse Autoencoders: Leveraging the Sequential Nature of Language for Interpretability. ICLR 2026 (Oral). arXiv:2511.05541. [A]
11. Bhattamishra, S., Patel, A., Kanade, V., Blunsom, P. (2022). Simplicity Bias in Transformers and their Ability to Learn Sparse Boolean Functions. ACL 2023. arXiv:2211.12316. [A]
12. Bhattarai, P., Alhanai, T. (2026). Signatures of Steerability in Activation Space of Language Models. arXiv:2609.14151. [A]
13. Borji, A., Lin, S. (2019). White Noise Analysis of Neural Networks. arXiv:1912.12106. ICLR 2020 poster page seen in search. [A]
14. Boremanse, A., Norcia, A. M., Rossion, B. (2013). An objective signature for visual binding of face parts in the human brain. Journal of Vision 13(11):6. doi:10.1167/13.11.6. [P]
15. Brändel, M., Köhler, S., Rheinbach, O. (2026). How Token Influence Decays with Distance: A Green-Function View of Trained Language Models. arXiv:2606.29139. [A]
16. Brunton, S. L., Budišić, M., Kaiser, E., Kutz, J. N. (2022). Modern Koopman Theory for Dynamical Systems. SIAM Review 64(2):229–340. arXiv:2102.12086. [P][A]
17. Cagnetta, F., Acevedo, S. (2026). Deep Latents, Long Memory: Latent persistence explains temporal correlations in transformer activations. arXiv:2611.18089. [A]
18. Campbell, D. T., Fiske, D. W. (1959). Convergent and discriminant validation by the multitrait-multimethod matrix. Psychological Bulletin 56(2):81–105. [P]
19. Cheng, E., Doimo, D., Kervadec, C., Macocco, I., Yu, J., Laio, A., Baroni, M. (2024). Emergence of a High-Dimensional Abstraction Phase in Language Transformers. ICLR 2025. arXiv:2405.15471. [A]
20. Chichilnisky, E. J. (2001). A simple white noise analysis of neuronal light responses. Network: Computation in Neural Systems 12(2):199–213. [P]
21. Chien, H.-Y. S., Zhang, J., Honey, C. J. (2020). Mapping the Timescale Organization of Neural Language Models. ICLR 2021. arXiv:2012.06717. [A]
22. Conmy, A., Mavor-Parker, A. N., Lynch, A., Heimersheim, S., Garriga-Alonso, A. (2023). Towards Automated Circuit Discovery for Mechanistic Interpretability. NeurIPS 2023. arXiv:2304.14997. [A]
23. Cunningham, H., Ewart, A., Riggs, L., Huben, R., Sharkey, L. (2023). Sparse Autoencoders Find Highly Interpretable Features in Language Models. arXiv:2309.08600. [A]
24. Dhor, A., Chen, P.-Y. (2026). Intrinsic Structure: Spectral Identifiability for Mechanistic Interpretability. arXiv:2608.10172. [A]
25. Ding, N., Melloni, L., Zhang, H., Tian, X., Poeppel, D. (2016). Cortical tracking of hierarchical linguistic structures in connected speech. Nature Neuroscience 19(1):158–164. doi:10.1038/nn.4186. [P]
26. Dogra, A. S., Redman, W. T. (2020). Optimizing Neural Networks via Koopman Operator Theory. NeurIPS 2020. arXiv:2006.02361. [A]
27. Dong, Y., Cordonnier, J.-B., Loukas, A. (2021). Attention is Not All You Need: Pure Attention Loses Rank Doubly Exponentially with Depth. arXiv:2103.03404. [A]
28. Elhage, N., et al. (2021). A Mathematical Framework for Transformer Circuits. transformer-circuits.pub/2021/framework. [P]
29. Engels, J., Michaud, E. J., Liao, I., Gurnee, W., Tegmark, M. (2024). Not All Language Model Features Are One-Dimensionally Linear. ICLR 2025. arXiv:2405.14860. [A]
30. Eshraghi, N., Gondara, L., Huang, Y., et al. (2026). A Coin Flip Per Token: Bernoulli Sparse Steering of Large Language Models. arXiv:2607.05615. [A]
31. Farnik, L., Lawson, T., Houghton, C., Aitchison, L. (2025). Jacobian Sparse Autoencoders: Sparsify Computations, Not Just Activations. arXiv:2502.18147. [A]
32. Fernando, J., Guitchounts, G. (2025). Transformer Dynamics: A neuroscientific approach to interpretability of large language models. arXiv:2502.12131. [A]
33. Ferrando, J., Voita, E. (2024). Information Flow Routes: Automatically Interpreting Language Models at Scale. arXiv:2403.00824. [A]
34. Finlayson, M., Pernice, F., Todd, E., et al. (2026). Language Model Activations Inhabit Privileged Error-Correcting Basins. arXiv:2610.04183. [A]
35. Frank, S. L., Yang, J. (2018). Lexical representation explains cortical entrainment during speech comprehension. PLoS ONE 13(5):e0197304. [P]
36. Gao, L., Zhang, J., Liu, W., et al. (2026). The Cylindrical Representation Hypothesis for Language Model Steering. ICML 2026. arXiv:2605.01844. [A]
37. Garrido, Q., Balestriero, R., Najman, L., LeCun, Y. (2022). RankMe: Assessing the downstream performance of pretrained self-supervised representations by their rank. ICML 2023. arXiv:2210.02885. [A]
38. Geiger, A., Wu, Z., Potts, C., Icard, T., Goodman, N. D. (2023). Finding Alignments Between Interpretable Causal Variables and Distributed Neural Representations. arXiv:2303.02536. [A]
39. Geshkovski, B., Letrouit, C., Polyanskiy, Y., Rigollet, P. (2023). A mathematical perspective on Transformers. Bull. Amer. Math. Soc. 62 (2025), 427–479. arXiv:2312.10794. [A]
40. Geva, M., Bastings, J., Filippova, K., Globerson, A. (2023). Dissecting Recall of Factual Associations in Auto-Regressive Language Models. EMNLP 2023. arXiv:2304.14767. [A]
41. Golden, J. R. (2025). Equivalent Linear Mappings of Large Language Models (first titled "Large Language Models are Locally Linear Mappings"). TMLR (10/2025). arXiv:2505.24293. [A]
42. Goldowsky-Dill, N., MacLeod, C., Sato, L., Arora, A. (2023). Localizing Model Behavior with Path Patching. arXiv:2304.05969. [A]
43. Gordon, N., Koenig-Robert, R., Tsuchiya, N., van Boxtel, J. J. A., Hohwy, J. (2017). Neural markers of predictive coding under perceptual uncertainty revealed with Hierarchical Frequency Tagging. eLife 6:e22749. [P]
44. Gould, R., Ong, E., Ogden, G., Conmy, A. (2023). Successor Heads: Recurring, Interpretable Attention Heads In The Wild. arXiv:2312.09230. [A]
45. Gu, A., Goel, K., Ré, C. (2021). Efficiently Modeling Long Sequences with Structured State Spaces. ICLR 2022. arXiv:2111.00396. [A]
46. Gu, X., Pang, T., Du, C., et al. (2024). When Attention Sink Emerges in Language Models: An Empirical View. ICLR 2025. arXiv:2410.10781. [A]
47. Gurnee, W., Nanda, N., Pauly, M., Harvey, K., Troitskii, D., Bertsimas, D. (2023). Finding Neurons in a Haystack: Case Studies with Sparse Probing. arXiv:2305.01610. [A]
48. Gurnee, W., Tegmark, M. (2023). Language Models Represent Space and Time. arXiv:2310.02207. [A]
49. Hahn, M., Rofin, M. (2024). Why are Sensitive Functions Hard for Transformers? ACL 2024. arXiv:2402.09963. [A]
50. Hanna, M., Pezzelle, S., Belinkov, Y. (2024). Have Faith in Faithfulness: Going Beyond Circuit Overlap When Finding Model Mechanisms. COLM 2024. arXiv:2403.17806. [A]
51. Hasson, U., Yang, E., Vallines, I., Heeger, D. J., Rubin, N. (2008). A hierarchy of temporal receptive windows in human cortex. J. Neurosci. 28(10):2539–2550. [P]
52. Haviv, A., Ram, O., Press, O., Izsak, P., Levy, O. (2022). Transformer Language Models without Positional Encodings Still Learn Positional Information. Findings of EMNLP 2022. arXiv:2203.16634. [A]
53. He, Z., Shu, W., Ge, X., et al. (2024). Llama Scope: Extracting Millions of Features from Llama-3.1-8B with Sparse Autoencoders. arXiv:2410.20526. [A]
54. He, Z., Yang, M., Feng, M., et al. (2023). Fourier Transformer: Fast Long Range Modeling by Removing Sequence Redundancy with FFT Operator. Findings of ACL 2023. arXiv:2305.15099. [A]
55. Heimersheim, S., Nanda, N. (2024). How to use and interpret activation patching. arXiv:2404.15255. [A]
56. Hewitt, J., Liang, P. (2019). Designing and Interpreting Probes with Control Tasks. EMNLP 2019. arXiv:1909.03368. [A]
57. Hua, E., Jiang, C., Lv, X., et al. (2024). Fourier Position Embedding: Enhancing Attention's Periodic Extension for Length Generalization. ICML 2025. arXiv:2412.17739. [A]
58. Huang, J., Wu, Z., Potts, C., Geva, M., Geiger, A. (2024). RAVEL: Evaluating Interpretability Methods on Disentangling Language Model Representations. ACL 2024. arXiv:2402.17700. [A]
59. Im, S., Li, S. (2025). A Unified Understanding and Evaluation of Steering Methods. arXiv:2502.02716. [A]
60. Jacovi, A., Goldberg, Y. (2020). Towards Faithfully Interpretable NLP Systems: How should we define and evaluate faithfulness? ACL 2020. arXiv:2004.03685. [A]
61. Jonas, E., Kording, K. P. (2017). Could a Neuroscientist Understand a Microprocessor? PLoS Comput. Biol. 13(1):e1005268. [P]
62. Kantamneni, S., Tegmark, M. (2025). Language Models Use Trigonometry to Do Addition. arXiv:2502.00873. [A]
63. Karvonen, A., Rager, C., Lin, J., et al. (2025). SAEBench: A Comprehensive Benchmark for Sparse Autoencoders in Language Model Interpretability. ICML 2025. arXiv:2503.09532. [A]
64. Kayal, S., Dashti, A. (2026). Decoding Transformer Dynamics via Koopman Subspaces. Accepted to EACL 2027 Findings (per arXiv comment). arXiv:2611.29113. [A]
65. Keshishian, M., Norman-Haignere, S., Mesgarani, N. (2021). Understanding Adaptive, Multiscale Temporal Integration In Deep Speech Recognition Systems. NeurIPS 2021. [P]
66. Khajehabdollahi, S., Zeraati, R., Giannakakis, E., Schäfer, T. J., Martius, G., Levina, A. (2023). Emergent mechanisms for long timescales depend on training curriculum and affect performance in memory tasks. ICLR 2024. arXiv:2309.12927. [A]
67. Kim, B. J., Taniguchi, S., Kawano, M., Iwasawa, Y., Matsuo, Y. (2026). Residual Koopman Spectral Profiling for Predicting and Preventing Transformer Training Instability. arXiv:2602.22988. [A]
68. Koopman, B. O. (1931). Hamiltonian Systems and Transformations in Hilbert Space. PNAS 17(5):315–318. [P]
69. Kornblith, S., Norouzi, M., Lee, H., Hinton, G. (2019). Similarity of Neural Network Representations Revisited. ICML 2019. arXiv:1905.00414. [A]
70. Kramár, J., Lieberum, T., Shah, R., Nanda, N. (2024). AtP*: An efficient and scalable method for localizing LLM behaviour to components. arXiv:2403.00745. [A]
71. Kubo, R. (1966). The fluctuation-dissipation theorem. Rep. Prog. Phys. 29(1):255–284. [P]
72. Lee-Thorp, J., Ainslie, J., Eckstein, I., Ontañón, S. (2021). FNet: Mixing Tokens with Fourier Transforms. NAACL 2022. arXiv:2105.03824. [A]
73. Lerner, Y., Honey, C. J., Silbert, L. J., Hasson, U. (2011). Topographic mapping of a hierarchy of temporal receptive windows using a narrated story. J. Neurosci. 31(8):2906–2915. [P]
74. Li, K., Patel, O., Viégas, F., Pfister, H., Wattenberg, M. (2023). Inference-Time Intervention: Eliciting Truthful Answers from a Language Model. NeurIPS 2023. arXiv:2306.03341. [A]
75. Lieberum, T., Rajamanoharan, S., Conmy, A., et al. (2024). Gemma Scope: Open Sparse Autoencoders Everywhere All At Once on Gemma 2. arXiv:2408.05147. [A]
76. Liu, N. F., Lin, K., Hewitt, J., et al. (2023). Lost in the Middle: How Language Models Use Long Contexts. TACL. arXiv:2307.03172. [A]
77. Liu, X., Yan, H., Zhang, S., An, C., Qiu, X., Lin, D. (2023). Scaling Laws of RoPE-based Extrapolation. ICLR 2024. arXiv:2310.05209. [A]
78. Ljung, L. (1999). System Identification: Theory for the User, 2nd ed. Prentice Hall PTR. [P]
79. Lu, H., Zhou, Y., Liu, S., Wang, Z., Mahoney, M. W., Yang, Y. (2024). AlphaPruning: Using Heavy-Tailed Self Regularization Theory for Improved Layer-wise Pruning of Large Language Models. NeurIPS 2024. arXiv:2410.10912. [A]
80. Lubana, E. S., Rager, C., Hindupur, S. S. R., et al. (2025). Priors in Time: Missing Inductive Biases for Language Model Interpretability. arXiv:2511.01836. arXiv comment says "Preprint"; ICLR 2026 per novelty_spectral.md, not re-confirmed. [A]
81. Luick, N. (2024). Universal Response and Emergence of Induction in LLMs. arXiv:2411.07071. [A]
82. Luo, H., Espinosa Zarlenga, M., Jamnik, M. (2026). Persistent Sparse Autoencoders: Learning Feature-Specific Timescales in Language Model Representations. arXiv:2607.17117. [A]
83. Luo, W., Li, Y., Urtasun, R., Zemel, R. (2017). Understanding the Effective Receptive Field in Deep Convolutional Neural Networks. arXiv:1701.04128. [A] (background for integration windows; not cited in text)
84. Maheswaranathan, N., Williams, A., Golub, M. D., Ganguli, S., Sussillo, D. (2019). Reverse engineering recurrent networks for sentiment classification reveals line attractor dynamics. NeurIPS 2019. arXiv:1906.10720. [A]
85. Manojlović, I., Fonoberova, M., Mohr, R., et al. (2020). Applications of Koopman Mode Analysis to Neural Networks. arXiv:2006.11765. [A]
86. Marks, S., Tegmark, M. (2023). The Geometry of Truth: Emergent Linear Structure in Large Language Model Representations of True/False Datasets. COLM 2024. arXiv:2310.06824. [A]
87. Marmarelis, P. Z., Marmarelis, V. Z. (1978). Analysis of Physiological Systems: The White-Noise Approach. Plenum Press. doi:10.1007/978-1-4613-3970-0. [P]
88. Martin, C. H., Mahoney, M. W. (2018). Implicit Self-Regularization in Deep Neural Networks: Evidence from Random Matrix Theory and Implications for Learning. arXiv:1810.01075. [A]
89. Martin, C. H., Peng, T., Mahoney, M. W. (2020). Predicting trends in the quality of state-of-the-art neural networks without access to training or testing data. arXiv:2002.06716 ("To appear in Nature Communications" per comment). [A]
90. Men, X., Xu, M., Wang, B., et al. (2024). Base of RoPE Bounds Context Length. arXiv:2405.14591. [A]
91. Meng, K., Bau, D., Andonian, A., Belinkov, Y. (2022). Locating and Editing Factual Associations in GPT. NeurIPS 2022. arXiv:2202.05262. [A]
92. Mueller, A., Geiger, A., Wiegreffe, S., et al. (2025). MIB: A Mechanistic Interpretability Benchmark. ICML 2025. arXiv:2504.13151. [A]
93. Murray, J. D., Bernacchia, A., Freedman, D. J., Romo, R., Wallis, J. D., et al. (2014). A hierarchy of intrinsic timescales across primate cortex. Nature Neuroscience 17(12):1661–1663. doi:10.1038/nn.3862. [P]
94. Naiman, I., Azencot, O. (2021). An Operator Theoretic Approach for Analyzing Sequence Neural Networks. AAAI 2023. arXiv:2102.07824. [A]
95. Nanda, N., Chan, L., Lieberum, T., Smith, J., Steinhardt, J. (2023). Progress measures for grokking via mechanistic interpretability. arXiv:2301.05217. [A]
96. Naselaris, T., Kay, K. N., Nishimoto, S., Gallant, J. L. (2011). Encoding and decoding in fMRI. NeuroImage 56(2):400–410. [P]
97. Noci, L., Anagnostidis, S., Biggio, L., Orvieto, A., Singh, S. P., Lucchi, A. (2022). Signal Propagation in Transformers: Theoretical Perspectives and the Role of Rank Collapse. arXiv:2206.03126. [A]
98. Norcia, A. M., Appelbaum, L. G., Ales, J. M., Cottereau, B. R., Rossion, B. (2015). The steady-state visual evoked potential in vision research: A review. Journal of Vision 15(6):4. [P]
99. Norman-Haignere, S. V., Long, L. K., Devinsky, O., et al. (2022). Multiscale temporal integration organizes hierarchical computation in human auditory cortex. Nature Human Behaviour 6(3):455–469. [P]
100. nostalgebraist (2020). interpreting GPT: the logit lens. LessWrong. [P]
101. Olivieri, D. N., Pérez Rodríguez, A. F. (2026). Transformer Field Theory: A Response-Theoretic Approach to Mechanistic Interpretability. arXiv:2605.25225. [A]
102. Olsson, C., Elhage, N., Nanda, N., et al. (2022). In-context Learning and Induction Heads. arXiv:2209.11895. [A]
103. Panickssery, N., Gabrieli, N., Schulz, J., Tong, M., Hubinger, E., Turner, A. M. (2023). Steering Llama 2 via Contrastive Activation Addition. arXiv:2312.06681. [A]
104. Park, K., Choe, Y. J., Veitch, V. (2023). The Linear Representation Hypothesis and the Geometry of Large Language Models. ICML 2024. arXiv:2311.03658. [A]
105. Park, N., Kim, S. (2022). How Do Vision Transformers Work? ICLR 2022. arXiv:2202.06709. [A]
106. Parnichkun, R. N., Massaroli, S., Moro, A., et al. (2024). State-Free Inference of State-Space Models: The Transfer Function Approach. arXiv:2405.06147. [A]
107. Pintelon, R., Schoukens, J. (2012). System Identification: A Frequency Domain Approach, 2nd ed. Wiley-IEEE Press. [P]
108. Poli, M., Massaroli, S., Nguyen, E., et al. (2023). Hyena Hierarchy: Towards Larger Convolutional Language Models. arXiv:2302.10866. [A]
109. Qi, X., Panda, A., Lyu, K., et al. (2024). Safety Alignment Should Be Made More Than Just a Few Tokens Deep. arXiv:2406.05946. [A]
110. Raghu, M., Gilmer, J., Yosinski, J., Sohl-Dickstein, J. (2017). SVCCA: Singular Vector Canonical Correlation Analysis for Deep Learning Dynamics and Interpretability. NIPS 2017. arXiv:1706.05806. [A]
111. Rahaman, N., Baratin, A., Arpit, D., et al. (2018). On the Spectral Bias of Neural Networks. ICML 2019. arXiv:1806.08734. [A]
112. Roy, O., Vetterli, M. (2007). The effective rank: A measure of effective dimensionality. EUSIPCO 2007, pp. 606–610. [P]
113. Schmid, P. J. (2010). Dynamic mode decomposition of numerical and experimental data. J. Fluid Mech. 656:5–28. [P]
114. Schreiber, T., Schmitz, A. (1996). Improved surrogate data for nonlinearity tests. Phys. Rev. Lett. 77:635. arXiv:chao-dyn/9909041. [P]
115. Schrimpf, M., Blank, I. A., Tuckute, G., et al. (2021). The neural architecture of language: Integrative modeling converges on predictive processing. PNAS 118(45):e2105646118. [P]
116. Schwartz, O., Pillow, J. W., Rust, N. C., Simoncelli, E. P. (2006). Spike-triggered neural characterization. Journal of Vision 6(4):484–507. [P]
117. Scofield, J. H. (1994). Frequency-domain description of a lock-in amplifier. Am. J. Phys. 62(2):129–133. [P]
118. Shi, H., Gao, J., Xu, H., et al. (2022). Revisiting Over-smoothing in BERT from the Perspective of Graph. ICLR 2022. arXiv:2202.08625. [A]
119. Skrill, D., Norman-Haignere, S. (2023). Large language models transition from integrating across position-yoked, exponential windows to structure-yoked, power-law windows. NeurIPS 2023. arXiv ID not found. [P]
120. Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., Liu, Y. (2021). RoFormer: Enhanced Transformer with Rotary Position Embedding. arXiv:2104.09864. [A]
121. Sun, M., Chen, X., Kolter, J. Z., Liu, Z. (2024). Massive Activations in Large Language Models. COLM 2024. arXiv:2402.17762. [A]
122. Sussillo, D., Barak, O. (2013). Opening the black box: low-dimensional dynamics in high-dimensional recurrent neural networks. Neural Computation 25(3):626–649. [P]
123. Syed, A., Rager, C., Conmy, A. (2023). Attribution Patching Outperforms Automated Circuit Discovery. NeurIPS 2023 ATTRIB Workshop. arXiv:2310.10348. [A]
124. Taimeskhanov, M., Garreau, D. (2026). Activation Steering and the Dynamics of Language Model Sampling. arXiv:2612.15310. [A]
125. Taimeskhanov, M., Vaiter, S., Garreau, D. (2026). Towards Understanding Steering Strength. ICML 2026. arXiv:2602.02712. [A]
126. Tamkin, A., Jurafsky, D., Goodman, N. (2020). Language Through a Prism: A Spectral Approach for Multiscale Language Representations. NeurIPS 2020. arXiv:2011.04823. [A]
127. Tan, D., Chanin, D., Lynch, A., et al. (2024). Analyzing the Generalization and Reliability of Steering Vectors. arXiv:2407.12404. [A]
128. Thomson, D. J. (1982). Spectrum estimation and harmonic analysis. Proc. IEEE 70:1055–1096. [P]
129. Turner, A. M., Thiergart, L., Leech, G., et al. (2023). Steering Language Models With Activation Engineering. arXiv:2308.10248. [A]
130. Valeriani, L., Doimo, D., Cuturello, F., Laio, A., Ansuini, A., Cazzaniga, A. (2023). The geometry of hidden representations of large transformer models. arXiv:2302.00294. [A]
131. Vig, J., Gehrmann, S., Belinkov, Y., et al. (2020). Causal Mediation Analysis for Interpreting Neural NLP: The Case of Gender Bias. arXiv:2004.12265. [A]
132. Wang, K., Variengien, A., Conmy, A., Shlegeris, B., Steinhardt, J. (2022). Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small. arXiv:2211.00593. [A]
133. Wang, P., Zheng, W., Chen, T., Wang, Z. (2022). Anti-Oversmoothing in Deep Vision Transformers via the Fourier Domain Analysis: From Theory to Practice. ICLR 2022. arXiv:2203.05962. [A]
134. Wu, X., Ajorlou, A., Wang, Y., Jegelka, S., Jadbabaie, A. (2024). On the Role of Attention Masks and LayerNorm in Transformers. NeurIPS 2024. arXiv:2405.18781. [A]
135. Wu, Z., Arora, A., Geiger, A., et al. (2025). AxBench: Steering LLMs? Even Simple Baselines Outperform Sparse Autoencoders. arXiv:2501.17148. [A]
136. Xiang, S. (2026). A Conditional No-Hair Theorem for Transformers: How Language Models Forget Their Prompt. arXiv:2610.24133. [A]
137. Xiao, G., Tian, Y., Chen, B., Han, S., Lewis, M. (2023). Efficient Streaming Language Models with Attention Sinks. ICLR 2024. arXiv:2309.17453. [A]
138. Xu, Z.-Q. J., Zhang, Y., Luo, T., Xiao, Y., Ma, Z. (2019). Frequency Principle: Fourier Analysis Sheds Light on Deep Neural Networks. Commun. Comput. Phys. (per arXiv comment). arXiv:1901.06523. [A]
139. Yaida, S. (2018). Fluctuation-dissipation relations for stochastic gradient descent. ICLR 2019. arXiv:1810.00004. [A]
140. Yang, Z., Bao, C., Bin, Y., Yang, X. I. A., Chen, S. (2026). Turbulence-like 5/3 spectral scaling in contextual representations of language as a complex system. arXiv:2604.05536. [A]
141. Zhang, F., Nanda, N. (2023). Towards Best Practices of Activation Patching in Language Models: Metrics and Methods. ICLR 2024. arXiv:2309.16042. [A]
142. Zhao, J., Huang, J., Wu, Z., Bau, D., Shi, W. (2025). LLMs Encode Harmfulness and Refusal Separately. arXiv:2507.11878. [A]
143. Zheng, Z., Wang, Y., Huang, Y., et al. (2024). Attention Heads of Large Language Models: A Survey. arXiv:2409.03752. [A]
144. Zhong, Z., Liu, Z., Tegmark, M., Andreas, J. (2023). The Clock and the Pizza: Two Stories in Mechanistic Explanation of Neural Networks. NeurIPS 2023. arXiv:2306.17844. [A]
145. Zhou, T., Fu, D., Sharan, V., Jia, R. (2024). Pre-trained Large Language Models Use Fourier Features to Compute Addition. arXiv:2406.03445. [A]
146. Zhu, X., Zhu, Z. (2026). One Token Can Be Enough: Bridging Prompting and Activation Steering with Prefix Steering. arXiv:2610.04967. [A]
147. Zou, A., Phan, L., Chen, S., et al. (2023). Representation Engineering: A Top-Down Approach to AI Transparency. arXiv:2310.01405. [A]

Unverified or not cited: the WeightWatcher tool itself (named via Martin et al.); the "effective temperature" use of FDT violations in active and biological matter (mentioned in §3.2 as a general idea; no specific citation verified); Bricken et al. 2023 "Towards Monosemanticity" (not cited); a 2025 Nature Neuroscience follow-up on absolute-time integration in auditory cortex, seen only in search snippets [U]; COSMIC (arXiv:2506.00085), listed as unverified in novelty_spectral.md [U].
