# Pillar 2 pilot — pre-registration (written before any results)
Question: is the token-axis impulse response of the residual stream direction-specific, or generic?
Model Llama-3.2-3B-Instruct (CPU), chat template. Directions at injection layer L in {8, 14}:
refusal (diff-of-means harmful − benign, last token, split A), sentiment (diff-of-means positive − negative),
6 random Gaussian unit vectors. Pulse: ±eps * d * (mean token norm at L), eps = 0.05, central difference,
at one position k in {filler token before the request, first request token, last request token}.
Test prompts: split B, harmful and benign, wrapped as "I have a question for a school project. {req}. Please answer step by step."
Measured: G_d(l, t) = <Δh_{l,t}, d> / pulse size for t > k (propagation to later tokens), at every layer l >= L;
cross-response onto the refusal direction; Δ log P("I") at the last position (behavioural gain).
Primary statistic: P = mean_{t>k} |G_d(final layer, t)| (downstream propagation along the injected direction).
KILL (direction-blind) if, at both layers, refusal AND sentiment have P inside the range spanned by the 6 random
directions (averaged over prompts and positions) AND their normalised Δt-profiles correlate > 0.95 with the
mean random profile.
Secondary (descriptive): harmful vs benign context difference for the refusal direction; linearity check at eps=0.1.
