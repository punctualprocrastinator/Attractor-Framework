# Pillar 2 pilot — token-axis impulse responses (Llama-3.2-3B-Instruct, CPU, float32)
Pre-registration: PREREG.md (written before results). Scripts: impulse.py, analyze.py, fig.py.
Data: f32_eps05.json (40 held-out prompts, 20 harmful / 20 benign, ~57 tokens with chat template), f32_eps10.json (linearity).
Directions (from a separate split): refusal = diff-of-means (held-out accuracy 100%; adding it at all positions raises
P("I…") on benign prompts from 5e-7 to 0.996), sentiment = diff-of-means positive − negative, 6 random unit vectors.
Pulse: ±0.05 × mean token norm along the direction at one token, central difference.

Validity: linear regime confirmed — doubling the pulse gives identical normalised responses (corr 1.000, slope 1.00)
for every direction class. An earlier bf16 run was dominated by rounding noise (random floor 0.012 vs 0.003 in float32);
it is superseded.

Pre-registered verdict: ALIVE (direction-specific propagation at both injection layers).
- Spread to later tokens (final layer, mean |response| / pulse): layer 8 — refusal 0.0091, sentiment 0.0055, random
  0.0032–0.0036; layer 14 — refusal 0.0070, sentiment 0.0094, random 0.0039–0.0049. From the last request token at
  layer 8 the refusal pulse spreads 3× more than random (0.0183 vs 0.0061).
- Shape: at layer 8 the Δt-profiles differ from random (corr 0.84 refusal, 0.32 sentiment); at layer 14 they are the
  same shape as random (corr 0.99) and differ only in amplitude.
- Spectrum (crude, 16-token window, layer 8): the refusal response is low-pass (power at 0–0.06 cycles/token, i.e. a
  slow, persistent offset on later tokens); the sentiment response is band-pass (peak ≈0.19 cycles/token); random is flat.
- Behaviour: a refusal pulse at layer 8 on the last request token changes refusal log-odds by +4.2 per unit pulse in
  harmful contexts vs +0.6 in benign ones (random directions ≤ 0.3). At layer 14 the same single-token pulses have no
  effect (≤ 0.2): the window in which request-token refusal information is read by later positions closes between
  layers 8 and 14.
- Stability: responses are small (≈1–2% of the pulse reaches later tokens) and do not grow along the sequence; there is
  no sign of attractor-like amplification of a single-token pulse in the linear regime.

Caveats: one model; short prompts (Δt ≤ ~20 tokens, so the spectra are crude); 40 prompts; linear regime only; directions
from diff-of-means; refusal readout = teacher-forced log-odds of "I" then " can".
Novelty (novelty_spectral.md): closest prior work is "Transformer Field Theory" (arXiv:2605.25225; random/gradient
directions, GPT-2, no Fourier, no feature directions) and Luick 2024; the feature-direction frequency responses and the
layer-8→14 read-window finding have no direct precedent found. Citations should still be verified.
