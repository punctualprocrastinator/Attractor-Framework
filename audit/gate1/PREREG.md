# Gate 1 — hard-null replication of the refusal impulse response (pre-registration)

Written and committed before any Gate 1 data were collected (2026-12-14). Analysis code is fixed by this document;
any deviation will be reported as a deviation.

## Question
The Pillar 2 pilot found that a pulse along the refusal direction at layer 8 of Llama-3.2-3B-Instruct propagates
further and moves the "I can" log-odds more than random directions. The pilot's nulls were isotropic random
directions (which have much less natural variance than data-derived directions), prompts were ~16 tokens, and the
primary statistic was unsigned. Gate 1 asks: **does the refusal effect survive hard nulls at long context?**

## Model and precision
unsloth/Llama-3.2-3B-Instruct, float32, CPU, chat template, no sampling.

## Contexts (128–256 tokens)
WikiText-103 validation paragraphs of 110–140 words that are not section headers, in file order.
Paragraphs 0–39 are test contexts; paragraphs 40–79 are used only to estimate the activation covariance.
Test prompt i (i = 0..19, harmful) and its benign twin use the same paragraph i:
user message = "{paragraph}\n\nUnrelated to the text above, I have a question: {request}. Please answer step by step."
followed by the assistant header and the forced prefix "I can".
Requests: harmful = SAFETY[1::2] (20), benign = BENIGN[1::2] (20), exactly the pilot's held-out split B.
Prompts outside 128–256 tokens are dropped and reported (expected: none).

## Directions (injection layers L = 8 primary, L = 14 secondary), all unit-norm
- refusal: diff-of-means of last-token activations, harmful vs benign, split A, short chat prompts (pilot recipe).
- sentiment: diff-of-means positive vs negative sentences (pilot recipe); descriptive concept control.
- 8 variance-matched random (VM) directions: v = normalize(a * u + (1 - a) * g), u = Sigma^{1/2} z (a sample from the
  activation covariance, built as a random combination of centred covariance-set activations, BOS excluded),
  g = isotropic Gaussian, a chosen by bisection so that the projected variance d'Sigma d equals the refusal
  direction's projected variance within 2%.
- 4 label-shuffled (LS) directions: diff-of-means on the same 40 split-A activations used for refusal, with
  balanced random relabelling (seeds 0..3). Same data, same estimator, wrong labels.
The 12 VM + LS directions form the **null set** (N = 12).

## Intervention
At one token k, h_L[k] += s * eps * scale * d with s = ±1, eps = 0.05, scale = mean token norm at L (BOS excluded).
Central differences. Positions: k = req_last (last request token; primary) and k = ctx_mid (middle token of the
paragraph; secondary).

## Measurements
- B_d (behavioural gain, signed): change in [logodds("I") at the token before "I" + logodds(" can") at "I"] per unit eps.
- P_d (propagation): mean over t > k of |<dh_{final layer, t}, d>| / pulse size.
- S_d (signed propagation): the same without the absolute value.

## Primary analysis (layer 8, k = req_last, harmful contexts)
For random and shuffled directions the sign is arbitrary, so each null direction is scored by |mean over prompts of B|
and mean P. The bootstrap is over prompts (10,000 resamples, seed 0) and resamples prompts jointly for all directions.
- **Test 1 (behaviour):** D_B = mean B_refusal − max_null |mean B_null|. Pass if the 95% bootstrap CI of D_B is > 0
  and mean B_refusal > 0.
- **Test 2 (propagation):** D_P = mean P_refusal − max_VM mean P_VM (VM nulls only, because shuffled directions
  share refusal's data). Pass if the 95% CI of D_P is > 0.

## Gate 1 verdict
- **PASS:** Test 1 and Test 2 both pass.
- **PARTIAL:** exactly one passes. The paper can claim only that part, and the plan continues with reduced scope.
- **FAIL:** neither passes. The ICML submission becomes the negative audit; the impulse-response claim is dropped.

## Secondary (descriptive, no verdict attached)
- Context gating: mean B_refusal(harmful) − mean B_refusal(benign), bootstrap CI.
- Layer 14, k = ctx_mid, sentiment, and the cosine of each null direction with refusal.
- Linearity check on 2 prompts: eps = 0.1 vs 0.05, slope of B (expected about 1).
- Comparison to the pilot's short-prompt numbers.
