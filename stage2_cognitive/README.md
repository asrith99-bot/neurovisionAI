# Stage 2 — Cognitive AI (placeholder — build AFTER Stage 1 validates)

## Tests (web-based, per plan Phase 5)
1. **Memory:** show N words/objects → delayed recognition. `memory = correct/total`
2. **Attention:** press on '7'. Log correct / incorrect / reaction times (mean, std, misses).
3. **Recall:** reproduce info after delay. Score + error types.

## Feature vector (per assessment — do NOT collapse to one number)
```
[memory_acc, attention_acc, attention_rt_mean, attention_rt_std,
 false_alarms, misses, recall_acc, recall_errors, ...]
```

## Encoder (Phase 6)
`features -> MLP/Transformer encoder -> cognitive embedding [d=64..256]`
Save embeddings to `.npz` for Stage 3 fusion. Evaluate: embedding stability
(test-retest) + unimodal predictive power (logistic probe, like Stage 1 demo).

## Build checklist
- [ ] Test UI wireframes (React, but logic can prototype in plain JS first)
- [ ] Timing precision: use `performance.now()`, store ms
- [ ] Feature extractor `features.py` + encoder `encoder.py`
- [ ] Normative sanity: embeddings separate plausible groups on pilot data
