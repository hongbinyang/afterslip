# Seed registry

A reset seed fixes the random scene of an episode (where the can starts). Each purpose has its own range, and the ranges never overlap, so development work never touches the episodes used to judge results. The ranges are defined in `afterslip/seeds.py`; `tests/unit/test_seeds.py` checks they are disjoint.

| Range | Purpose | Rule |
|---|---|---|
| 0–999 | Fixtures: tests, trial runs, debugging | Free to use |
| 100000–100199 | M0 nominal validation ([protocol](m0-evaluation-protocol.md)); from M1 also the validation seeds for fine-tuned checkpoints (1.7, decided 2026-12-09), so both policies meet the same scenes | Only protocol evaluations; trial runs of the evaluation harness use fixture seeds instead |
| 200000–200199 | Final test (M3) | Reserved: never used before M3 |
| 300000–399999 | Initial seeds of RL fine-tuning environments (pilot 0.7, M1 onwards) | Training only; never used for evaluation. A run with N parallel environments seeds them once, at start, with `seed`, `seed + 1`, …, `seed + N − 1` (upstream ReinFlow). Later resets pass no seed (checked in upstream's `reset_env_all`), so each environment draws its later scenes from the NumPy stream it was seeded with: only the initial seeds lie in this range, the later scenes are not registry seeds. Each run records its `seed` and N. A training-seed study (1.6, design §8.2) gives launch *k* the seed 300000 + 1000·*k* (*k* = 0 … 7) and refuses N > 1000, so its runs never share an environment seed |

Policy sampling seeds are separate: reset seed + 1000000, applied to a PyTorch generator only, never to NumPy's global random generator (which places the objects).

Demonstrations are recorded simulator states, not reset seeds, so they cannot collide with these ranges.
