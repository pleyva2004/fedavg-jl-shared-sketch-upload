# FedAvg + Johnson-Lindenstrauss shared-sketch uploads (a clean negative result)

[![Render LaTeX](https://github.com/pleyva2004/fedavg-jl-shared-sketch-upload/actions/workflows/render.yml/badge.svg)](https://github.com/pleyva2004/fedavg-jl-shared-sketch-upload/actions/workflows/render.yml)

> A forward-looking mathematical extension to **FedAvg** ([arXiv:1602.05629](https://arxiv.org/abs/1602.05629)). Companion to the [parent study](https://github.com/pleyva2004/communication-efficient-learning-of-deep-networks).

**Parent paper:** McMahan et al. 2017, *Communication-Efficient Learning of Deep
Networks from Decentralized Data* ([arXiv:1602.05629](https://arxiv.org/abs/1602.05629)).
**Lens:** compression & information theory. **Kind:** experimental.

## The FedAvg gap this attacks

FedAvg's entire thesis is that the **per-client upload of `O(d)` model deltas is
the dominant communication cost**. The natural compression idea: have each client
upload a low-dimensional *sketch* `s_k = R Delta_k` (`p << d` numbers) instead of
the full delta `Delta_k`.

## The proposed mechanism

The server update is a **linear** aggregation,
`Delta_bar = sum_k (n_k/m_t) Delta_k`, and a random projection `R in R^{p x d}`
is also linear, so `R` **commutes** with aggregation:
`R Delta_bar = sum_k (n_k/m_t) (R Delta_k) = s_bar`. The idea: broadcast **one
shared `R` per round** (just an integer seed, not the matrix), let every client
upload `s_k = R Delta_k`, and have the server reconstruct via the Moore-Penrose
pseudo-inverse `Delta_hat = R^+ s_bar`. The claim was that this is an *unbiased*
JL estimate of the true aggregate, so "compression noise is injected once at the
aggregate level," decoupling sketch error from the number of clients `K` and from
per-client drift.

## The math result (why the idea is wrong)

The central premise is **false**, and the prototype's numbers pin down exactly
why (see `01-derivation.md` for the proof):

- `R^+ s_bar = R^+ R Delta_bar` is the **orthogonal projection of `Delta_bar`
  onto the `p`-dim row space of `R`**. It is **biased toward zero**: it discards a
  `(1 - p/d)` fraction of the aggregate's energy *every round*, deterministically.
  At `p = d/4`, the relative reconstruction error is
  `sqrt(1 - p/d) = sqrt(3/4) ≈ 0.866` — measured at **0.864**. The global step is
  effectively scaled by `≈ p/d = 1/4`, which just slows convergence.
- The genuinely unbiased reconstruction is `R^T s` (not `R^+ s`), since
  `E[R^T R] = I` for `R_{ij} ~ N(0, 1/p)`. But `R^T s` has **huge per-round
  variance** (single-draw relative error `≈ 2.0`).
- The "noise enters once at the aggregate" framing is **backwards**. Per-client
  *independent* projections inject noise that the linear aggregation **averages
  down by `~1/K`**; a single shared projection injects *fully correlated* noise
  that survives aggregation undiminished. Sharing the projection is therefore the
  *worse* choice for variance, and the deterministic projection bias is identical
  in both schemes.

## The MEASURED result

Toy: softmax regression, `d = D*C = 300`, sketch `p = d/4 = 75`, `K = 100`,
`C = 0.1`, `lr = 1.0`, `E = 5`, `B = 10`, target 95% test accuracy. Both arms
share identical data, seeds, partitions, and hyperparameters.

| partition | FULL rnds | SHARED (`R^+`) | PERCLI (`R^+`) | SHARED/FULL | shared ≤ percli? |
|-----------|-----------|----------------|----------------|-------------|------------------|
| IID       | 4         | 16             | 12             | 4.00x       | **NO**           |
| non-IID   | 10        | 34             | 31             | 3.40x       | **NO**           |

Control with the *unbiased* `R^T` reconstruction: SHARED_RT/PERCLI_RT reach the
target in 9/6 (IID) and 20/17 (non-IID) rounds — still **shared ≥ per-client**.

Reconstruction error `||Delta_hat - Delta_true|| / ||Delta_true||` (lower better):
SHARED ≈ 0.864 (IID) / 0.868 (non-IID); PERCLI ≈ 0.779 / 0.810 — **per-client is
lower, the opposite of the prediction.**

**VERDICT: FAIL.** All three predictions (P1: within 25% of full rounds; P2:
shared beats per-client; P3: shared reconstruction error lower / shrinks) fail.
Runtime ~1.1 s.

## Why this is still a useful result

It isolates two facts that any sketch-upload scheme for FedAvg must respect:
1. The pseudo-inverse is a **biased** projector, not an unbiased estimator —
   the unbiased estimator is `R^T`, with a bias/variance tradeoff to manage.
2. Linear aggregation is **friendly to independent per-client noise** (averages
   it down) and **hostile to shared/correlated noise**. The commuting property
   that motivated the idea does not produce any variance advantage; it removes
   one. A useful direction is error-feedback (accumulate the discarded
   `(I - R^+R)Delta` residual locally) — orthogonal to the shared-vs-per-client axis.

## How to run

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python prototype.py        # deterministic, < 2 min CPU (≈ 1 s here)
```

## Files

- `prototype.py` — self-contained FedAvg toy + the four sketch arms; prints the
  comparison table and the `VERDICT:` line. Defines `measure()`.
- `01-derivation.md` — rigorous derivation: FedAvg update, the commuting identity,
  the bias of `R^+`, the unbiasedness of `R^T`, and the per-client-averaging
  variance argument that refutes the idea.
- `findings.md` — measured numbers, verdict, caveats.
- `metadata.json`, `requirements.txt`.
