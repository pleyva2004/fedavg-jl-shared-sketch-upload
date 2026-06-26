# Findings

**Verdict: FAIL.** All three predictions are refuted, and the prototype pins down
*why* with mechanistic clarity. A clean negative result.

## Setup (held identical across all arms)

Softmax-regression toy adapted verbatim from the parent harness
(`sandbox/toy_fedavg.py`). `d = D*C = 300`, sketch `p = d/4 = 75`, `K = 100`
clients, `C = 0.1`, `lr = 1.0`, `E = 5`, `B = 10`, target 95% test accuracy,
`SEED = 0`. Every arm uses the same data, partition, client sampling stream, and
local SGD; only the upload/reconstruction differs:

- **FULL** -- exact aggregation, upload `O(d)` (reference).
- **SHARED** -- one shared `R` per round, reconstruct `R^+ s_bar` (the proposal).
- **PERCLI** -- independent `R_k` per client, reconstruct `mean_k R_k^+ s_k`
  (same upload budget `p`).
- **SHARED_RT / PERCLI_RT** -- controls using the *unbiased* `R^T s`
  reconstruction instead of the pseudo-inverse.

## Measured stdout (real run, ~1.1 s)

```
============================================================================================
JL SHARED-SKETCH uploads for FedAvg  --  shared R (proposed) vs per-client R (baseline)
softmax regression  d=D*C=300  sketch p=d/4=75  K=100  C=0.1  lr=1.0  E=5  B=10  target=95%
upload/client: FULL=O(d)=300  SHARED=O(p)=75  PERCLI=O(p)=75  (SHARED & PERCLI share the SAME budget)
============================================================================================
partition   FULL rnds  SHARED rnds  PERCLI rnds  SHARED/FULL  shared<=percli?
--------------------------------------------------------------------------------------------
iid                 4           16           12        4.00x               NO
noniid             10           34           31        3.40x               NO
--------------------------------------------------------------------------------------------
CONTROL: UNBIASED reconstruction R^T s (E[R^T R]=I) instead of the pseudo-inverse R^+:
partition   SHARED_RT rnds  PERCLI_RT rnds
iid                      9               6
noniid                  20              17
--------------------------------------------------------------------------------------------
RECONSTRUCTION ERROR  ||Delta_hat - Delta_true|| / ||Delta_true||  (relative; lower=better):
partition    SH first    SH last    SH mean   PC first    PC last    PC mean  SH_RT mean  PC_RT mean
iid            0.8901     0.8692     0.8644     0.7674     0.7921     0.7788      2.0162      1.3587
noniid         0.8947     0.9028     0.8681     0.7833     0.8137     0.8099      1.9991      1.5787
--------------------------------------------------------------------------------------------
  P1[iid]: shared 16 vs 1.25*full 5.0 -> FAIL
  P1[noniid]: shared 34 vs 1.25*full 12.5 -> FAIL
  P2: shared<=percli iid=False (16 vs 12); shared<percli noniid=False (34 vs 31)
  P3[iid]: shared shrinks=True (0.890->0.869); shared mean<percli mean=False (0.864 vs 0.779)
  P3[noniid]: shared shrinks=False (0.895->0.903); shared mean<percli mean=False (0.868 vs 0.810)
--------------------------------------------------------------------------------------------
VERDICT: FAIL -- shared-sketch delivered none of the three predicted advantages.
============================================================================================
total runtime: 1.11s
```

## What the numbers say

1. **P1 fails by a wide margin.** SHARED needs 4.00x (IID) / 3.40x (non-IID) the
   full-precision rounds, not within 1.25x. Cause: `R^+ s_bar = R^+R Delta_bar` is
   the orthogonal projection onto the `p`-dim row space, which **shrinks the
   update by `p/d = 1/4`** every round (a deterministic 4x reduction of the
   effective learning rate). The reconstruction error sits at the predicted floor
   `sqrt(1 - p/d) = 0.866` (measured 0.864/0.868), **independent of the aggregate's
   size** -- so the "small aggregate near convergence" argument does nothing.

2. **P2 fails: shared is *worse* than per-client, not better.** 16 vs 12 (IID),
   34 vs 31 (non-IID). The proposal's premise that sharing `R` is good because
   "noise enters once at the aggregate" is exactly backwards: independent
   per-client projections inject noise that the linear aggregation **averages down
   by ~1/K**, while one shared projection injects *fully correlated* noise that
   survives aggregation. Sharing forfeits the `1/K` variance reduction.

3. **P3 fails: per-client reconstruction error is lower** (0.779/0.810 vs
   0.864/0.868). Same mechanism. The shared error neither shrinks reliably (it
   *grows* slightly on non-IID, 0.895 -> 0.903) nor beats per-client.

4. **The unbiased control confirms the diagnosis.** Replacing `R^+` with the
   genuinely unbiased `R^T` removes the step-shrink and *speeds up* both schemes
   (SHARED_RT 9 vs SHARED 16, IID) -- proving the slowdown was the pseudo-inverse's
   bias, not the sketching per se. But even here PERCLI_RT (6/17) beats SHARED_RT
   (9/20), reconfirming P2's reversal. `R^T`'s single-round relative error is ~2.0
   (high variance), which is why it still loses badly to full precision.

## Honest caveats

- **Convex toy, `d = 300`.** Asymptotic JL guarantees (`p = O(log N / eps^2)`)
  are loose at `d = 300`; the qualitative conclusions (pseudo-inverse bias =
  `p/d` shrink; shared = correlated, non-averaging noise) are dimension-independent
  algebraic facts, but the exact round counts are toy-specific.
- **Single `p = d/4` and single `(E,B)` config.** A different `p` changes the
  shrink factor `p/d` but not the sign of any comparison; the `R^+` bias and the
  shared-vs-per-client variance asymmetry are structural.
- **No error feedback.** The most promising rescue (accumulate the discarded
  residual `(I - R^+R)Delta_k` and re-add it) is *not* implemented; it would
  likely fix the bias and is orthogonal to the shared-vs-per-client question. So
  this study refutes the *specific* mechanism (shared `R` + pseudo-inverse, claimed
  unbiased), not all sketch-upload approaches.

## One-line takeaway

The commuting identity `R Delta_bar = sum_k (n_k/m_t) R Delta_k` is true but
inert: the pseudo-inverse reconstruction is a *biased* projector (loses `1 - p/d`
of the energy), and sharing the projection *discards* the `1/K` variance reduction
that linear aggregation grants to independent per-client noise. Both effects make
shared-sketch + pseudo-inverse strictly worse than both full precision and the
per-client baseline.

## Adversarial verification

Independent adversarial re-run on 2026-06-26 (Python
`communication-efficient-learning-of-deep-networks/.venv`). Goal: try to *refute*
the FAIL verdict (i.e. find that the proposal was unfairly handicapped or
strawmanned). It could not be refuted; the FAIL holds.

**Reproduction (fresh run, ~1.1 s).** Bit-for-bit identical to the reported
table: IID FULL 4 / SHARED 16 / PERCLI 12 (4.00x); non-IID FULL 10 / SHARED 34 /
PERCLI 31 (3.40x). Recon errors SH 0.8644/0.8681, PC 0.7788/0.8099. All three
predictions fail exactly as reported.

**Fairness audit (passed).**
- All three arms (FULL/SHARED/PERCLI) share the *identical* client-sampling RNG
  stream and *identical* round-1 deltas (same data, partition, seed, lr, E, B).
  Verified by replaying the loop: `S` sets and `Delta_true` round-1 norms match
  exactly across arms (5.894 IID, 2.519 non-IID). The only difference is the
  reconstruction operator -- a clean controlled comparison.
- PERCLI uses genuinely distinct per-client seeds (0 collisions across all
  (t,k); 0 overlap with SHARED's per-round seeds), so the baseline is the honest
  independent-projection scheme at the *same* upload budget p=75.
- SHARED is implemented *faithfully to the claim*: it computes exactly
  `R^+ s_bar`, the commuting identity `s_bar == R @ Delta_true` holds to machine
  precision, and `Delta_hat == R^+R Delta_true`. The author grants the
  commuting identity as true (it is) and refutes the proposal on its own correct
  implementation -- not a strawman.

**Load-bearing math (verified numerically, 2000-draw Monte Carlo).** `R^+R` is
idempotent (err 1e-14), symmetric (err 6e-15), rank exactly p=75 -> orthogonal
projector onto a random p-subspace. `E[||Pv||^2] = 0.2495` (= p/d = 0.25);
relative residual `0.8661` (= sqrt(1-p/d) = 0.8660), matching measured
0.864/0.868. The pseudo-inverse is **biased**: `mean(R^+ s)/v = 0.249` per
component (the p/d step-shrink), while `R^T s` is unbiased (mean matches v).
The derivation's core claim -- "the pseudo-inverse is a biased projector that
shrinks the update by p/d, NOT the unbiased estimator the proposal asserts" --
is correct.

**Cherry-pick check (passed).** Seed sweep fed_seed in 1..5, both partitions:
SHARED/FULL ratio is 2.67x-4.75x (never within 1.25x) and SHARED needs >= PERCLI
rounds in 9/10 cases (the one exception is a 37-vs-37 tie, still not "strictly
fewer"). The proposal never beats the baseline. The reported SEED=0 result is
mid-range, if anything mildly favorable to the proposal -- the FAIL is not
cherry-picked against it.

**Judgment: confirmed. final_verdict = FAIL.** The re-run reproduces the numbers,
the comparison is fair and faithful to the literal claim, and the measured/proved
mechanism (biased p/d-shrinking projector + loss of 1/K variance averaging from
sharing R) directly contradicts all three of the author's-original predictions.
The author's negative verdict is correct and well-supported.
