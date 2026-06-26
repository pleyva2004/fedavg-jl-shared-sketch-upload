"""
prototype.py -- Johnson-Lindenstrauss SHARED-SKETCH uploads for FedAvg, with a
server-side debiasing pseudo-inverse, vs a PER-CLIENT-independent-sketch
baseline at the SAME upload budget.

PARENT: McMahan et al. 2017, "Communication-Efficient Learning of Deep Networks
from Decentralized Data" (arXiv:1602.05629). FedAvg's whole thesis is that the
O(d)-per-client upload is the dominant cost. This study compresses that upload.

MECHANISM UNDER TEST
--------------------
FedAvg's server update is a LINEAR aggregation of client deltas:
      Delta_bar = sum_k (n_k / m_t) Delta_k ,   w_{t+1} = w_t + Delta_bar.
A random projection R in R^{p x d} (p << d) is itself LINEAR, so it COMMUTES
with this aggregation:
      R Delta_bar = sum_k (n_k / m_t) (R Delta_k) = sum_k (n_k / m_t) s_k = s_bar.
Hence if ALL clients in a round use ONE SHARED R (broadcast as a single integer
seed, NOT the p*d matrix), the server can reconstruct
      Delta_hat = R^+ s_bar ,   R^+ = R^T (R R^T)^{-1}   (Moore-Penrose),
which is the JL estimate of the TRUE aggregate Delta_bar obtained by projecting
the aggregate ONCE. The error Delta_hat - Delta_bar is the projection residual
of the SINGLE aggregate vector -- governed by the AGGREGATE delta's norm (small
near convergence on non-IID, because client drifts partially cancel in the sum)
-- NOT by the (large, heterogeneous, drift-amplified) per-client deltas.

If instead each client uses its OWN independent R_k (the natural per-client
sketch), the server must reconstruct each Delta_hat_k = R_k^+ s_k SEPARATELY and
then average. Now the projection residual is injected K times, once per client,
and each term's residual scales with that client's OWN ||Delta_k|| -- exactly
the large per-client drift the shared scheme avoids. The two schemes use the
IDENTICAL upload budget (p numbers per client); the only difference is WHETHER
the projection is shared.

The model parameter is W in R^{D x C}; we flatten it to a vector of length
d = D*C = 300 (the idea's d) and the projection acts on that length-d vector.

ARMS (identical data / seeds / partitions / lr / E / B)
  FULL   : no compression (upload O(d)); reference for rounds-to-target.
  SHARED : one R per round, R^+ s_bar  (upload O(p), PROPOSED).
  PERCLI : independent R_k per client, average of R_k^+ s_k (upload O(p), baseline).

PREDICTIONS (from the idea):
  P1  SHARED reaches the target within 25% of FULL's rounds on BOTH partitions.
  P2  SHARED needs <= PERCLI rounds, and STRICTLY fewer on non-IID.
  P3  reconstruction-error norm ||Delta_hat - Delta_true|| is LOWER (and shrinks)
      for SHARED vs PERCLI.

Self-contained, fixed seed, deterministic, pure numpy. Target < 60s on CPU.
"""
import time
import numpy as np

# ----------------------------- reproducibility -----------------------------
SEED = 0
np.random.seed(SEED)
np.seterr(over="ignore", divide="ignore", invalid="ignore")

# ------------------------------ configuration ------------------------------
D = 30              # feature dimension
NUM_CLASSES = 10    # 10 Gaussian blobs
N_TRAIN = 6000
N_TEST = 2000
K = 100             # clients
C = 0.1             # client fraction per round
LR = 1.0
COND = 30.0         # ill-conditioning -> slow GD (needs many rounds)
TARGET_ACC = 0.95
MAX_ROUNDS = 600

N_BAR = N_TRAIN / K

PDIM = D * NUM_CLASSES                 # d = 300  (flattened parameter dimension)
P_SKETCH = PDIM // 4                   # p = d/4 = 75  (the idea's p=d/4)


# --------------------------- synthetic data (blobs) ------------------------
def make_dataset(seed):
    rng = np.random.default_rng(seed)
    scales = np.geomspace(1.0, 1.0 / COND, D)
    centers = rng.normal(0.0, 1.0, size=(NUM_CLASSES, D)) * scales

    def draw(n):
        y = rng.integers(0, NUM_CLASSES, size=n)
        X = centers[y] + rng.normal(0.0, 1.0, size=(n, D)) * scales
        return X.astype(np.float64), y.astype(np.int64)

    Xtr, ytr = draw(N_TRAIN)
    Xte, yte = draw(N_TEST)
    return Xtr, ytr, Xte, yte


# ------------------------------ model (softmax) ----------------------------
def softmax(z):
    z = np.clip(z, -60.0, 60.0)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def grad(W, Xb, yb):
    m = Xb.shape[0]
    P = softmax(Xb @ W)
    Y = np.zeros((m, NUM_CLASSES))
    Y[np.arange(m), yb] = 1.0
    return Xb.T @ (P - Y) / m


def accuracy(W, X, y):
    return float((np.argmax(X @ W, axis=1) == y).mean())


# ------------------------------ partitioning -------------------------------
def partition_iid(y, k, rng):
    return [s for s in np.array_split(rng.permutation(len(y)), k)]


def partition_noniid(y, k, rng):
    order = np.argsort(y, kind="stable")
    shards = np.array_split(order, 2 * k)
    shard_ids = rng.permutation(2 * k)
    return [np.concatenate([shards[shard_ids[2 * c]], shards[shard_ids[2 * c + 1]]])
            for c in range(k)]


# ------------------------------ local client SGD ---------------------------
def client_update(W_global, Xk, yk, E, B, lr, rng):
    """Returns the local DELTA (W_local - W_global), shape (D, NUM_CLASSES)."""
    W = W_global.copy()
    nk = Xk.shape[0]
    bsz = nk if (B is None or B >= nk) else B
    for _ in range(E):
        perm = rng.permutation(nk)
        for start in range(0, nk, bsz):
            sel = perm[start:start + bsz]
            W -= lr * grad(W, Xk[sel], yk[sel])
    return W - W_global


# ----------------------- Johnson-Lindenstrauss sketch ----------------------
def make_projection(seed, p, d):
    """Gaussian JL matrix R in R^{p x d} with entries N(0, 1/p) so E[R^T R]=I.
    Built deterministically from `seed`; in the SHARED scheme only this integer
    seed is broadcast (the p*d matrix is never communicated)."""
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 1.0 / np.sqrt(p), size=(p, d))


def pinv_left(R):
    """Moore-Penrose R^+ = R^T (R R^T)^{-1}  (R is p x d, p < d => full row rank
    a.s.). Returns the d x p reconstruction operator. R^+ R is the orthogonal
    projector onto row-space(R); R R^+ = I_p exactly => sketch is recovered."""
    return R.T @ np.linalg.inv(R @ R.T)


# ----------------------- aggregate one federated round ---------------------
def aggregate_round(deltas, weights, S, scheme, p, d, proj_base, t):
    """Given the per-client deltas (each (D,C)) and weights, return
    (Delta_hat (D,C), Delta_true (D,C)). 'deltas[k]' is the raw local delta."""
    # exact (uncompressed) weighted aggregate -- ground truth
    Delta_true = np.zeros((D, NUM_CLASSES))
    for k in S:
        Delta_true += weights[k] * deltas[k]

    if scheme == "full":
        return Delta_true.copy(), Delta_true

    if scheme == "shared":
        # PROPOSED (idea as literally stated): ONE projection per round, shared
        # by all clients (only `seed` sent), reconstruct with the pseudo-inverse.
        R = make_projection(proj_base + t, p, d)        # (p, d)
        Rplus = pinv_left(R)                            # (d, p)
        s_bar = np.zeros(p)
        for k in S:
            vk = deltas[k].reshape(d)                   # length-d upload source
            s_bar += weights[k] * (R @ vk)              # commutes with avg!
        Delta_hat = (Rplus @ s_bar).reshape(D, NUM_CLASSES)
        return Delta_hat, Delta_true

    if scheme == "shared_rt":
        # SHARED projection but the genuinely UNBIASED reconstruction R^T s_bar
        # (E[R^T R]=I for entries N(0,1/p)). This is what an "unbiased JL
        # estimate" actually is; the pseudo-inverse is NOT unbiased.
        R = make_projection(proj_base + t, p, d)
        s_bar = np.zeros(p)
        for k in S:
            s_bar += weights[k] * (R @ deltas[k].reshape(d))
        Delta_hat = (R.T @ s_bar).reshape(D, NUM_CLASSES)
        return Delta_hat, Delta_true

    if scheme == "percli":
        # each client uses its OWN independent R_k; SAME upload budget p.
        acc = np.zeros(d)
        for k in S:
            Rk = make_projection(proj_base + t * (K + 1) + k + 1, p, d)
            Rk_plus = pinv_left(Rk)
            sk = Rk @ deltas[k].reshape(d)              # (p,) upload
            acc += weights[k] * (Rk_plus @ sk)          # reconstruct EACH
        return acc.reshape(D, NUM_CLASSES), Delta_true

    if scheme == "percli_rt":
        # per-client independent R_k with the UNBIASED R_k^T reconstruction.
        acc = np.zeros(d)
        for k in S:
            Rk = make_projection(proj_base + t * (K + 1) + k + 1, p, d)
            sk = Rk @ deltas[k].reshape(d)
            acc += weights[k] * (Rk.T @ sk)
        return acc.reshape(D, NUM_CLASSES), Delta_true

    raise ValueError(scheme)


# ------------------------------ federated loop -----------------------------
def run_federated(Xtr, ytr, Xte, yte, client_idx, E, B, lr, seed, scheme, p,
                  target=None, n_rounds=None):
    """Run FedAvg with the given upload `scheme`. If `target` is set, return the
    first round reaching it (else MAX_ROUNDS+1). If `n_rounds` is set, run
    exactly that many rounds and return the per-round relative reconstruction
    error trace ||Delta_hat - Delta_true|| / ||Delta_true||.

    Exactly one of (target, n_rounds) should be provided."""
    rng = np.random.default_rng(seed)
    W = np.zeros((D, NUM_CLASSES))
    m = max(1, int(round(C * K)))
    sizes = np.array([len(ix) for ix in client_idx])
    d = D * NUM_CLASSES
    proj_base = 10_000 + seed

    horizon = n_rounds if n_rounds is not None else MAX_ROUNDS
    trace = []
    for t in range(1, horizon + 1):
        S = rng.choice(K, size=m, replace=False)
        m_t = sizes[S].sum()
        weights = {k: sizes[k] / m_t for k in S}
        deltas = {k: client_update(W, Xtr[client_idx[k]], ytr[client_idx[k]],
                                   E, B, lr, rng) for k in S}

        Delta_hat, Delta_true = aggregate_round(deltas, weights, S, scheme,
                                                p, d, proj_base, t)
        if scheme != "full":
            num = np.linalg.norm(Delta_hat - Delta_true)
            den = np.linalg.norm(Delta_true) + 1e-12
            trace.append(num / den)

        W = W + Delta_hat
        if target is not None and accuracy(W, Xte, yte) >= target:
            return t
    if target is not None:
        return MAX_ROUNDS + 1
    return np.array(trace)


def measure():
    """Returns a dict of all measured quantities (experimental kind)."""
    Xtr, ytr, Xte, yte = make_dataset(SEED)
    part_rng = np.random.default_rng(SEED + 7)
    idx_iid = partition_iid(ytr, K, part_rng)
    idx_non = partition_noniid(ytr, K, part_rng)

    E, B = 5, 10          # a high-u FedAvg config (reaches target in modest rounds)
    fed_seed = SEED + 1
    p = P_SKETCH

    out = {"E": E, "B": B, "p": p, "d": D * NUM_CLASSES, "target": TARGET_ACC}

    for name, idx in (("iid", idx_iid), ("noniid", idx_non)):
        r_full = run_federated(Xtr, ytr, Xte, yte, idx, E, B, LR, fed_seed,
                               "full", p, target=TARGET_ACC)
        r_shared = run_federated(Xtr, ytr, Xte, yte, idx, E, B, LR, fed_seed,
                                 "shared", p, target=TARGET_ACC)
        r_percli = run_federated(Xtr, ytr, Xte, yte, idx, E, B, LR, fed_seed,
                                 "percli", p, target=TARGET_ACC)
        r_shared_rt = run_federated(Xtr, ytr, Xte, yte, idx, E, B, LR, fed_seed,
                                    "shared_rt", p, target=TARGET_ACC)
        r_percli_rt = run_federated(Xtr, ytr, Xte, yte, idx, E, B, LR, fed_seed,
                                    "percli_rt", p, target=TARGET_ACC)
        out[f"rounds_full_{name}"] = r_full
        out[f"rounds_shared_{name}"] = r_shared
        out[f"rounds_percli_{name}"] = r_percli
        out[f"rounds_shared_rt_{name}"] = r_shared_rt
        out[f"rounds_percli_rt_{name}"] = r_percli_rt

        horizon = int(min(max(r_full, 20), 80))
        tr_shared = run_federated(Xtr, ytr, Xte, yte, idx, E, B, LR, fed_seed,
                                  "shared", p, n_rounds=horizon)
        tr_percli = run_federated(Xtr, ytr, Xte, yte, idx, E, B, LR, fed_seed,
                                  "percli", p, n_rounds=horizon)
        tr_shared_rt = run_federated(Xtr, ytr, Xte, yte, idx, E, B, LR, fed_seed,
                                     "shared_rt", p, n_rounds=horizon)
        tr_percli_rt = run_federated(Xtr, ytr, Xte, yte, idx, E, B, LR, fed_seed,
                                     "percli_rt", p, n_rounds=horizon)
        out[f"recon_shared_first_{name}"] = float(tr_shared[0])
        out[f"recon_shared_last_{name}"] = float(tr_shared[-1])
        out[f"recon_percli_first_{name}"] = float(tr_percli[0])
        out[f"recon_percli_last_{name}"] = float(tr_percli[-1])
        out[f"recon_shared_mean_{name}"] = float(tr_shared.mean())
        out[f"recon_percli_mean_{name}"] = float(tr_percli.mean())
        out[f"recon_shared_rt_mean_{name}"] = float(tr_shared_rt.mean())
        out[f"recon_percli_rt_mean_{name}"] = float(tr_percli_rt.mean())
        out[f"horizon_{name}"] = horizon

    return out


def main():
    t0 = time.time()
    M = measure()
    p, d = M["p"], M["d"]

    print("=" * 92)
    print("JL SHARED-SKETCH uploads for FedAvg  --  shared R (proposed) vs "
          "per-client R (baseline)")
    print(f"softmax regression  d=D*C={d}  sketch p=d/4={p}  K={K}  C={C}  "
          f"lr={LR}  E={M['E']}  B={M['B']}  target={M['target']*100:.0f}%")
    print("upload/client: FULL=O(d)={}  SHARED=O(p)={}  PERCLI=O(p)={}  "
          "(SHARED & PERCLI share the SAME budget)".format(d, p, p))
    print("=" * 92)

    print(f"{'partition':<10}{'FULL rnds':>11}{'SHARED rnds':>13}"
          f"{'PERCLI rnds':>13}{'SHARED/FULL':>13}{'shared<=percli?':>17}")
    print("-" * 92)
    for name in ("iid", "noniid"):
        rf = M[f"rounds_full_{name}"]
        rs = M[f"rounds_shared_{name}"]
        rp = M[f"rounds_percli_{name}"]
        ratio = (rs / rf) if rf <= MAX_ROUNDS else float("nan")
        le = "yes" if rs <= rp else "NO"

        def fmt(r):
            return "DNR" if r > MAX_ROUNDS else str(r)
        print(f"{name:<10}{fmt(rf):>11}{fmt(rs):>13}{fmt(rp):>13}"
              f"{ratio:>12.2f}x{le:>17}")
    print("-" * 92)

    print("CONTROL: UNBIASED reconstruction R^T s (E[R^T R]=I) instead of the "
          "pseudo-inverse R^+:")
    print(f"{'partition':<10}{'SHARED_RT rnds':>16}{'PERCLI_RT rnds':>16}")

    def fmt(r):
        return "DNR" if r > MAX_ROUNDS else str(r)
    for name in ("iid", "noniid"):
        print(f"{name:<10}{fmt(M[f'rounds_shared_rt_{name}']):>16}"
              f"{fmt(M[f'rounds_percli_rt_{name}']):>16}")
    print("-" * 92)

    print("RECONSTRUCTION ERROR  ||Delta_hat - Delta_true|| / ||Delta_true||  "
          "(relative; lower=better):")
    print(f"{'partition':<10}{'SH first':>11}{'SH last':>11}{'SH mean':>11}"
          f"{'PC first':>11}{'PC last':>11}{'PC mean':>11}"
          f"{'SH_RT mean':>12}{'PC_RT mean':>12}")
    for name in ("iid", "noniid"):
        print(f"{name:<10}"
              f"{M[f'recon_shared_first_{name}']:>11.4f}"
              f"{M[f'recon_shared_last_{name}']:>11.4f}"
              f"{M[f'recon_shared_mean_{name}']:>11.4f}"
              f"{M[f'recon_percli_first_{name}']:>11.4f}"
              f"{M[f'recon_percli_last_{name}']:>11.4f}"
              f"{M[f'recon_percli_mean_{name}']:>11.4f}"
              f"{M[f'recon_shared_rt_mean_{name}']:>12.4f}"
              f"{M[f'recon_percli_rt_mean_{name}']:>12.4f}")
    print("-" * 92)

    # ----------------------------- verdict checks --------------------------
    notes = []

    # P1: SHARED within 25% of FULL on BOTH partitions
    p1 = True
    for name in ("iid", "noniid"):
        rf, rs = M[f"rounds_full_{name}"], M[f"rounds_shared_{name}"]
        ok = (rs <= MAX_ROUNDS) and (rs <= 1.25 * rf)
        p1 = p1 and ok
        notes.append(f"P1[{name}]: shared {rs} vs 1.25*full {1.25*rf:.1f} "
                     f"-> {'ok' if ok else 'FAIL'}")

    # P2: SHARED <= PERCLI both partitions, STRICTLY fewer on non-IID
    p2_iid = M["rounds_shared_iid"] <= M["rounds_percli_iid"]
    p2_non = M["rounds_shared_noniid"] < M["rounds_percli_noniid"]
    p2 = p2_iid and p2_non
    notes.append(f"P2: shared<=percli iid={p2_iid} "
                 f"({M['rounds_shared_iid']} vs {M['rounds_percli_iid']}); "
                 f"shared<percli noniid={p2_non} "
                 f"({M['rounds_shared_noniid']} vs {M['rounds_percli_noniid']})")

    # P3: SHARED recon error shrinks AND SHARED mean < PERCLI mean (both parts)
    p3 = True
    for name in ("iid", "noniid"):
        s_shrink = M[f"recon_shared_last_{name}"] < M[f"recon_shared_first_{name}"]
        better = M[f"recon_shared_mean_{name}"] < M[f"recon_percli_mean_{name}"]
        p3 = p3 and s_shrink and better
        notes.append(f"P3[{name}]: shared shrinks={s_shrink} "
                     f"({M[f'recon_shared_first_{name}']:.3f}->"
                     f"{M[f'recon_shared_last_{name}']:.3f}); "
                     f"shared mean<percli mean={better} "
                     f"({M[f'recon_shared_mean_{name}']:.3f} vs "
                     f"{M[f'recon_percli_mean_{name}']:.3f})")

    for n in notes:
        print("  " + n)
    print("-" * 92)

    n_pass = sum([p1, p2, p3])
    if n_pass == 3:
        verdict = ("PASS -- shared-sketch matches full-precision rounds (P1), "
                   "beats per-client sketch (P2), and has lower aggregate "
                   "reconstruction error (P3).")
    elif n_pass == 0:
        verdict = ("FAIL -- shared-sketch delivered none of the three "
                   "predicted advantages.")
    else:
        verdict = (f"MIXED -- {n_pass}/3 predictions held "
                   f"(P1={p1}, P2={p2}, P3={p3}).")
    print("VERDICT: " + verdict)
    print("=" * 92)
    print(f"total runtime: {time.time() - t0:.2f}s")
    return M, verdict


if __name__ == "__main__":
    main()
