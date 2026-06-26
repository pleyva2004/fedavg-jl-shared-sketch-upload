# Derivation: JL shared-sketch uploads for FedAvg, and why the pseudo-inverse breaks the claim

We work in the convex softmax toy of the parent harness, but every statement
below is about the **linear aggregation step** of FedAvg and so applies to any
model. Vectorize the parameter matrix $W \in \mathbb{R}^{D\times C}$ into
$w \in \mathbb{R}^{d}$ with $d = DC = 300$. All projections act on this length-$d$
vector.

## 1. FedAvg's update is a linear aggregation

In round $t$ FedAvg samples a client set $S_t$ ($|S_t| = m$), each $k$ runs local
SGD from the shared $w_t$ to produce $w_t^k$, and the server forms the
size-weighted average (Algorithm 1, "corrected" form):

$$
w_{t+1} \;=\; \sum_{k\in S_t} \frac{n_k}{m_t}\, w_t^k,
\qquad m_t = \sum_{k\in S_t} n_k .
$$

Writing the local delta $\Delta_k = w_t^k - w_t$ and noting
$\sum_k \frac{n_k}{m_t} = 1$, this is equivalently an update by the **weighted
aggregate delta**

$$
w_{t+1} = w_t + \bar{\Delta},
\qquad
\boxed{\;\bar\Delta \;=\; \sum_{k\in S_t}\frac{n_k}{m_t}\,\Delta_k\;}
$$

which is a **linear** function of the per-client deltas $\{\Delta_k\}$.

## 2. The sketch idea and the commuting identity

Let $R \in \mathbb{R}^{p\times d}$, $p \ll d$, be a random projection with i.i.d.
entries $R_{ij}\sim \mathcal N(0, 1/p)$ (so $\mathbb E[R^\top R] = I_d$; see §4).
A client uploads the **sketch** $s_k = R\,\Delta_k \in \mathbb{R}^p$ instead of the
full $\Delta_k \in \mathbb{R}^d$, cutting upload from $O(d)$ to $O(p)$.

**Shared-projection commuting identity.** If *every* client in round $t$ uses the
*same* $R$ (broadcast as a single integer seed), then because $R$ is linear,

$$
s_{\mathrm{bar}} \;:=\; \sum_{k\in S_t}\frac{n_k}{m_t}\, s_k
\;=\; \sum_{k\in S_t}\frac{n_k}{m_t}\, R\,\Delta_k
\;=\; R\!\left(\sum_{k\in S_t}\frac{n_k}{m_t}\,\Delta_k\right)
\;=\; R\,\bar\Delta .
\tag{$\star$}
$$

This identity is **true**. The aggregate sketch equals the sketch of the
aggregate. The proposal then reconstructs with the Moore-Penrose pseudo-inverse
$R^{+} = R^\top (R R^\top)^{-1}$ (well defined since $R$ has full row rank a.s.):

$$
\hat\Delta \;=\; R^{+} s_{\mathrm{bar}}
\;\overset{(\star)}{=}\; R^{+} R\,\bar\Delta ,
\qquad w_{t+1} = w_t + \hat\Delta .
$$

The proposal claims $\hat\Delta$ is an *unbiased* estimate of $\bar\Delta$ and that
"compression noise is injected once at the aggregate." Both claims are wrong.

## 3. The pseudo-inverse is a biased orthogonal projector (the core error)

$R^{+}R$ is exactly the **orthogonal projector onto the row space**
$\mathcal R(R^\top)$, a $p$-dimensional subspace of $\mathbb{R}^d$:

$$
(R^{+}R)^2 = R^\top(RR^\top)^{-1}\underbrace{R R^\top(RR^\top)^{-1}}_{=I_p}R = R^{+}R,
\qquad (R^{+}R)^\top = R^{+}R .
$$

Hence $\hat\Delta = R^{+}R\,\bar\Delta = P_{\mathcal R(R^\top)}\,\bar\Delta$ is the
projection of $\bar\Delta$ onto a *random* $p$-dim subspace. For a fixed vector
$v\in\mathbb R^d$ and a Gaussian $R$, the row space is a uniformly random
$p$-subspace, so

$$
\mathbb E\big[\|P\,v\|^2\big] = \frac{p}{d}\,\|v\|^2,
\qquad
\mathbb E\big[\|v - P v\|^2\big] = \Big(1-\tfrac{p}{d}\Big)\|v\|^2 .
$$

Two consequences, both fatal:

- **It is biased, not unbiased.** $\mathbb E[\hat\Delta] = \mathbb E[P]\,\bar\Delta
  = \frac{p}{d}\,\bar\Delta \neq \bar\Delta$. The estimator systematically
  **shrinks the update by a factor $p/d$**. At $p=d/4$ that is a $4\times$ shrink
  of the effective learning rate every round — which is exactly the $\approx 4\times$
  slowdown measured (FULL 4 rounds vs SHARED 16 on IID).
- **The error is dominated by deterministic bias, not by where noise enters.**
  The relative reconstruction error is
  $\|\bar\Delta - P\bar\Delta\|/\|\bar\Delta\| \approx \sqrt{1-p/d} = \sqrt{3/4}
  \approx 0.866$ **regardless of $\bar\Delta$'s magnitude or how it was formed.**
  Measured: $0.864$. So the "small aggregate near convergence" argument is
  irrelevant — the error is a *fraction* of whatever $\bar\Delta$ is, and that
  fraction is fixed at $\sqrt{1-p/d}$.

The commuting identity $(\star)$ is real, but it buys nothing: applying one
biased projector to the aggregate loses the same energy fraction as applying it
to anything else.

## 4. What "unbiased" actually requires, and its variance

For entries $R_{ij}\sim\mathcal N(0,1/p)$,
$\mathbb E[(R^\top R)_{ab}] = \sum_{i=1}^p \mathbb E[R_{ia}R_{ib}]
= p\cdot \frac1p\,\delta_{ab} = \delta_{ab}$, i.e. $\mathbb E[R^\top R] = I_d$.
Therefore the **unbiased** reconstruction is

$$
\hat\Delta_{\mathrm{RT}} = R^\top s_{\mathrm{bar}} = R^\top R\,\bar\Delta,
\qquad \mathbb E[\hat\Delta_{\mathrm{RT}}] = \bar\Delta .
$$

This is *not* the pseudo-inverse. Its price is variance: a single draw has
$\mathrm{Var}$ of order $\frac{d}{p}\|\bar\Delta\|^2$, giving single-round relative
error $\approx 2.0$ in the toy (measured). It happens to reach the target faster
than $R^{+}$ (SHARED_RT 9 vs SHARED 16 rounds, IID) precisely because it does not
shrink the step — but it is still strictly worse than full precision.

## 5. The decisive point: shared noise does NOT average down; per-client noise does

Decompose each reconstruction as $\hat\Delta = \bar\Delta + \text{noise}$. The
proposal's premise is that sharing $R$ "injects noise once," which it frames as an
advantage. The opposite is true under linear aggregation. Compare the two
*unbiased* ($R^\top$) schemes (the same logic carries the bias term for $R^+$):

- **Per-client (independent $R_k$):**
  $\hat\Delta_{\mathrm{PC}} = \sum_k \frac{n_k}{m_t} R_k^\top R_k \Delta_k$. The
  per-client noise terms $\varepsilon_k = (R_k^\top R_k - I)\Delta_k$ are
  **independent across $k$**, so their weighted sum has variance
  $\sum_k (n_k/m_t)^2 \mathrm{Var}(\varepsilon_k) = O(1/K)$ of a single term's
  variance for balanced $n_k$. **Aggregation averages the sketch noise down.**
- **Shared ($R$):**
  $\hat\Delta_{\mathrm{SH}} = R^\top R\,\bar\Delta = \bar\Delta + (R^\top R - I)\bar\Delta$.
  There is a **single** noise term $(R^\top R - I)\bar\Delta$, fully correlated
  across the aggregation. **Aggregation cannot reduce it.**

So the very property the idea relies on — one shared projection commuting with the
sum — is what *removes* the $1/K$ variance reduction that independent per-client
projections enjoy. This is why every measured comparison has
**per-client $\le$ shared** (rounds and reconstruction error), the exact reverse of
predictions P2 and P3.

### Relation to the heterogeneity / drift term

The idea hoped to tie the error to $\|\bar\Delta\|$, which is small on non-IID near
convergence as client drifts cancel. But the relative error of $R^{+}$ is
$\sqrt{1-p/d}$ **independent of $\|\bar\Delta\|$**, and the *absolute* error scales
with $\|\bar\Delta\|$ for *both* schemes identically. Heterogeneity therefore does
not differentiate the two schemes through the sketch error; it only enters through
the usual FedAvg client-drift term, which both arms inherit equally.

## 6. Falsifiable predictions (all refuted by `prototype.py`)

- **P1** SHARED reaches 95% within $1.25\times$ FULL's rounds on both partitions —
  *false*: $4\times$ (IID), $3.4\times$ (non-IID), because of the $p/d$ step shrink.
- **P2** SHARED $\le$ PERCLI, strictly fewer on non-IID — *false*: shared needs
  **more** rounds (16 vs 12 IID; 34 vs 31 non-IID), by the §5 variance argument.
- **P3** SHARED reconstruction error lower / shrinking — *false*: $\approx 0.864$
  vs per-client $\approx 0.779$; the shared error is the fixed $\sqrt{1-p/d}$ floor.

## 7. What a corrected proposal would need

1. Use an **unbiased** estimator ($R^\top$, or structured/SRHT sketches) — not the
   pseudo-inverse — and accept/manage its variance.
2. Keep projections **independent per client** to harvest the $1/K$ aggregation
   variance reduction; the shared seed saves nothing here and costs variance.
3. Add **error feedback**: have each client accumulate the discarded residual
   $(I - R^{+}R)\Delta_k$ locally and re-add it next round, making the *time-averaged*
   estimator unbiased without per-round variance. This is orthogonal to the
   shared-vs-per-client axis and is the standard fix in the compression literature.
