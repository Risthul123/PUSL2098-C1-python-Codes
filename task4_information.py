"""
PUSL2098 Coursework C1 - Task 4: Information Theory and Model Selection
4a. Cross-entropy and maximum likelihood   4b. Mutual information
4c. Model selection: AIC vs BIC vs 5-fold CV on polynomial regression
Run: python task4_information.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
rng = np.random.default_rng(SEED)
FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
print("=" * 70); print("4a. CROSS-ENTROPY AND MAXIMUM LIKELIHOOD"); print("=" * 70)
data = (rng.uniform(size=200) < 0.3).astype(int)           # Bernoulli sample
k, n = data.sum(), len(data)
theta = np.linspace(0.001, 0.999, 999)
ce = -(k / n * np.log(theta) + (1 - k / n) * np.log(1 - theta))        # H(p_hat, q_theta)
ll = k * np.log(theta) + (n - k) * np.log(1 - theta)
print(f"sample mean = {k/n:.4f}")
print(f"argmin cross-entropy   = {theta[np.argmin(ce)]:.4f}")
print(f"argmax log-likelihood  = {theta[np.argmax(ll)]:.4f}")
print("identity  CE = -loglik/N for every theta:", np.allclose(ce, -ll / n))
fig, ax = plt.subplots(figsize=(7, 4)); ax.plot(theta, ce, "b", label=r"cross-entropy $H(\hat p,q_\theta)$")
ax.set_xlabel(r"$\theta$"); ax.set_ylabel("cross-entropy (nats)", color="b")
ax.axvline(k / n, color="k", ls=":", label=r"$\hat\theta_{MLE}$ = sample mean")
ax2 = ax.twinx(); ax2.plot(theta, ll, "r--", label="log-likelihood"); ax2.set_ylabel("log-likelihood", color="r")
ax.set_title("Minimising cross-entropy = maximising likelihood")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, loc="upper center")
fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "fig4a_cross_entropy.png"), dpi=200); plt.close(fig)

# ---------------------------------------------------------------------------
print("\n" + "=" * 70); print("4b. MUTUAL INFORMATION"); print("=" * 70)
P = np.array([[0.4, 0.1], [0.1, 0.4]]); px, py = P.sum(1), P.sum(0)
H = lambda p: -np.sum(p[p > 0] * np.log2(p[p > 0]))
Hx, Hy, Hxy = H(px), H(py), H(P.ravel())
I1 = Hx + Hy - Hxy
I2 = np.sum(P * np.log2(P / np.outer(px, py)))
print(f"H(X) = {Hx:.4f} bits, H(Y) = {Hy:.4f} bits, H(X,Y) = {Hxy:.4f} bits")
print(f"I(X;Y) = H(X)+H(Y)-H(X,Y) = {I1:.4f} bits")
print(f"I(X;Y) via KL(p(x,y) || p(x)p(y)) = {I2:.4f} bits")
print(f"independent joint p_x p_y gives I = {np.sum(np.outer(px,py)*np.log2(np.outer(px,py)/np.outer(px,py))):.4f}")
fig, axes = plt.subplots(1, 2, figsize=(7, 3.4))
for ax, M, t in zip(axes, [P, np.outer(px, py)], ["joint p(x, y)", "product p(x)p(y)"]):
    ax.imshow(M, cmap="Blues", vmin=0, vmax=0.6); ax.set_title(t)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_xlabel("y"); ax.set_ylabel("x")
    for (i, j), v in np.ndenumerate(M): ax.text(j, i, f"{v:.2f}", ha="center", va="center")
fig.suptitle(f"I(X;Y) = {I1:.4f} bits: the joint differs from the product of marginals", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "fig4b_mutual_information.png"), dpi=200); plt.close(fig)

# ---------------------------------------------------------------------------
print("\n" + "=" * 70); print("4c. MODEL SELECTION EXPERIMENT"); print("=" * 70)
def make_data(rg, N=200):
    x = rg.uniform(-3, 3, N); y = 0.5 - x + 2 * x**2 + 0.8 * x**3 + rg.standard_normal(N)
    return x, y
def fit_scores(x, y, degs=range(1, 10), folds=5, rg=None):
    N = len(x); out = []; perm = (rg or np.random.default_rng(0)).permutation(N); fold_id = np.arange(N) % folds
    for dg in degs:
        Phi = np.vander(x, dg + 1, increasing=True)
        w = np.linalg.lstsq(Phi, y, rcond=None)[0]; rss = np.sum((y - Phi @ w) ** 2)
        s2 = rss / N; kparams = dg + 2                       # polynomial coefficients + noise variance
        logL = -N / 2 * (np.log(2 * np.pi * s2) + 1)
        aic = 2 * kparams - 2 * logL; bic = kparams * np.log(N) - 2 * logL
        errs = []
        for f in range(folds):
            te = perm[fold_id == f]; tr = perm[fold_id != f]
            wf = np.linalg.lstsq(Phi[tr], y[tr], rcond=None)[0]; errs.append(np.mean((y[te] - Phi[te] @ wf) ** 2))
        out.append((dg, kparams, aic, bic, np.mean(errs)))
    return np.array(out)
x, y = make_data(rng); T = fit_scores(x, y, rg=rng)
print(f"{'deg':>4} {'k':>3} {'AIC':>10} {'BIC':>10} {'CV-MSE':>9}")
for r_ in T: print(f"{int(r_[0]):4d} {int(r_[1]):3d} {r_[2]:10.2f} {r_[3]:10.2f} {r_[4]:9.4f}")
sel = [int(T[np.argmin(T[:, c]), 0]) for c in (2, 3, 4)]
print(f"\nselected degree:  AIC -> {sel[0]},  BIC -> {sel[1]},  5-fold CV -> {sel[2]}")
counts = {c: np.zeros(10, int) for c in ("AIC", "BIC", "CV")}
for rep in range(200):
    rg = np.random.default_rng(1000 + rep); xx, yy = make_data(rg); TT = fit_scores(xx, yy, rg=rg)
    for name, col in zip(("AIC", "BIC", "CV"), (2, 3, 4)): counts[name][int(TT[np.argmin(TT[:, col]), 0])] += 1
print("\nSelection frequencies over 200 repeated data sets (degree: count)")
for name in counts: print(f"  {name:>3}: " + ", ".join(f"{dg}: {counts[name][dg]}" for dg in range(1, 10)))

fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
for ax, col, t, nm in zip(axes, (2, 3, 4), ("AIC", "BIC", "5-fold CV MSE"), range(3)):
    ax.plot(T[2:, 0], T[2:, col], "o-"); b = np.argmin(T[:, col]); ax.plot(T[b, 0], T[b, col], "r*", ms=16)
    ax.axvline(3, color="gray", ls=":"); ax.set_title(f"{t}: min at degree {int(T[b,0])}")
    ax.set_xlabel("polynomial degree (degrees 1-2 off-scale)"); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "fig4c_model_selection.png"), dpi=200); plt.close(fig)
xs = np.linspace(-3, 3, 300); fig, ax = plt.subplots(figsize=(7, 4.2)); ax.plot(x, y, ".", alpha=0.5, label="data")
for dg, c in [(1, "C1"), (3, "C2"), (9, "C3")]:
    ax.plot(xs, np.vander(xs, dg + 1, increasing=True) @ np.linalg.lstsq(np.vander(x, dg + 1, increasing=True), y, rcond=None)[0], c, label=f"degree {dg}")
ax.set_xlabel("x"); ax.set_ylabel("y"); ax.legend(); ax.set_title("Under-fitting (1), correct fit (3), over-fitting (9)")
fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "fig4c_fits.png"), dpi=200); plt.close(fig)
print("\nTask 4 complete.")
