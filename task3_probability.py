"""
PUSL2098 Coursework C1 - Task 3: Probability and Statistics
3a. Poisson-Gamma conjugate inference (MLE, MAP, posterior mean)
3b. Regression as probabilistic inference (OLS = MLE, ridge = MAP)
3c. EM for a two-component 1-D Gaussian mixture
Run: python task3_probability.py
"""
import os
import numpy as np
from scipy import stats
from sklearn.mixture import GaussianMixture
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
rng = np.random.default_rng(SEED)
FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(FIG_DIR, exist_ok=True)
np.set_printoptions(precision=4, suppress=True)

# ---------------------------------------------------------------------------
# 3a. Poisson-Gamma
# ---------------------------------------------------------------------------
print("=" * 70); print("3a. POISSON-GAMMA CONJUGATE INFERENCE"); print("=" * 70)
true_rate, a0, b0 = 4.2, 2.0, 0.5
counts = rng.poisson(true_rate, 1000)
print(f"true rate = {true_rate}, prior Gamma({a0}, {b0}), prior mean = {a0/b0}")
print(f"{'N':>6} {'MLE':>8} {'MAP':>8} {'post.mean':>10} {'weight N/(b+N)':>15}")
Ns = [1, 2, 5, 10, 20, 50, 100, 500, 1000]; rows = []
for n in Ns:
    S = counts[:n].sum(); mle = S / n
    mapp = (a0 + S - 1) / (b0 + n); pm = (a0 + S) / (b0 + n); wgt = n / (b0 + n)
    assert np.isclose(pm, wgt * mle + (1 - wgt) * a0 / b0)          # weighted-average identity
    rows.append((n, mle, mapp, pm, wgt))
    print(f"{n:6d} {mle:8.4f} {mapp:8.4f} {pm:10.4f} {wgt:15.4f}")
# grid check of the posterior
lam_grid = np.linspace(0.01, 12, 20000); n = 20; S = counts[:n].sum()
logp = stats.poisson.logpmf(counts[:n][:, None], lam_grid).sum(0) + stats.gamma.logpdf(lam_grid, a0, scale=1 / b0)
post = np.exp(logp - logp.max()); post /= np.trapezoid(post, lam_grid)
print("max |grid posterior - Gamma(a0+S, b0+N) density| (N=20) =",
      f"{np.max(np.abs(post - stats.gamma.pdf(lam_grid, a0 + S, scale=1 / (b0 + n)))):.2e}")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8)); ax = axes[0]
lg = np.linspace(0, 10, 400)
ax.plot(lg, stats.gamma.pdf(lg, a0, scale=1 / b0), "k--", label=f"prior Gamma({a0:.0f}, {b0})")
for n in [5, 20, 100]:
    ax.plot(lg, stats.gamma.pdf(lg, a0 + counts[:n].sum(), scale=1 / (b0 + n)), label=f"posterior, N={n}")
ax.axvline(true_rate, color="r", ls=":", label="true rate"); ax.set_xlabel(r"$\lambda$"); ax.set_ylabel("density")
ax.set_title("Prior and posteriors"); ax.legend(fontsize=7)
ax = axes[1]; r = np.array(rows)
ax.semilogx(r[:, 0], r[:, 1], "o-", label="MLE"); ax.semilogx(r[:, 0], r[:, 3], "s-", label="posterior mean")
ax.semilogx(r[:, 0], r[:, 2], "^-", label="MAP"); ax.axhline(true_rate, color="r", ls=":", label="true rate")
ax.axhline(a0 / b0, color="gray", ls="--", label="prior mean"); ax.set_xlabel("sample size N"); ax.set_ylabel("estimate")
ax.set_title("Prior influence vanishes as N grows"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "fig3a_poisson_gamma.png"), dpi=200); plt.close(fig)

# ---------------------------------------------------------------------------
# 3b. Regression: MLE = OLS, MAP = ridge
# ---------------------------------------------------------------------------
print("\n" + "=" * 70); print("3b. REGRESSION AS PROBABILISTIC INFERENCE"); print("=" * 70)
N, d, sigma, tau = 60, 4, 0.5, 1.0
X = rng.standard_normal((N, d)); w_true = np.array([1.2, -0.7, 0.4, 2.0])
y = X @ w_true + sigma * rng.standard_normal(N)
w_ols = np.linalg.solve(X.T @ X, X.T @ y)
from scipy.optimize import minimize
nll = lambda w: np.sum((y - X @ w) ** 2) / (2 * sigma**2)
w_mle = minimize(nll, np.zeros(d), method="BFGS", options={"gtol": 1e-10}).x
print(f"||w_MLE(numerical) - w_OLS|| = {np.linalg.norm(w_mle - w_ols):.2e}")
lam = sigma**2 / (N * tau**2)
w_ridge = np.linalg.solve(X.T @ X + N * lam * np.eye(d), X.T @ y)
nlp = lambda w: nll(w) + np.sum(w**2) / (2 * tau**2)
w_map = minimize(nlp, np.zeros(d), method="BFGS", options={"gtol": 1e-10}).x
print(f"lambda = sigma^2/(N tau^2) = {lam:.6f}")
print(f"||w_MAP(numerical) - w_ridge|| = {np.linalg.norm(w_map - w_ridge):.2e}")
print("w_OLS  =", w_ols); print("w_ridge=", w_ridge); print("w_true =", w_true)
print(f"||w_OLS|| = {np.linalg.norm(w_ols):.4f} > ||w_ridge|| = {np.linalg.norm(w_ridge):.4f}")
taus = np.logspace(-2, 1.3, 200); norms = []
for t_ in taus:
    l_ = sigma**2 / (N * t_**2); norms.append(np.linalg.norm(np.linalg.solve(X.T @ X + N * l_ * np.eye(d), X.T @ y)))
fig, ax = plt.subplots(figsize=(7, 4)); ax.semilogx(taus, norms, label=r"$\|w_{MAP}\|$")
ax.axhline(np.linalg.norm(w_ols), color="r", ls="--", label=r"$\|w_{OLS}\|$ ($\tau\to\infty$)")
ax.set_xlabel(r"prior standard deviation $\tau$"); ax.set_ylabel("coefficient norm"); ax.legend(); ax.grid(alpha=0.3)
ax.set_title(r"Weaker prior (larger $\tau$) $\Rightarrow$ smaller $\lambda$ $\Rightarrow$ MAP $\to$ OLS")
fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "fig3b_map_ols.png"), dpi=200); plt.close(fig)

# ---------------------------------------------------------------------------
# 3c. EM for a 2-component Gaussian mixture
# ---------------------------------------------------------------------------
print("\n" + "=" * 70); print("3c. EM FOR A TWO-COMPONENT GAUSSIAN MIXTURE"); print("=" * 70)
Nm = 500
z = rng.uniform(size=Nm) < 0.4
x = np.where(z, rng.normal(-2, 1.0, Nm), rng.normal(3, 1.5, Nm))
print(f"data: N={Nm}, true pi=[0.4 0.6], mu=[-2. 3.], variances=[1. 2.25]")
pi = np.array([0.5, 0.5]); mu = np.array([-1.0, 2.0]); var = np.array([1.0, 1.0])
npdf = lambda x, m, v: np.exp(-(x - m) ** 2 / (2 * v)) / np.sqrt(2 * np.pi * v)
ll_hist = []
for it in range(500):
    dens = pi * npdf(x[:, None], mu, var)                      # E-step
    ll = np.log(dens.sum(1)).sum(); ll_hist.append(ll)
    R = dens / dens.sum(1, keepdims=True)
    Nk = R.sum(0); pi = Nk / Nm                                 # M-step
    mu = (R * x[:, None]).sum(0) / Nk
    var = (R * (x[:, None] - mu) ** 2).sum(0) / Nk
    if it > 0 and abs(ll_hist[-1] - ll_hist[-2]) < 1e-8: break
print(f"converged after {len(ll_hist)} iterations (stop when log-lik changes by < 1e-08)")
order = np.argsort(mu); pi, mu, var = pi[order], mu[order], var[order]
print("estimated pi =", pi, " (true [0.4 0.6])"); print("estimated mu =", mu, " (true [-2.  3.])")
print("estimated var =", var, " (true [1.  2.25])")
inc = np.diff(ll_hist)
print(f"final log-likelihood = {ll_hist[-1]:.4f}")
print("log-likelihood non-decreasing at every iteration:", bool(np.all(inc >= -1e-9)), f"(min increment = {inc.min():.2e})")
print("iterations to recover 99% of the total improvement:", int(np.argmax((np.array(ll_hist) - ll_hist[0]) >= 0.99 * (ll_hist[-1] - ll_hist[0])) + 1))
gm = GaussianMixture(2, random_state=0, tol=1e-10, max_iter=1000).fit(x[:, None]); o = np.argsort(gm.means_.ravel())
print("scikit-learn check: means", gm.means_.ravel()[o], "variances", gm.covariances_.ravel()[o])

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6)); xs = np.linspace(-6, 9, 400)
axes[0].hist(x, bins=40, density=True, color="gray", alpha=0.6, label="data")
axes[0].plot(xs, sum(p * npdf(xs, m, v) for p, m, v in zip(pi, mu, var)), "r", label="fitted mixture")
for j, c in enumerate(["C0", "C2"]):
    axes[0].plot(xs, pi[j] * npdf(xs, mu[j], var[j]), "--", color=c, label=f"component {j+1}")
axes[0].set_xlabel("x"); axes[0].set_ylabel("density"); axes[0].set_title("EM fit to the data"); axes[0].legend(fontsize=7)
axes[1].plot(range(1, len(ll_hist) + 1), ll_hist, ".-"); axes[1].set_xlabel("iteration"); axes[1].set_ylabel("log-likelihood")
axes[1].set_title("Log-likelihood increases monotonically")
fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "fig3c_em.png"), dpi=200); plt.close(fig)
print("\nTask 3 complete.")
