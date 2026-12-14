"""
PUSL2098 Coursework C1 - Task 2: Calculus and Optimisation
2a. Convexity of logistic regression (gradient, Hessian, numerical checks)
2b. Newton's method vs gradient descent on an ill-conditioned quadratic
2c. Equality- and inequality-constrained optimisation (KKT)
Run: python task2_optimisation.py
"""
import os
import numpy as np
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
rng = np.random.default_rng(SEED)
FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(FIG_DIR, exist_ok=True)
np.set_printoptions(precision=4, suppress=True)

sigmoid = lambda z: 1.0 / (1.0 + np.exp(-z))

# ---------------------------------------------------------------------------
# 2a. Logistic regression convexity
# ---------------------------------------------------------------------------
print("=" * 70); print("2a. LOGISTIC REGRESSION CONVEXITY"); print("=" * 70)
n, dd = 200, 4
X = rng.standard_normal((n, dd))
w_gen = np.array([1.5, -2.0, 1.0, 0.5])
y = (rng.uniform(size=n) < sigmoid(X @ w_gen)).astype(float)

def nll(w):
    z = X @ w
    return np.sum(np.logaddexp(0, z) - y * z)          # stable negative log-likelihood

def grad(w):  return X.T @ (sigmoid(X @ w) - y)
def hess(w):
    s = sigmoid(X @ w); return X.T @ (X * (s * (1 - s))[:, None])

w0 = rng.standard_normal(dd)
eps = 1e-6
g_fd = np.array([(nll(w0 + eps * e) - nll(w0 - eps * e)) / (2 * eps) for e in np.eye(dd)])
print("gradient  analytic:", grad(w0)); print("gradient  finite-diff:", g_fd)
print(f"max |difference| = {np.max(np.abs(grad(w0) - g_fd)):.2e}")
H_fd = np.array([(grad(w0 + eps * e) - grad(w0 - eps * e)) / (2 * eps) for e in np.eye(dd)])
print(f"Hessian   max |analytic - finite-diff| = {np.max(np.abs(hess(w0) - H_fd)):.2e}")

min_eig = min(np.linalg.eigvalsh(hess(3 * rng.standard_normal(dd))).min() for _ in range(2000))
print(f"smallest Hessian eigenvalue over 2000 random w: min = {min_eig:.3e}  (>= 0 => PSD)")
print(f"rank(X) = {np.linalg.matrix_rank(X)} = d  =>  strictly convex")

viol = 0
for _ in range(5000):
    a, b = 3 * rng.standard_normal(dd), 3 * rng.standard_normal(dd); t = rng.uniform()
    if nll(t * a + (1 - t) * b) > t * nll(a) + (1 - t) * nll(b) + 1e-9: viol += 1
print(f"convexity-inequality violations in 5000 random segments: {viol}")

sols = np.array([minimize(nll, 3 * rng.standard_normal(dd), jac=grad, method="BFGS",
                          options={"gtol": 1e-10}).x for _ in range(5)])
print("minimisers from 5 random starts:\n", sols)
print(f"max spread between minimisers = {np.max(np.ptp(sols, axis=0)):.2e}")

# Figure 4: NLL along random lines
fig, ax = plt.subplots(figsize=(7, 4)); t = np.linspace(-3, 3, 200)
for _ in range(6):
    a, b = rng.standard_normal(dd), rng.standard_normal(dd)
    ax.semilogy(t, [nll(a + ti * b) for ti in t])
ax.set_xlabel("t"); ax.set_ylabel(r"$J(a+tb)$"); ax.grid(alpha=0.3)
ax.set_title("Logistic NLL along random lines in weight space is convex")
fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "fig2a_convexity.png"), dpi=200); plt.close(fig)

# ---------------------------------------------------------------------------
# 2b. Newton vs gradient descent
# ---------------------------------------------------------------------------
print("\n" + "=" * 70); print("2b. NEWTON VS GRADIENT DESCENT ON AN ILL-CONDITIONED QUADRATIC"); print("=" * 70)
A = np.diag([1.0, 100.0]); w0 = np.array([10.0, 1.0])
w_newton = w0 - np.linalg.solve(A, A @ w0)
print("Newton after 1 step:", w_newton, " ||w|| =", np.linalg.norm(w_newton))

def run_gd(alpha, tol=1e-6, max_it=10**6):
    w = w0.copy(); hist = [np.linalg.norm(w)]
    while hist[-1] > tol and len(hist) < max_it:
        w = w - alpha * (A @ w); hist.append(np.linalg.norm(w))
    return hist
alpha = 2 / 101; rho = 99 / 101
hist = run_gd(alpha)
print(f"alpha* = 2/101 = {alpha:.6f},  rho = 99/101 = {rho:.6f}")
print(f"gradient descent needed {len(hist)-1} iterations to reach ||w|| < 1e-6")
k_pred = int(np.ceil(np.log(1e-6 / np.linalg.norm(w0)) / np.log(rho)))
print(f"predicted by rho^k ||w0|| < 1e-6 : k >= {k_pred}")
for a_ in [0.005, 0.010, 0.015]:
    print(f"  step {a_:.3f}: {len(run_gd(a_))-1} iterations")

fig, ax = plt.subplots(figsize=(7, 4))
ax.semilogy(hist, label=rf"Gradient descent ($\alpha$=2/101, {len(hist)-1} its)")
ax.semilogy([0, 1], [np.linalg.norm(w0), max(np.linalg.norm(w_newton), 1e-16)], "r-o", label="Newton (1 iteration)")
ax.axhline(1e-6, color="gray", ls=":", label=r"tolerance $10^{-6}$")
ax.set_xlabel("iteration"); ax.set_ylabel(r"$\|w_k\|$ (log scale)")
ax.set_title(r"Convergence on $f(w)=\frac{1}{2} w^TAw$, $A$=diag(1,100)")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "fig2b_convergence.png"), dpi=200); plt.close(fig)

# ---------------------------------------------------------------------------
# 2c. Constrained optimisation and KKT
# ---------------------------------------------------------------------------
print("\n" + "=" * 70); print("2c. CONSTRAINED OPTIMISATION AND KKT"); print("=" * 70)
Am = rng.standard_normal((2, 4)); bm = rng.standard_normal(2)
x_star = Am.T @ np.linalg.solve(Am @ Am.T, bm)
print(f"constraint residual ||A x* - b|| = {np.linalg.norm(Am @ x_star - bm):.3e}")
print(f"||x* - pinv(A) b|| = {np.linalg.norm(x_star - np.linalg.pinv(Am) @ bm):.3e}")
null_dir = (np.eye(4) - np.linalg.pinv(Am) @ Am) @ rng.standard_normal(4)
print(f"||x*|| = {np.linalg.norm(x_star):.4f}  <  ||other feasible x|| = {np.linalg.norm(x_star + null_dir):.4f}")

f = lambda x: (x[0] - 2) ** 2 + (x[1] - 1) ** 2
res = minimize(f, [0, 0], method="SLSQP", constraints=[{"type": "ineq", "fun": lambda x: 2 - x[0] - x[1]}])
x_kkt = np.array([1.5, 0.5]); mu = 1.0
print("SLSQP solution matches x*:", np.allclose(res.x, x_kkt, atol=1e-6))
print("SLSQP solution:", res.x, " objective:", res.fun)
print("analytic KKT point:", x_kkt, " mu =", mu)
print("stationarity (x1):", 2 * (x_kkt[0] - 2) + mu, " (x2):", 2 * (x_kkt[1] - 1) + mu)
print("primal feasibility g(x) =", x_kkt.sum() - 2, "; complementary slackness mu*g =", mu * (x_kkt.sum() - 2))
print("objective at KKT point:", f(x_kkt), "(= 0.5)")

fig, ax = plt.subplots(figsize=(6.5, 5.5))
g1, g2 = np.meshgrid(np.linspace(-1, 4, 300), np.linspace(-1.5, 3, 300))
ax.contour(g1, g2, (g1 - 2) ** 2 + (g2 - 1) ** 2, levels=[0.25, 1, 2.25, 4, 6.25, 9], cmap="Blues_r")
xs = np.linspace(-1, 4, 10)
ax.plot(xs, 2 - xs, "k-", lw=2, label=r"$x_1+x_2=2$")
ax.fill_between(xs, -1.5, 2 - xs, color="green", alpha=0.1, label="feasible region")
ax.plot(2, 1, "r*", ms=16, label="unconstrained min (2,1)")
ax.plot(*x_kkt, "go", ms=10, label="KKT solution (1.5, 0.5)")
ax.annotate("", xy=x_kkt, xytext=(2, 1), arrowprops=dict(arrowstyle="->", color="red"))
ax.set_xlim(-1, 4); ax.set_ylim(-1.5, 3); ax.set_xlabel(r"$x_1$"); ax.set_ylabel(r"$x_2$")
ax.set_title("KKT solution = projection onto the half-space"); ax.legend(loc="upper right")
fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "fig2c_kkt.png"), dpi=200); plt.close(fig)
print("\nTask 2 complete.")
