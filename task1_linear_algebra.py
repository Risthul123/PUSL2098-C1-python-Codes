"""
PUSL2098 Coursework C1 - Task 1: Linear Algebra and Representation
1a. Ridge regression: closed form, invertibility when X^T X is singular
1b. SVD view of ridge: shrinkage factors f_i = s_i^2 / (s_i^2 + N*lam), pseudo-inverse
1c. Numerical SVD of A and best rank-1 approximation (Eckart-Young)
Run: python task1_linear_algebra.py   (figures are written to ../figures)
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42                                   # fixed seed for reproducibility
rng = np.random.default_rng(SEED)
FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(FIG_DIR, exist_ok=True)
np.set_printoptions(precision=4, suppress=True)

# ---------------------------------------------------------------------------
# 1a. Ridge regression with a singular X^T X (N < d)
# ---------------------------------------------------------------------------
print("=" * 70)
print("1a. RIDGE REGRESSION: DERIVATION CHECK AND INVERTIBILITY")
print("=" * 70)
N, d = 8, 12                                # N < d  =>  X^T X (d x d) has rank <= N < d
X = rng.standard_normal((N, d))
w_true = rng.standard_normal(d)
y = X @ w_true + 0.1 * rng.standard_normal(N)
lam = 0.05

XtX = X.T @ X
print(f"N = {N}, d = {d}, rank(X^T X) = {np.linalg.matrix_rank(XtX)} (< d, so singular)")
print(f"det(X^T X)               = {np.linalg.det(XtX):.3e}")
ev_plain = np.linalg.eigvalsh(XtX)
M = XtX + N * lam * np.eye(d)
ev_ridge = np.linalg.eigvalsh(M)
print(f"smallest eigenvalue of X^T X           = {ev_plain.min():.3e}")
print(f"smallest eigenvalue of X^T X + N*lam*I = {ev_ridge.min():.4f}  (>= N*lam = {N*lam:.4f})")
print(f"condition number of X^T X + N*lam*I   = {np.linalg.cond(M):.3f}")

# Closed-form ridge solution  w* = (X^T X + N lam I)^{-1} X^T y
w_closed = np.linalg.solve(M, X.T @ y)

# Independent check: minimise L(w) = (1/N)||Xw - y||^2 + lam ||w||^2 by gradient descent
def grad(w):
    return (2.0 / N) * X.T @ (X @ w - y) + 2 * lam * w

L_max = 2 * np.linalg.eigvalsh(XtX / N).max() + 2 * lam      # Lipschitz constant of gradient
w = np.zeros(d)
for _ in range(200000):
    g = grad(w)
    if np.linalg.norm(g) < 1e-12:
        break
    w -= g / L_max
print(f"||w_closed - w_gradient_descent|| = {np.linalg.norm(w_closed - w):.2e}")
print(f"gradient norm at closed-form w*   = {np.linalg.norm(grad(w_closed)):.2e}")

# Figure 1: eigenvalue spectrum before and after adding N*lam*I
fig, ax = plt.subplots(figsize=(7, 4))
idx = np.arange(1, d + 1)
ax.semilogy(idx, np.maximum(ev_plain[::-1], 1e-17), "o-", label=r"eig$(X^TX)$")
ax.semilogy(idx, ev_ridge[::-1], "s-", label=r"eig$(X^TX+N\lambda I)$")
ax.axhline(N * lam, color="gray", ls="--", label=r"$N\lambda$ (lower bound)")
ax.set_xlabel("eigenvalue index"); ax.set_ylabel("eigenvalue (log scale)")
ax.set_title(rf"Ridge removes singularity (N={N}, d={d}, $\lambda$={lam})")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "fig1a_eigenvalues.png"), dpi=200); plt.close(fig)

# ---------------------------------------------------------------------------
# 1b. SVD and the pseudo-inverse; ridge in terms of singular values
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("1b. SVD, PSEUDO-INVERSE AND RIDGE SHRINKAGE")
print("=" * 70)
U, s, Vt = np.linalg.svd(X, full_matrices=False)           # thin SVD
r = int(np.sum(s > 1e-10))
print(f"rank r = {r}; singular values = {s[:r]}")

# Minimum-norm least-squares solution  w = V Sigma^+ U^T y
s_plus = np.where(s > 1e-10, 1.0 / s, 0.0)
w_pinv = Vt.T @ (s_plus * (U.T @ y))
print(f"||w_svd - pinv(X) y||              = {np.linalg.norm(w_pinv - np.linalg.pinv(X) @ y):.2e}")
print(f"||X w_pinv - y|| (residual)        = {np.linalg.norm(X @ w_pinv - y):.2e}")

# Any other least-squares solution adds a null-space component and has a larger norm
z = rng.standard_normal(d)
w_other = w_pinv + (np.eye(d) - Vt.T @ Vt) @ z
print(f"||w_pinv|| = {np.linalg.norm(w_pinv):.4f}  <  ||w_other|| = {np.linalg.norm(w_other):.4f}")
print(f"   (same residual {np.linalg.norm(X @ w_other - y):.2e})")

# Ridge via singular values  w_lam = V diag(s/(s^2+N lam)) U^T y
w_svd_ridge = Vt.T @ ((s / (s**2 + N * lam)) * (U.T @ y))
print(f"||ridge (SVD form) - ridge (closed form)|| = {np.linalg.norm(w_svd_ridge - w_closed):.2e}")

print("\nShrinkage factors f_i for lam = 0.05:")
for i, (si, fi) in enumerate(zip(s, s**2 / (s**2 + N * lam)), 1):
    print(f"  i={i}: sigma={si:7.4f}  f={fi:.4f}")

# Figure 2: shrinkage factor curves
sig = np.logspace(-2, 1.6, 400)
fig, ax = plt.subplots(figsize=(7, 4))
for lam_ in [0.001, 0.01, 0.1, 1.0]:
    ax.semilogx(sig, sig**2 / (sig**2 + N * lam_), label=rf"$\lambda$={lam_}")
ax.set_xlabel(r"singular value $\sigma_i$"); ax.set_ylabel(r"shrinkage factor $f_i=\sigma_i^2/(\sigma_i^2+N\lambda)$")
ax.set_title("Ridge shrinks directions with small singular values")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "fig1b_shrinkage.png"), dpi=200); plt.close(fig)

# ---------------------------------------------------------------------------
# 1c. Numerical SVD of A and best rank-1 approximation
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("1c. NUMERICAL SVD OF A AND BEST RANK-1 APPROXIMATION")
print("=" * 70)
A = np.array([[2., 0.], [1., 1.], [0., 2.]])
print("A^T A =\n", A.T @ A)
print("eigenvalues of A^T A:", np.linalg.eigvalsh(A.T @ A)[::-1])
Ua, sa, Vta = np.linalg.svd(A)
print("singular values:", sa, "  (expected sqrt(6)=%.4f and 2)" % np.sqrt(6))
print("U =\n", Ua)
print("V =\n", Vta.T)

# Hand-derived factors from the report
u1 = np.array([1, 1, 1]) / np.sqrt(3); u2 = np.array([1, 0, -1]) / np.sqrt(2)
u3 = np.array([1, -2, 1]) / np.sqrt(6)
v1 = np.array([1, 1]) / np.sqrt(2);    v2 = np.array([1, -1]) / np.sqrt(2)
U_hand = np.column_stack([u1, u2, u3]); V_hand = np.column_stack([v1, v2])
S_hand = np.zeros((3, 2)); S_hand[0, 0] = np.sqrt(6); S_hand[1, 1] = 2.0
print("hand-derived U S V^T reproduces A:", np.allclose(U_hand @ S_hand @ V_hand.T, A))
print("U_hand orthonormal:", np.allclose(U_hand.T @ U_hand, np.eye(3)))

A1 = sa[0] * np.outer(Ua[:, 0], Vta[0])
print("rank-1 approximation A1 =\n", A1)
print("A - A1 =\n", A - A1)
print(f"||A - A1||_F = {np.linalg.norm(A - A1):.6f}   sigma_2 = {sa[1]:.6f}")

# Eckart-Young check: no random rank-1 matrix does better
best_random = np.inf
for _ in range(20000):
    B = np.outer(rng.standard_normal(3), rng.standard_normal(2))
    B *= np.sum(A * B) / np.sum(B * B)       # optimal scaling of B toward A (projection)
    best_random = min(best_random, np.linalg.norm(A - B))
print(f"best of 20000 random rank-1 candidates (optimally scaled): {best_random:.4f} >= sigma_2 = {sa[1]:.4f}")

# Figure 3: heat maps of A, A1 and the residual
fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
for ax, M_, t in zip(axes, [A, A1, A - A1], ["A", r"$A_1$ (rank 1)", r"$A-A_1$"]):
    im = ax.imshow(M_, cmap="RdBu_r", vmin=-2, vmax=2)
    ax.set_title(t); ax.set_xticks([0, 1]); ax.set_yticks([0, 1, 2])
    for (i, j), v in np.ndenumerate(M_):
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=12)
fig.colorbar(im, ax=axes, shrink=0.8)
fig.savefig(os.path.join(FIG_DIR, "fig1c_lowrank.png"), dpi=200, bbox_inches="tight"); plt.close(fig)
print("\nTask 1 complete.")
