"""
PUSL2098 Coursework C1 - Task 5: Numerical Methods and Stability
5a. Catastrophic cancellation in (1-cos x)/x^2 and a stable softmax
5b. Composite trapezoidal rule and Richardson extrapolation for int_0^1 exp(-x^2) dx
Run: python task5_numerical.py
"""
import os, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import erf

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

print("=" * 70); print("5a. CATASTROPHIC CANCELLATION AND STABLE SOFTMAX"); print("=" * 70)
naive = lambda x: (1 - np.cos(x)) / x**2
stable = lambda x: 2 * np.sin(x / 2) ** 2 / x**2
x0 = 1e-8
print(f"cos(1e-8) == 1.0 in double precision: {np.cos(x0) == 1.0}")
print(f"naive  f(1e-8) = {naive(x0)}")
print(f"stable f(1e-8) = {stable(x0):.12f}   (exact limit = 0.5)")
print(f"relative error of naive formula at selected x:")
for e in (-1, -2, -4, -6, -8):
    x = 10.0**e; print(f"  x=1e{e:+03d}: naive={naive(x):.12f}  stable={stable(x):.12f}  rel.err(naive)={abs(naive(x)-stable(x))/stable(x):.2e}")
xs = np.logspace(-8, 0, 600)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
axes[0].semilogx(xs, naive(xs), label=r"naive $(1-\cos x)/x^2$"); axes[0].semilogx(xs, stable(xs), "--", label=r"stable $2\sin^2(x/2)/x^2$")
axes[0].set_xlabel("x"); axes[0].set_ylabel("f(x)"); axes[0].set_title("Naive formula collapses for small x"); axes[0].legend()
axes[1].loglog(xs, np.abs(naive(xs) - stable(xs)) / stable(xs) + 1e-17); axes[1].set_xlabel("x")
axes[1].set_ylabel("relative error (vs stable form)"); axes[1].set_title("Relative error of the naive formula"); axes[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "fig5a_cancellation.png"), dpi=200); plt.close(fig)

def softmax_naive(z): e = np.exp(z); return e / e.sum()
def softmax_stable(z): e = np.exp(z - z.max()); return e / e.sum()
z = np.array([1000.0, 1001.0, 1002.0])
print(f"\nlargest double = {np.finfo(float).max:.3e};  exp(709.78) is the overflow threshold")
with np.errstate(all="ignore"): print("naive  softmax(z) =", softmax_naive(z))
print("stable softmax(z) =", np.round(softmax_stable(z), 4), " sum =", softmax_stable(z).sum())
print("shift invariance: softmax(z) == softmax(z - 1000):", np.allclose(softmax_stable(z), softmax_stable(z - 1000)))

print("\n" + "=" * 70); print("5b. TRAPEZOIDAL RULE AND RICHARDSON EXTRAPOLATION"); print("=" * 70)
f = lambda x: np.exp(-x**2); ref = math.sqrt(math.pi) / 2 * math.erf(1)
def trap(n): x = np.linspace(0, 1, n + 1); h = 1 / n; return h * (f(x).sum() - 0.5 * (f(x[0]) + f(x[-1])))
T4, T8 = trap(4), trap(8)
print(f"reference value (sqrt(pi)/2)*erf(1) = {ref:.10f}")
print(f"T4 = {T4:.6f}  abs.err = {abs(T4-ref):.3e}\nT8 = {T8:.6f}  abs.err = {abs(T8-ref):.3e}")
print(f"error ratio err(T4)/err(T8) = {abs(T4-ref)/abs(T8-ref):.4f}  (~4 => O(h^2))")
R22 = T8 + (T8 - T4) / 3
print(f"R22 = {R22:.6f}  abs.err = {abs(R22-ref):.3e}")
print(f"improvement factor over T8: {abs(T8-ref)/abs(R22-ref):.1f}x")
ns = [2, 4, 8, 16, 32, 64, 128, 256]; Tn = [trap(n) for n in ns]
Rn = [Tn[i] + (Tn[i] - Tn[i - 1]) / 3 for i in range(1, len(ns))]
print(f"\n{'n':>4} {'err(T_n)':>12} {'err(R from n/2)':>16}")
for i, n in enumerate(ns): print(f"{n:4d} {abs(Tn[i]-ref):12.3e} " + (f"{abs(Rn[i-1]-ref):16.3e}" if i else f"{'-':>16}"))
slope = np.polyfit(np.log(ns), np.log([abs(t - ref) for t in Tn]), 1)[0]
print(f"estimated order of the trapezoidal rule (log-log slope) = {slope:.3f}")
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.loglog(ns, [abs(t - ref) for t in Tn], "o-", label=r"trapezoid $T_n$ (order 2)")
ax.loglog(ns[1:], [abs(r - ref) for r in Rn], "s-", label="Richardson $R$ (order 4)")
ax.loglog(ns, [abs(Tn[0] - ref) * (ns[0] / n) ** 2 for n in ns], "k:", label=r"$O(h^2)$ reference")
ax.set_xlabel("number of sub-intervals n"); ax.set_ylabel("absolute error"); ax.legend(); ax.grid(alpha=0.3, which="both")
ax.set_title(r"Quadrature of $\int_0^1 e^{-x^2}dx$")
fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "fig5b_quadrature.png"), dpi=200); plt.close(fig)
print("\nTask 5 complete.")
