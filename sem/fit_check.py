from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
df = pd.read_csv(root / "results" / "sem_particles_all.csv")
d = df["d_eq_um"].to_numpy()
x = np.log(d)

mu, sd = x.mean(), x.std(ddof=1)
print(f"N={len(d)}  d_g={np.exp(mu):.4f} um  sigma_g={np.exp(sd):.4f}")
z = (x - mu) / sd
print(f"skewness of ln d = {np.mean(z**3):.3f}  (0 = symmetric)")
print(f"excess kurtosis of ln d = {np.mean(z**4) - 3:.3f}  (0 = normal)")

grid = np.linspace(x.min() - 0.3, x.max() + 0.3, 400)
fit = np.exp(-0.5 * ((grid - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
h = 1.06 * sd * len(x) ** -0.2  # Silverman bandwidth
kde = np.exp(-0.5 * ((grid[:, None] - x[None, :]) / h) ** 2).sum(axis=1) / (len(x) * h * np.sqrt(2 * np.pi))

fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, nb in zip(axes, [10, 15, 25]):
    ax.hist(x, bins=nb, density=True, color="lightsteelblue", edgecolor="white")
    ax.plot(grid, fit, "r-", label="lognormal fit")
    ax.plot(grid, kde, "k--", label="KDE")
    ticks = np.array([0.1, 0.2, 0.5, 1, 2, 5])
    ax.set_xticks(np.log(ticks))
    ax.set_xticklabels(ticks)
    ax.set_xlabel("d_eq (um, log scale)")
    ax.set_title(f"{nb} bins")
    ax.legend()
axes[0].set_ylabel("density of ln(d)")
plt.tight_layout()
plt.savefig(root / "results" / "psd_fit.png", dpi=150)
print("Saved results/psd_fit.png")