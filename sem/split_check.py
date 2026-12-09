from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
df = pd.read_csv(root / "results" / "sem_particles_all.csv")

def kde(x, grid):
    h = 1.06 * x.std(ddof=1) * len(x) ** -0.2
    return np.exp(-0.5 * ((grid[:, None] - x[None, :]) / h) ** 2).sum(axis=1) / (len(x) * h * np.sqrt(2 * np.pi))

allx = np.log(df["d_eq_um"].to_numpy())
grid = np.linspace(allx.min() - 0.3, allx.max() + 0.3, 400)
ticks = np.array([0.1, 0.2, 0.5, 1, 2, 5])

fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, (name, g) in zip(axes, [("agg", df[df["series"] == "agg"]),
                                ("CEP", df[df["series"] == "CEP"]),
                                ("ALL", df)]):
    x = np.log(g["d_eq_um"].to_numpy())
    z = (x - x.mean()) / x.std(ddof=1)
    print(f"{name}: N={len(x)} d_g={np.exp(x.mean()):.3f} sigma_g={np.exp(x.std(ddof=1)):.3f} "
          f"skew={np.mean(z**3):.3f} ex_kurt={np.mean(z**4)-3:.3f}")
    ax.hist(x, bins=15, density=True, color="lightsteelblue", edgecolor="white")
    ax.plot(grid, kde(x, grid), "k--", label="KDE")
    ax.set_xticks(np.log(ticks))
    ax.set_xticklabels(ticks)
    ax.set_xlabel("d_eq (um, log scale)")
    ax.set_title(f"{name} (N={len(x)})")
    ax.legend()
axes[0].set_ylabel("density of ln(d)")
plt.tight_layout()
plt.savefig(root / "results" / "psd_split.png", dpi=150)
print("Saved results/psd_split.png")