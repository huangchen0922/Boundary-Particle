from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
df = pd.read_csv(root / "results" / "sem_particles_all.csv")
d = df["d_feret_px"].to_numpy()
x = np.log(d)

mu, sd = x.mean(), x.std(ddof=1)
print(f"N={len(d)}  d_g={np.exp(mu):.2f} px  sigma_g={np.exp(sd):.4f}")
z = (x - mu) / sd
print(f"skewness of ln d = {np.mean(z**3):.3f}  (0 = symmetric)")
print(f"excess kurtosis of ln d = {np.mean(z**4) - 3:.3f}  (0 = normal)")

grid = np.linspace(x.min() - 0.3, x.max() + 0.3, 400)
h = 1.06 * sd * len(x) ** -0.2
kde = np.exp(-0.5 * ((grid[:, None] - x[None, :]) / h) ** 2).sum(axis=1) / (len(x) * h * np.sqrt(2 * np.pi))

candidates = np.array([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000])
ticks = candidates[(candidates >= d.min()) & (candidates <= d.max())]

fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.hist(x, bins=15, density=True, color="lightsteelblue", edgecolor="white", label="PSD histogram (15 bins)")
ax.plot(grid, kde, "k--", label="KDE")
ax.set_xticks(np.log(ticks))
ax.set_xticklabels(ticks)
ax.set_xlabel("Feret diameter (px, log scale)")
ax.set_ylabel("density of ln(Feret)")
ax.set_title("15 bins")
ax.legend()
plt.tight_layout()
plt.savefig(root / "results" / "psd_fit.png", dpi=150)
print("Saved results/psd_fit.png")
