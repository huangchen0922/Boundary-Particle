from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
df = pd.read_csv(root / "results" / "sem_particles_all.csv")

d = df["d_feret_px"].to_numpy()
is_b = df["boundary"].to_numpy().astype(bool)
N = len(d)
ln = np.log(d)
dg, sg = np.exp(ln.mean()), np.exp(ln.std(ddof=1))

N_BINS = 15
bins = np.logspace(np.log10(d.min()), np.log10(d.max()), N_BINS + 1)
n_in, _ = np.histogram(d[~is_b], bins=bins)
n_b, _ = np.histogram(d[is_b], bins=bins)
centers = np.sqrt(bins[:-1] * bins[1:])
widths = np.diff(bins)

dens_in = n_in / (N * widths)
dens_b = n_b / (N * widths)
total = dens_in + dens_b

fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(bins[:-1], dens_in, width=widths, align="edge", edgecolor="black",
       label="interior particles")
ax.bar(bins[:-1], dens_b, width=widths, align="edge", bottom=dens_in, edgecolor="black",
       color="tab:orange", label="boundary particles")

for x, t, b in zip(centers, total, n_b):
    if b > 0:
        ax.text(x, t + total.max() * 0.01, f"({b})", ha="center", va="bottom", fontsize=9)

ax.set_xscale("log")
ax.set_ylim(0, total.max() * 1.12)
ax.set_xlabel("Feret diameter (px)")
ax.set_ylabel("Density (1/px)")
ax.set_title(f"SEM PSD: N={N}, d_g={dg:.1f} px, sigma_g={sg:.2f}  (number in brackets = boundary particles)",
             fontsize=10)
ax.legend()
fig.tight_layout()
fig.savefig(root / "results" / "psd_labeled.png", dpi=200)

for lo, hi, a, b, t in zip(bins[:-1], bins[1:], n_in + n_b, n_b, total):
    print(f"{lo:.1f} - {hi:.1f} px: {a} particles (boundary: {b}), density {t:.5f} per px")
print("Saved results/psd_labeled.png")
