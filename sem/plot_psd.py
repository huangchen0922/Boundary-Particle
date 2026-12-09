from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
df = pd.read_csv(root / "results" / "sem_particles_all.csv")

d = df["d_eq_um"].to_numpy()
is_b = df["boundary"].to_numpy().astype(bool)
ln = np.log(d)
dg, sg = np.exp(ln.mean()), np.exp(ln.std(ddof=1))

N_BINS = 15  # number of bars; change to 10 or 12 for fewer, wider bars
bins = np.logspace(np.log10(d.min()), np.log10(d.max()), N_BINS + 1)
n_in, _ = np.histogram(d[~is_b], bins=bins)
n_b, _ = np.histogram(d[is_b], bins=bins)
centers = np.sqrt(bins[:-1] * bins[1:])
widths = np.diff(bins)
total = n_in + n_b

fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(bins[:-1], n_in, width=widths, align="edge", edgecolor="black",
       label="interior particles")
ax.bar(bins[:-1], n_b, width=widths, align="edge", bottom=n_in, edgecolor="black",
       color="tab:orange", label="boundary particles")

for x, t, b in zip(centers, total, n_b):
    if t > 0:
        label = str(t) if b == 0 else f"{t}\n({b})"
        ax.text(x, t + total.max() * 0.01, label, ha="center", va="bottom", fontsize=9)

ax.set_xscale("log")
ax.set_ylim(0, total.max() * 1.18)
ax.set_xlabel("Equivalent diameter (um)")
ax.set_ylabel("Particle count")
ax.set_title(f"SEM PSD: N={len(d)}, d_g={dg:.2f} um, sigma_g={sg:.2f}  (number in brackets = boundary particles)",
             fontsize=10)
ax.legend()
fig.tight_layout()
fig.savefig(root / "results" / "psd_labeled.png", dpi=200)

for lo, hi, t, b in zip(bins[:-1], bins[1:], total, n_b):
    print(f"{lo:.3f} - {hi:.3f} um: {t} particles (boundary: {b})")
print("Saved results/psd_labeled.png")