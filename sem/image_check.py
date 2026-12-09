from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
df = pd.read_csv(root / "results" / "sem_particles_all.csv")

g = df.groupby(["series", "image"])["d_eq_um"].agg(
    n="size", d_g=lambda s: np.exp(np.log(s).mean())).reset_index()

fig, ax = plt.subplots(figsize=(6, 4.5))
for name, c in [("agg", "tab:blue"), ("CEP", "tab:orange")]:
    s = g[g["series"] == name]
    ax.scatter(s["n"], s["d_g"], label=name, color=c)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("particles per image (n)")
ax.set_ylabel("per-image d_g (um)")
ax.legend()
plt.tight_layout()
plt.savefig(root / "results" / "n_vs_dg.png", dpi=150)
print("Saved results/n_vs_dg.png")