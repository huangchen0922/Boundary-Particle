from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
folder = root / "images" / "SEM" / "probe1"
out_dir = root / "results"
out_dir.mkdir(exist_ok=True)

BAR_UM = 4.0
H_EFF = 704  # image area height without the info bar


def scale_bar_px(tif):
    a = np.array(Image.open(tif).convert("L"))
    best = 0
    for y in range(704, a.shape[0]):
        row = np.append(a[y, :390] < 60, False)
        start = None
        for i, v in enumerate(row):
            if v and start is None:
                start = i
            elif not v and start is not None:
                best = max(best, i - start)
                start = None
    return best


def lognormal_stats(d):
    ln = np.log(d)
    return float(np.exp(ln.mean())), float(np.exp(ln.std(ddof=1)))


frames = []
for csv in sorted(folder.glob("CEP*_Results.csv")):
    tif = csv.with_name(csv.name.replace("_Results.csv", ".tif"))
    W, _ = Image.open(tif).size
    df = pd.read_csv(csv, index_col=0)
    bar_px = scale_bar_px(tif)
    r = np.sqrt(df["Area"] / np.pi)
    gap = np.minimum.reduce([df["X"] - r, W - df["X"] - r, df["Y"] - r, H_EFF - df["Y"] - r])
    df["image"] = tif.stem
    df["series"] = "agg" if "agg" in tif.stem else "CEP"
    df["bar_px"] = bar_px
    df["d_eq_um"] = 2 * r * BAR_UM / bar_px
    df["edge_gap_px"] = gap
    df["boundary"] = gap <= 0
    frames.append(df)

all_df = pd.concat(frames, ignore_index=True)
print("Distinct scale bar lengths (px):", sorted(all_df["bar_px"].unique()))

per_image = all_df.groupby("image").agg(
    n=("boundary", "size"), n_boundary=("boundary", "sum")).reset_index()
per_image["boundary_ratio"] = (per_image["n_boundary"] / per_image["n"]).round(3)

rows = []
for name, sub in [("agg", all_df[all_df.series == "agg"]),
                  ("CEP", all_df[all_df.series == "CEP"]),
                  ("ALL", all_df)]:
    dg, sg = lognormal_stats(sub["d_eq_um"].to_numpy())
    rows.append({"series": name, "n": len(sub), "n_boundary": int(sub["boundary"].sum()),
                 "boundary_ratio": round(sub["boundary"].mean(), 4),
                 "d_g_um": round(dg, 4), "sigma_g": round(sg, 4)})
summary = pd.DataFrame(rows)

print(per_image[per_image.n_boundary > 0].to_string(index=False))
print(summary.to_string(index=False))

all_df.to_csv(out_dir / "sem_particles_all.csv", index=False)
per_image.to_csv(out_dir / "exp1_per_image.csv", index=False)
summary.to_csv(out_dir / "exp1_summary.csv", index=False)

d = all_df["d_eq_um"]
bins = np.logspace(np.log10(d.min()), np.log10(d.max()), 16)
plt.figure(figsize=(7, 4.5))
plt.hist(d, bins=bins, edgecolor="black", label="all particles")
plt.hist(d[all_df["boundary"]], bins=bins, edgecolor="black", label="boundary particles")
plt.xscale("log")
plt.xlabel("Equivalent diameter (um)")
plt.ylabel("Particle count")
plt.legend()
plt.tight_layout()
plt.savefig(out_dir / "exp1_psd.png", dpi=200)
print("Saved results to", out_dir)