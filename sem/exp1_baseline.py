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

H_EFF = 704   # image area height without the info bar (px)
N_BINS = 15   # number of histogram bars


def lognormal_stats(d):
    """Geometric mean d_g and geometric standard deviation sigma_g."""
    ln = np.log(d)
    return float(np.exp(ln.mean())), float(np.exp(ln.std(ddof=1)))


def kde_density(d, grid):
    """Gaussian KDE computed on ln(d), converted to a density per pixel.
    If f(ln d) is the density of ln d, the density of d is f(ln d) / d."""
    x = np.log(d)
    h = 1.06 * x.std(ddof=1) * len(x) ** -0.2  # Silverman bandwidth
    gx = np.log(grid)
    f_ln = np.exp(-0.5 * ((gx[:, None] - x[None, :]) / h) ** 2).sum(axis=1) / (len(x) * h * np.sqrt(2 * np.pi))
    return f_ln / grid


frames = []
for csv in sorted(folder.glob("CEP*_Results.csv")):
    tif = csv.with_name(csv.name.replace("_Results.csv", ".tif"))
    W, _ = Image.open(tif).size
    df = pd.read_csv(csv, index_col=0)
    r = np.sqrt(df["Area"] / np.pi)  # area-equivalent radius (px), used only for the border test
    gap = np.minimum.reduce([df["X"] - r, W - df["X"] - r, df["Y"] - r, H_EFF - df["Y"] - r])
    df["image"] = tif.stem
    df["series"] = "agg" if "agg" in tif.stem else "CEP"
    df["d_feret_px"] = df["Feret"]  # max Feret diameter from the csv, in pixels (no unit conversion)
    df["edge_gap_px"] = gap
    df["boundary"] = gap <= 0
    frames.append(df)

all_df = pd.concat(frames, ignore_index=True)

# Sanity check: Feret should be in pixels, like Area. Feret / area-equivalent diameter is
# normally between 1 and about 2. A value far from that means Feret is in a different unit.
ratio = all_df["Feret"] / (2 * np.sqrt(all_df["Area"] / np.pi))
print("Feret (px) min / median / max:", round(all_df["Feret"].min(), 1),
      round(all_df["Feret"].median(), 1), round(all_df["Feret"].max(), 1))
print("Feret / area-equivalent diameter, median:", round(ratio.median(), 2))
if not 0.8 <= ratio.median() <= 2.5:
    print("WARNING: Feret does not look like pixels. Check the units in the csv before using the results.")

per_image = all_df.groupby("image").agg(
    n=("boundary", "size"), n_boundary=("boundary", "sum")).reset_index()
per_image["boundary_ratio_percent"] = (100 * per_image["n_boundary"] / per_image["n"]).round(2)

rows = []
for name, sub in [("agg", all_df[all_df.series == "agg"]),
                  ("CEP", all_df[all_df.series == "CEP"]),
                  ("ALL", all_df)]:
    dg, sg = lognormal_stats(sub["d_feret_px"].to_numpy())
    n_b = int(sub["boundary"].sum())
    rows.append({"series": name, "n_particles": len(sub), "n_boundary": n_b,
                 "boundary_ratio_percent": round(100 * n_b / len(sub), 2),
                 "d_g_px": round(dg, 2), "sigma_g": round(sg, 3)})
summary = pd.DataFrame(rows)

print("\nImages with boundary particles:")
print(per_image[per_image.n_boundary > 0].to_string(index=False))
print("\nBaseline summary (no boundary handling):")
print(summary.to_string(index=False))

all_df.to_csv(out_dir / "sem_particles_all.csv", index=False)
per_image.to_csv(out_dir / "exp1_per_image.csv", index=False)
summary.to_csv(out_dir / "exp1_summary.csv", index=False)

# Baseline figure: density histogram (PSD) + KDE + d_g and sigma_g
d = all_df["d_feret_px"].to_numpy()
dg, sg = lognormal_stats(d)
n_b_all = int(all_df["boundary"].sum())
bins = np.logspace(np.log10(d.min()), np.log10(d.max()), N_BINS + 1)
grid = np.logspace(np.log10(d.min() / 1.3), np.log10(d.max() * 1.3), 400)

fig, ax = plt.subplots(figsize=(8, 5))
# the shaded sigma_g band is drawn first so that it stays behind the bars
ax.axvspan(dg / sg, dg * sg, color="tab:orange", alpha=0.15, label="d_g / sigma_g  to  d_g * sigma_g")
ax.hist(d, bins=bins, density=True, color="lightsteelblue", edgecolor="black",
        label=f"PSD histogram ({N_BINS} bins)")
ax.plot(grid, kde_density(d, grid), "k--", label="KDE")
ax.axvline(dg, color="tab:red", label=f"d_g = {dg:.1f} px")
ax.set_xscale("log")
ax.set_xlabel("Feret diameter (px)")
ax.set_ylabel("Density (1/px)")
ax.text(0.98, 0.62,
        f"N = {len(d)}\nboundary particles = {n_b_all} ({100 * n_b_all / len(d):.1f} %)\n"
        f"d_g = {dg:.1f} px\nsigma_g = {sg:.2f}",
        transform=ax.transAxes, ha="right", va="top", fontsize=10,
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="gray"))
ax.set_title("Baseline PSD (no boundary handling)")
ax.legend(loc="upper right")
fig.tight_layout()
fig.savefig(out_dir / "exp1_psd.png", dpi=200)
print("Saved results to", out_dir)
