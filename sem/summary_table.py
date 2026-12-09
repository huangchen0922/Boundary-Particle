from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
df = pd.read_csv(root / "results" / "sem_particles_all.csv")

def stats(g):
    d = g["d_eq_um"].to_numpy()
    ln = np.log(d)
    return pd.Series({
        "n": len(d),
        "n_boundary": int(g["boundary"].sum()),
        "d_g_um": np.exp(ln.mean()),
        "sigma_g": np.exp(ln.std(ddof=1)) if len(d) > 1 else np.nan,
        "mean_um": d.mean(),
        "CV_percent": 100 * d.std(ddof=1) / d.mean() if len(d) > 1 else np.nan,
    })

per_image = df.groupby("image").apply(stats).round(4)
per_series = df.groupby("series").apply(stats).round(4)
overall = stats(df).round(4).to_frame("ALL").T

print("=== Per image ===")
print(per_image.to_string())
print("\n=== Per series and overall ===")
print(pd.concat([per_series, overall]).to_string())

pd.concat([per_series, overall]).to_csv(root / "results" / "psd_summary_table.csv")
per_image.to_csv(root / "results" / "psd_per_image_table.csv")

print("\n=== Parameters ===")
print("Scale: 181 px = 4 um (0.0221 um/px)")
print("Effective image area: 1024 x 704 px (bottom 64 px info bar excluded)")
print("Diameter: d_eq = 2*sqrt(Area/pi)")
print("Min size filter: none")
print("Histogram: 15 log-spaced bins")
print("Boundary particle: edge gap <= 0 px")