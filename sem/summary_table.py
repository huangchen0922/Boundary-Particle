from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
df = pd.read_csv(root / "results" / "sem_particles_all.csv")

def stats(g):
    d = g["d_feret_px"].to_numpy()
    ln = np.log(d)
    n_b = int(g["boundary"].sum())
    return pd.Series({
        "n": len(d),
        "n_boundary": n_b,
        "boundary_ratio_percent": 100 * n_b / len(d),
        "d_g_px": np.exp(ln.mean()),
        "sigma_g": np.exp(ln.std(ddof=1)) if len(d) > 1 else np.nan,
        "mean_px": d.mean(),
        "CV_percent": 100 * d.std(ddof=1) / d.mean() if len(d) > 1 else np.nan,
    })

per_image = df.groupby("image").apply(stats).round(3)
per_series = df.groupby("series").apply(stats).round(3)
overall = stats(df).round(3).to_frame("ALL").T

print("=== Per image ===")
print(per_image.to_string())
print("\n=== Per series and overall ===")
print(pd.concat([per_series, overall]).to_string())

pd.concat([per_series, overall]).to_csv(root / "results" / "psd_summary_table.csv")
per_image.to_csv(root / "results" / "psd_per_image_table.csv")

print("\n=== Parameters ===")
print("Diameter: maximum Feret diameter (column 'Feret' of the ImageJ csv), in pixels, no unit conversion")
print("Effective image area height: 704 px (bottom 64 px info bar excluded)")
print("Min size filter: none")
print("Histogram: 15 log-spaced bins, density normalisation (total area = 1)")
print("Boundary particle: edge gap <= 0 px (gap estimated from centre, area-equivalent radius and image size)")
