from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
df = pd.read_csv(root / "results" / "sem_particles_all.csv")


def stats(d):
    ln = np.log(d)
    return np.exp(ln.mean()), np.exp(ln.std(ddof=1))


rows = []
for dmin in [0, 0.15, 0.2, 0.25, 0.3]:
    sub = df[df["d_eq_um"] >= dmin]["d_eq_um"].to_numpy()
    dg, sg = stats(sub)
    rows.append({"min_diameter_um": dmin, "n": len(sub), "removed": len(df) - len(sub),
                 "d_g_um": round(dg, 4), "sigma_g": round(sg, 4)})
print(pd.DataFrame(rows).to_string(index=False))