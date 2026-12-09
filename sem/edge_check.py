from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

root = Path(__file__).resolve().parent
folder = root / "images" / "SEM" / "probe1"
H_EFF = 704  # image area height without the info bar

rows = []
for csv in sorted(folder.glob("CEP*_Results.csv")):
    tif = csv.with_name(csv.name.replace("_Results.csv", ".tif"))
    W, _ = Image.open(tif).size
    df = pd.read_csv(csv, index_col=0)
    r = np.sqrt(df["Area"] / np.pi)
    gap = np.minimum.reduce([df["X"] - r, W - df["X"] - r, df["Y"] - r, H_EFF - df["Y"] - r])
    rows.append({"image": tif.stem, "n": len(df),
                 "touching_border": int((gap <= 0).sum()),
                 "min_gap_px": round(float(gap.min()), 1)})
print(pd.DataFrame(rows).to_string(index=False))