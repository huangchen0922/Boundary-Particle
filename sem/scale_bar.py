from PIL import Image
import numpy as np

tif = "images/SEM/probe1/CEP agg001.tif"
a = np.array(Image.open(tif).convert("L"))
row = a[744, :700] < 60

best = (0, 0, 0)
start = None
for i, v in enumerate(np.append(row, False)):
    if v and start is None:
        start = i
    elif not v and start is not None:
        if i - start > best[0]:
            best = (i - start, start, i - 1)
        start = None

print("longest dark run: length", best[0], "px, x from", best[1], "to", best[2])