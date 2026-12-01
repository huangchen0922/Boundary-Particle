from pathlib import Path
import numpy as np
from PIL import Image
import torch
from segment_anything import (
    sam_model_registry,
    SamAutomaticMaskGenerator
)
from mask_filter import filter_masks
# 1. File paths
root = Path(__file__).resolve().parent

image_path = root / "images/probe1/Au-50nm_Gianluca_x80k_03.png"

checkpoint = (
    root.parent / "segment-anything-main"
    / "sam_vit_b_01ec64.pth"
)

# 2. Load image
image = np.array(
    Image.open(image_path).convert("RGB")
)

# 3. Load SAM model
device = "cpu"

sam = sam_model_registry["vit_b"](
    checkpoint=str(checkpoint)
)
sam.to(device=device)
sam.eval()

# 4. Automatic segmentation
mask_generator = SamAutomaticMaskGenerator(
    sam,
    points_per_side=32,
    points_per_batch=4
)

print("Segmentation started...")

masks = mask_generator.generate(image)
masks = filter_masks(masks, image)
print("Number of candidate masks:", len(masks))

# 5. Visualize segmentation
result = image.copy()
rng = np.random.default_rng(42)

for mask in sorted(
    masks, key=lambda x: x["area"], reverse=True
):
    region = mask["segmentation"]
    color = rng.integers(0, 256, size=3)

    result[region] = (
        0.5 * image[region] + 0.5 * color
    ).astype(np.uint8)

# 6. Save result
output_dir = root / "results"
output_dir.mkdir(exist_ok=True)

Image.fromarray(result).save(
    output_dir / "segmentation_filtered_03.png"
)

print("Segmentation completed.")