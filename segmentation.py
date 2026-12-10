
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import cv2

from segment_anything import (
    sam_model_registry,
    SamAutomaticMaskGenerator
)
from mask_filter import filter_masks

# 1. File paths
root = Path(__file__).resolve().parent

image_path = root / "images/probe1/Au-50nm_Gianluca_x80k_25.png"

checkpoint = (
    root / "models"
    / "sam_vit_b_01ec64.pth"
)

# 2. Load image
image = np.array(
    Image.open(image_path).convert("RGB")
)

height, width = image.shape[:2]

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

# 5. Sort masks and visualize segmentation
masks = sorted(
    masks,
    key=lambda x: x["area"],
    reverse=True
)

result = image.copy()
rng = np.random.default_rng(42)

particle_info = []
edge_count = 0

for particle_id, mask in enumerate(masks, start=1):

    region = mask["segmentation"]
    color = rng.integers(0, 256, size=3)

    result[region] = (
        0.5 * image[region] + 0.5 * color
    ).astype(np.uint8)

    # Detect particle coordinates
    ys, xs = np.where(region)

    if len(xs) == 0:
        continue

    # Calculate particle centroid
    cx = int(xs.mean())
    cy = int(ys.mean())

    # Detect image-edge particles
    touches_edge = (
        xs.min() == 0
        or xs.max() == width - 1
        or ys.min() == 0
        or ys.max() == height - 1
    )

    if touches_edge:
        edge_count += 1

    # Extract particle boundaries
    binary_mask = region.astype(np.uint8) * 255

    contours, _ = cv2.findContours(
        binary_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    particle_info.append({
        "id": particle_id,
        "cx": cx,
        "cy": cy,
        "contours": contours,
        "touches_edge": touches_edge
    })

# 6. Draw particle boundaries
annotated = result.copy()

line_width = max(1, round(min(height, width) / 500))

for particle in particle_info:

    if particle["touches_edge"]:
        contour_color = (255, 0, 0)
    else:
        contour_color = (255, 255, 255)

    cv2.drawContours(
        annotated,
        particle["contours"],
        -1,
        contour_color,
        line_width
    )

# 7. Draw particle IDs
annotated_image = Image.fromarray(annotated)
draw = ImageDraw.Draw(annotated_image)

font_size = max(12, int(min(height, width) * 0.018))

font = ImageFont.load_default(size=font_size)

for particle in particle_info:

    label = str(particle["id"])

    if particle["touches_edge"]:
        label += " E"

    draw.text(
        (particle["cx"], particle["cy"]),
        label,
        fill="white",
        font=font,
        anchor="mm",
        stroke_width=2,
        stroke_fill="black"
    )

# 8. Save results
output_dir = root / "results"
output_dir.mkdir(exist_ok=True)

sample_id = image_path.stem

Image.fromarray(result).save(
    output_dir / f"{sample_id}_filtered.png"
)

annotated_image.save(
    output_dir / f"{sample_id}_annotated.png"
)

# 9. Print segmentation summary
print("------------------------------")
print("Sample:", sample_id)
print("Candidate masks:", len(masks))
print("Edge masks:", edge_count)
print("Non-edge masks:", len(masks) - edge_count)
print("------------------------------")

print("Segmentation completed.")
