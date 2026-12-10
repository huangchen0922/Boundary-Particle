
from pathlib import Path
import numpy as np
import cv2
import torch

from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

from segment_anything import (
    sam_model_registry,
    SamPredictor
)

# 1. File paths
root = Path(__file__).resolve().parent

image_path = (
    root / "images/probe1"
    / "Au-50nm_Gianluca_x80k_25.png"
)

checkpoint = (
    root / "models"
    / "sam_vit_b_01ec64.pth"
)

output_dir = root / "results"
output_dir.mkdir(exist_ok=True)

sample_id = image_path.stem

# 2. Load image
image = np.array(
    Image.open(image_path).convert("RGB")
)

height, width = image.shape[:2]

# 3. Otsu thresholding
gray = cv2.cvtColor(
    image, cv2.COLOR_RGB2GRAY
)

blurred = cv2.GaussianBlur(
    gray, (5, 5), 0
)

threshold_value, binary = cv2.threshold(
    blurred,
    0,
    255,
    cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
)

# 4. Distance transform
distance = cv2.distanceTransform(
    binary,
    cv2.DIST_L2,
    5
)

smooth_distance = ndi.gaussian_filter(
    distance,
    sigma=2
)

# 5. Detect particle centers
min_peak_distance = max(
    3, int(distance.max() * 0.15)
)

local_max = ndi.maximum_filter(
    smooth_distance,
    size=2 * min_peak_distance + 1
)

peak_mask = (
    (smooth_distance == local_max)
    & (smooth_distance > 0.08 * distance.max())
    & (binary > 0)
)

markers, num_markers = ndi.label(peak_mask)

centers = []

for marker_id in range(1, num_markers + 1):

    ys, xs = np.where(markers == marker_id)

    index = np.argmax(smooth_distance[ys, xs])

    centers.append([
        int(xs[index]),
        int(ys[index])
    ])

centers = np.array(centers, dtype=np.int32)

print("Detected particle centers:", len(centers))

# 6. Load official SAM model
print("Loading SAM model...")

sam = sam_model_registry["vit_b"](
    checkpoint=str(checkpoint)
)

sam.to(device="cpu")
sam.eval()

predictor = SamPredictor(sam)
predictor.set_image(image)

# 7. Guided SAM segmentation
result = image.copy()
rng = np.random.default_rng(42)

particles = []
coverage = np.zeros(
    (height, width), dtype=np.uint16
)

mask_dir = output_dir / f"{sample_id}_guided_masks"
mask_dir.mkdir(exist_ok=True)

for i, center in enumerate(centers):

    particle_id = i + 1

    print(
        f"Processing particle "
        f"{particle_id}/{len(centers)}"
    )

    # Find neighboring particle centers
    distances = np.linalg.norm(
        centers - center, axis=1
    )

    neighbors = np.argsort(distances)
    neighbors = neighbors[neighbors != i]
    neighbors = neighbors[:6]

    # Positive and negative prompts
    point_coords = np.vstack([
        center,
        centers[neighbors]
    ]).astype(np.float32)

    point_labels = np.zeros(
        len(point_coords), dtype=np.int32
    )

    point_labels[0] = 1

    # Official SAM prediction
    masks, scores, logits = predictor.predict(
        point_coords=point_coords,
        point_labels=point_labels,
        multimask_output=True
    )

    # 8. Select a valid mask
    selected_mask = None
    selected_score = None

    for index in np.argsort(scores)[::-1]:

        candidate = masks[index].astype(bool)

        x, y = center

        # Positive point must be included
        if not candidate[y, x]:
            continue

        # Other particle centers must be excluded
        others = np.delete(centers, i, axis=0)

        if candidate[
            others[:, 1], others[:, 0]
        ].any():
            continue

        selected_mask = candidate
        selected_score = float(scores[index])
        break

    if selected_mask is None:

        print(
            f"Particle {particle_id}: "
            "no valid mask"
        )

        continue

    region = selected_mask
    area = np.count_nonzero(region)

    coverage[region] += 1

    # 9. Detect edge particles
    touches_edge = (
        region[0, :].any()
        or region[-1, :].any()
        or region[:, 0].any()
        or region[:, -1].any()
    )

    # 10. Color visualization
    color = rng.integers(0, 256, size=3)

    result[region] = (
        0.5 * image[region]
        + 0.5 * color
    ).astype(np.uint8)

    contours, _ = cv2.findContours(
        region.astype(np.uint8) * 255,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    particles.append({
        "id": particle_id,
        "center": center,
        "area": int(area),
        "score": selected_score,
        "edge": touches_edge,
        "contours": contours
    })

    # Save individual mask
    Image.fromarray(
        region.astype(np.uint8) * 255
    ).save(
        mask_dir / f"{particle_id:03d}.png"
    )

# 11. Highlight overlapping pixels
result[coverage > 1] = (255, 0, 255)

# 12. Draw boundaries
line_width = max(
    1, round(min(height, width) / 500)
)

for particle in particles:

    color = (
        (255, 0, 0)
        if particle["edge"]
        else (255, 255, 255)
    )

    cv2.drawContours(
        result,
        particle["contours"],
        -1,
        color,
        line_width
    )

# 13. Draw particle IDs
annotated = Image.fromarray(result)
draw = ImageDraw.Draw(annotated)

font_size = max(
    12, int(min(height, width) * 0.018)
)

font = ImageFont.load_default(size=font_size)

for particle in particles:

    label = str(particle["id"])

    if particle["edge"]:
        label += " E"

    draw.text(
        tuple(particle["center"]),
        label,
        font=font,
        fill="white",
        anchor="mm",
        stroke_width=2,
        stroke_fill="black"
    )

# 14. Save results
annotated.save(
    output_dir / f"{sample_id}_guided_annotated.png"
)

np.save(
    output_dir / f"{sample_id}_guided_coverage.npy",
    coverage
)

# 15. Print summary
edge_count = sum(
    p["edge"] for p in particles
)

overlap_pixels = np.count_nonzero(coverage > 1)

print("------------------------------")
print("Detected centers:", len(centers))
print("Valid masks:", len(particles))
print("Failed prompts:", len(centers) - len(particles))
print("Edge masks:", edge_count)
print("Non-edge masks:", len(particles) - edge_count)
print("Overlapping pixels:", overlap_pixels)
print("------------------------------")

print("Guided SAM completed.")
