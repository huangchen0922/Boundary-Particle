import numpy as np


def filter_masks(masks, image):

    height, width = image.shape[:2]
    image_area = height * width

    gray = image.mean(axis=2)
    background_intensity = np.median(gray)

    filtered = []

    # 1. Area and intensity filtering
    for mask in masks:

        region = mask["segmentation"]
        area = np.count_nonzero(region)

        if area == 0:
            continue

        # Remove abnormally large masks
        if area > 0.5 * image_area:
            continue

        # Remove bright background masks
        mean_intensity = gray[region].mean()

        if mean_intensity > 0.8 * background_intensity:
            continue

        filtered.append(mask)

    # 2. Overlap filtering
    filtered.sort(
        key=lambda x: x["area"],
        reverse=True
    )

    final_masks = []

    for mask in filtered:

        region = mask["segmentation"]
        area = np.count_nonzero(region)
        duplicate = False

        for existing in final_masks:

            intersection = np.count_nonzero(
                region & existing["segmentation"]
            )

            overlap = intersection / area

            if overlap > 0.85:
                duplicate = True
                break

        if not duplicate:
            final_masks.append(mask)

    print("Original masks:", len(masks))
    print("Filtered masks:", len(final_masks))

    return final_masks