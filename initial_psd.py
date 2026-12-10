
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. File paths
root = Path(__file__).resolve().parent

input_dir = root / "results/batch_watershed"
output_dir = root / "results/initial_psd"

output_dir.mkdir(parents=True, exist_ok=True)

label_files = sorted(input_dir.glob("*/labels.npy"))

if not label_files:
    raise FileNotFoundError("No label files found.")

records = []

# 2. Measure all particles
for label_path in label_files:

    sample_id = label_path.parent.name
    labels = np.load(label_path)

    particle_ids, areas = np.unique(
        labels[labels > 0],
        return_counts=True
    )

    edge_ids = set(np.unique(np.concatenate([
        labels[0, :],
        labels[-1, :],
        labels[:, 0],
        labels[:, -1]
    ])))

    print("Processing:", sample_id)

    for particle_id, area in zip(
        particle_ids, areas
    ):

        diameter = np.sqrt(4 * area / np.pi)

        records.append({
            "sample": sample_id,
            "particle_id": int(particle_id),
            "area_px2": int(area),
            "equivalent_diameter_px": diameter,
            "boundary_particle": particle_id in edge_ids
        })

# 3. Export particle measurements
df = pd.DataFrame(records)

if df.empty:
    raise ValueError("No particles found.")

df.to_csv(
    output_dir / "baseline_particles.csv",
    index=False,
    float_format="%.6f"
)

# 4. Baseline: retain all particles
diameters = df[
    "equivalent_diameter_px"
].to_numpy(dtype=float)

N = len(diameters)

# 5. Calculate PSD statistics
log_d = np.log(diameters)

dg = np.exp(np.mean(log_d))

sigma_g = np.exp(
    np.std(log_d, ddof=0)
)

mean_d = np.mean(diameters)
std_d = np.std(diameters, ddof=0)

cv = std_d / mean_d * 100

# 6. Check distribution requirement
requirement_met = sigma_g > 1.8

status = (
    "PASS"
    if requirement_met
    else "NOT MET"
)

# 7. Probability density histogram
fig, ax = plt.subplots(figsize=(8, 6))

ax.hist(
    diameters,
    bins=10,
    density=True,
    color="#F28C52",
    alpha=0.8,
    edgecolor="white",
    linewidth=0.8,
    label=(
        f"Baseline "
        f"($d_g$ = {dg:.2f} px; "
        f"$\\sigma_g$ = {sigma_g:.2f}; "
        f"N = {N})"
    )
)

ax.set_xlabel(
    "Area-equivalent diameter (px)",
    fontsize=12
)

ax.set_ylabel(
    "Probability density (px$^{-1}$)",
    fontsize=12
)

ax.legend(
    loc="lower left",
    bbox_to_anchor=(0, 1.02),
    fontsize=10
)

ax.tick_params(labelsize=11)

fig.tight_layout()

# 8. Save histogram
fig.savefig(
    output_dir / "PSD_baseline.png",
    dpi=600,
    bbox_inches="tight"
)

fig.savefig(
    output_dir / "PSD_baseline.pdf",
    bbox_inches="tight"
)

plt.close(fig)

# 9. Export statistics
statistics = {
    "number_of_images": len(label_files),
    "N": N,
    "geometric_mean_diameter_px": dg,
    "geometric_standard_deviation": sigma_g,
    "arithmetic_mean_diameter_px": mean_d,
    "standard_deviation_px": std_d,
    "median_diameter_px": np.median(diameters),
    "minimum_diameter_px": np.min(diameters),
    "maximum_diameter_px": np.max(diameters),
    "coefficient_of_variation_percent": cv,
    "sigma_g_requirement_met": requirement_met
}

pd.DataFrame([statistics]).to_csv(
    output_dir / "baseline_statistics.csv",
    index=False,
    float_format="%.6f"
)

# 10. Print results
print("=" * 45)
print("Initial PSD - Baseline")
print("=" * 45)

print("Number of images:", len(label_files))
print("Total particles:", N)

print(f"Geometric mean diameter: {dg:.4f} px")
print(f"Geometric standard deviation: {sigma_g:.4f}")
print(f"Arithmetic mean diameter: {mean_d:.4f} px")
print(f"Standard deviation: {std_d:.4f} px")
print(f"Coefficient of variation: {cv:.2f}%")

print(f"Minimum diameter: {np.min(diameters):.4f} px")
print(f"Maximum diameter: {np.max(diameters):.4f} px")

print("-" * 45)
print("Requirement: sigma_g > 1.8")
print("Result:", status)
print("-" * 45)

print("Results saved to:", output_dir)
print("Initial PSD completed.")
