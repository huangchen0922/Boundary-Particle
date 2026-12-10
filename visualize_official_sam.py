
from pathlib import Path
import numpy as np
from PIL import Image
import cv2


# ==========================================
# 1. File paths
# 设置文件路径
# ==========================================

# 获取当前Python文件所在的项目目录
root = Path(__file__).resolve().parent

# 设置25号原始TEM图像路径
sample_id = "Au-50nm_Gianluca_x80k_25"

image_path = (
    root / "images/probe1" / f"{sample_id}.png"
)

# 设置对照实验结果的保存目录
output_dir = root / "results/algorithm_comparison"
output_dir.mkdir(parents=True, exist_ok=True)

# 读取原始图像并转换为RGB矩阵
image = np.array(
    Image.open(image_path).convert("RGB")
)

height, width = image.shape[:2]


# ==========================================
# 2. SAM mask folders
# 设置两种官方SAM的掩膜目录
# ==========================================

experiments = [
    (
        "Official SAM 32x32",
        root / "results/official_sam_25" / sample_id,
        "01_official_sam32"
    ),
    (
        "Official SAM 64x64",
        root / "results/official_sam64_25" / sample_id,
        "02_official_sam64"
    )
]


# ==========================================
# 3. Mask visualization function
# 定义掩膜可视化函数
# ==========================================

def visualize_masks(name, mask_dir, output_name):

    print("------------------------------")
    print("Method:", name)

    # 检查掩膜文件夹是否存在
    if not mask_dir.is_dir():
        print("Folder not found:", mask_dir)
        return

    # 读取官方SAM生成的数字编号PNG掩膜
    # 例如0.png、1.png、2.png
    # 避免将其他可视化图片误认为掩膜
    mask_files = sorted(
        [
            p for p in mask_dir.glob("*.png")
            if p.stem.isdigit()
        ],
        key=lambda p: int(p.stem)
    )

    if not mask_files:
        print("No mask files found.")
        return

    # 复制原始图像用于颜色叠加
    result = image.copy()

    # 固定随机种子，使颜色分配可以重复
    rng = np.random.default_rng(42)

    # 创建覆盖次数矩阵
    # 用于统计每个像素被多少个掩膜覆盖
    coverage = np.zeros(
        (height, width),
        dtype=np.uint32
    )

    masks = []

    # ======================================
    # 4. Load binary masks
    # 读取所有独立黑白掩膜
    # ======================================

    for mask_file in mask_files:

        mask_image = np.array(
            Image.open(mask_file).convert("L")
        )

        # 将黑白图像转换为布尔矩阵
        # 白色区域为True，黑色区域为False
        region = mask_image > 0

        # 检查掩膜尺寸是否与原图一致
        # 不允许自动缩放，以免改变分割数据
        if region.shape != (height, width):
            raise ValueError(
                f"Mask size mismatch: {mask_file}"
            )

        # 计算掩膜像素面积
        area = np.count_nonzero(region)

        # 记录每个像素的覆盖次数
        coverage[region] += 1

        # 保存掩膜信息
        masks.append({
            "id": int(mask_file.stem),
            "region": region,
            "area": area
        })

    # ======================================
    # 5. Sort masks
    # 按面积从大到小排序
    # ======================================

    # 这里只调整绘制顺序，不删除任何掩膜
    # 较小的掩膜在较大的掩膜之后绘制
    masks.sort(
        key=lambda x: x["area"],
        reverse=True
    )

    # ======================================
    # 6. Overlay masks
    # 将所有掩膜叠加到原始图像
    # ======================================

    for mask in masks:

        region = mask["region"]

        # 为当前掩膜随机生成RGB颜色
        color = rng.integers(0, 256, size=3)

        # 原始图像与掩膜颜色各占50%
        result[region] = (
            0.5 * image[region]
            + 0.5 * color
        ).astype(np.uint8)

    # ======================================
    # 7. Draw mask contours
    # 绘制每个掩膜的外部轮廓
    # ======================================

    annotated = result.copy()

    line_width = max(
        1, round(min(height, width) / 500)
    )

    for mask in masks:

        region = mask["region"]

        # 提取掩膜的外部轮廓
        contours, _ = cv2.findContours(
            region.astype(np.uint8) * 255,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        # 使用白色绘制所有掩膜轮廓
        cv2.drawContours(
            annotated,
            contours,
            -1,
            (255, 255, 255),
            line_width
        )

    # ======================================
    # 8. Detect overlapping masks
    # 检测掩膜之间的重叠区域
    # ======================================

    # 覆盖次数大于1，说明多个掩膜覆盖了同一像素
    overlap_region = coverage > 1

    overlap_pixels = np.count_nonzero(
        overlap_region
    )

    covered_pixels = np.count_nonzero(
        coverage > 0
    )

    # 计算重叠像素占所有已覆盖像素的比例
    overlap_ratio = (
        overlap_pixels / covered_pixels * 100
        if covered_pixels > 0
        else 0
    )

    # 创建单独的重叠区域可视化图
    overlap_image = annotated.copy()

    # 使用洋红色标记重叠区域
    overlap_image[overlap_region] = (
        255, 0, 255
    )

    # ======================================
    # 9. Save results
    # 保存最终可视化结果
    # ======================================

    Image.fromarray(annotated).save(
        output_dir / f"{output_name}.png"
    )

    Image.fromarray(overlap_image).save(
        output_dir / f"{output_name}_overlap.png"
    )

    # 保存像素覆盖次数矩阵
    np.save(
        output_dir / f"{output_name}_coverage.npy",
        coverage
    )

    # ======================================
    # 10. Print summary
    # 输出统计结果
    # ======================================

    print("Total masks:", len(masks))
    print("Covered pixels:", covered_pixels)
    print("Overlapping pixels:", overlap_pixels)
    print(f"Overlap ratio: {overlap_ratio:.4f}%")
    print("Visualization completed.")


# ==========================================
# 11. Run both experiments
# 依次生成两种官方SAM的效果图
# ==========================================

for name, mask_dir, output_name in experiments:

    visualize_masks(
        name,
        mask_dir,
        output_name
    )

print("------------------------------")
print("All visualizations finished.")
print("Results saved to:", output_dir)
