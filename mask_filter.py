
import numpy as np  # 导入NumPy数学计算库


# 定义掩膜筛选函数
# masks：SAM生成的所有候选掩膜
# image：原始RGB显微图像
def filter_masks(masks, image):

    # 获取图像的高度和宽度
    height, width = image.shape[:2]

    # 计算整张图像的像素面积
    image_area = height * width

    # 对RGB三个颜色通道取平均值，转换为灰度图像
    gray = image.mean(axis=2)

    # 使用灰度中位数估计背景亮度
    background_intensity = np.median(gray)

    # 创建空列表，储存第一阶段筛选结果
    filtered = []

    # =====================================
    # 1. Area and intensity filtering
    # 面积与灰度强度筛选
    # =====================================

    # 遍历SAM生成的每一个候选掩膜
    for mask in masks:

        # 提取当前掩膜的布尔矩阵
        # True表示掩膜内部，False表示掩膜外部
        region = mask["segmentation"]

        # 统计True像素的数量，得到掩膜面积
        area = np.count_nonzero(region)

        # 如果面积为0，跳过当前掩膜
        if area == 0:
            continue

        # 如果掩膜面积超过整张图像的50%
        # 则将其视为异常大面积区域并排除
        if area > 0.5 * image_area:
            continue

        # 提取掩膜内部像素并计算平均灰度
        mean_intensity = gray[region].mean()

        # 如果平均灰度超过背景灰度的80%
        # 则认为该掩膜可能属于亮色背景
        if mean_intensity > 0.8 * background_intensity:
            continue

        # 将通过面积和灰度筛选的掩膜加入列表
        filtered.append(mask)

    # =====================================
    # 2. Overlap filtering
    # 重叠掩膜筛选
    # =====================================

    # 根据掩膜面积从大到小排序
    # 优先检查和保留较大的掩膜
    filtered.sort(
        key=lambda x: x["area"],
        reverse=True
    )

    # 创建最终掩膜结果列表
    final_masks = []

    # 遍历通过第一阶段筛选的掩膜
    for mask in filtered:

        # 提取当前掩膜的布尔矩阵
        region = mask["segmentation"]

        # 计算当前掩膜面积
        area = np.count_nonzero(region)

        # 初始假设：当前掩膜不是重复掩膜
        duplicate = False

        # 与所有已经保留的掩膜进行比较
        for existing in final_masks:

            # 使用布尔AND运算计算两个掩膜的交集
            # 统计两个掩膜共同覆盖的像素数量
            intersection = np.count_nonzero(
                region & existing["segmentation"]
            )

            # 计算交集面积占当前掩膜面积的比例
            # 注意：该指标不是IoU
            overlap = intersection / area

            # 如果当前掩膜超过85%的面积
            # 已经被某个保留掩膜覆盖
            # 则将其判定为重复掩膜
            if overlap > 0.85:

                # 标记为重复掩膜
                duplicate = True

                # 停止当前内层循环
                break

        # 如果当前掩膜未被判定为重复
        # 则将其加入最终结果列表
        if not duplicate:
            final_masks.append(mask)

    # =====================================
    # 3. Output results
    # 输出筛选结果
    # =====================================

    # 输出SAM最初生成的掩膜数量
    print("Original masks:", len(masks))

    # 输出经过全部筛选后保留的掩膜数量
    print("Filtered masks:", len(final_masks))

    # 将最终掩膜列表返回给segmentation.py
    return final_masks
