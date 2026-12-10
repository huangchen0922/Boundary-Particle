
# 导入文件路径处理库
from pathlib import Path

# 导入OpenCV图像处理库
import cv2

# 导入NumPy数学计算与矩阵处理库
import numpy as np

# 导入CSV文件处理库
# 用于保存批量颗粒统计结果
import csv

# 导入时间计算库
# 用于测量每张图片的算法运行时间
import time

# 导入PIL图像读取、绘图及字体工具
from PIL import Image, ImageDraw, ImageFont

# 导入SciPy多维图像处理模块
# 用于高斯滤波、局部极大值检测和连通区域编号
from scipy import ndimage as ndi

# 导入scikit-image中的分水岭分割算法
from skimage.segmentation import watershed


# ==========================================
# 1. File paths
# 设置输入和输出文件路径
# ==========================================

# 获取当前Python文件所在的项目根目录
root = Path(__file__).resolve().parent

# 设置原始显微图像所在的文件夹
input_dir = root / "images/probe1"

# 设置批量分割结果的输出目录
output_dir = root / "results/batch_watershed"

# 如果输出文件夹不存在，则自动创建
# parents=True：允许同时创建上级文件夹
# exist_ok=True：文件夹已存在时不会报错
output_dir.mkdir(parents=True, exist_ok=True)

# 搜索输入文件夹中的所有PNG图片
# glob("*.png")表示匹配所有以.png结尾的文件
# sorted()按照文件名排序
# 保证每次按照相同顺序处理图片
image_files = sorted(input_dir.glob("*.png"))

# 检查输入文件夹中是否存在PNG图片
# 如果没有找到图片，则终止程序并提示错误
if not image_files:
    raise FileNotFoundError("No PNG images found.")

# 创建空列表
# 用于储存所有样品图片的统计数据
summary = []

# 输出需要处理的图片总数
print("Total images:", len(image_files))


# ==========================================
# 2. Process all images
# 循环处理所有样品图片
# ==========================================

# 依次遍历输入文件夹中的每张图片
# 循环内部的全部算法都会对每张图片执行一次
for image_path in image_files:

    # 记录当前图片开始处理的时间
    # perf_counter()是高精度计时函数
    start_time = time.perf_counter()

    # 获取当前图片的文件名称，不包含.png后缀
    sample_id = image_path.stem

    # 输出分隔线和当前处理的样品名称
    # \n表示换行
    print("\n" + "=" * 40)
    print("Processing:", sample_id)

    # 为当前样品创建独立的结果文件夹
    # 避免不同样品的输出文件相互覆盖
    sample_dir = output_dir / sample_id

    # 如果样品文件夹不存在，则自动创建
    sample_dir.mkdir(exist_ok=True)


    # ======================================
    # 3. Load image
    # 读取原始显微图像
    # ======================================

    # 使用PIL打开图片
    # convert("RGB")统一转换为RGB三通道格式
    # np.array()将图像转换为NumPy矩阵
    image = np.array(
        Image.open(image_path).convert("RGB")
    )

    # 获取图像的高度和宽度
    # image.shape[:2]取图像矩阵的前两个维度
    height, width = image.shape[:2]


    # ======================================
    # 4. Grayscale and Gaussian smoothing
    # 灰度转换和高斯滤波
    # ======================================

    # 将RGB三通道图像转换为单通道灰度图像
    # OpenCV采用加权灰度转换公式：
    # Gray = 0.299R + 0.587G + 0.114B
    gray = cv2.cvtColor(
        image, cv2.COLOR_RGB2GRAY
    )

    # 使用5×5高斯滤波核平滑灰度图像
    # 减少噪声及局部灰度波动
    # 最后的0表示由OpenCV自动确定高斯标准差
    blurred = cv2.GaussianBlur(
        gray, (5, 5), 0
    )


    # ======================================
    # 5. Otsu thresholding
    # Otsu大津法自动阈值分割
    # ======================================

    # 利用Otsu算法自动寻找最佳灰度阈值
    # 原理是最大化前景和背景之间的类间方差
    #
    # blurred：经过高斯滤波的灰度图像
    # 0：初始阈值，实际值由Otsu自动确定
    # 255：前景像素的最大输出值
    #
    # THRESH_BINARY_INV表示反向二值化
    # 因为TEM图像中的颗粒较暗、背景较亮
    #
    # 二值化后的图像：
    # 白色（255）代表颗粒前景
    # 黑色（0）代表图像背景

    threshold_value, binary = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # 将二值化图像保存到当前样品文件夹
    cv2.imwrite(
        str(sample_dir / "threshold.png"),
        binary
    )


    # ======================================
    # 6. Distance transform
    # 距离变换及热力图生成
    # ======================================

    # 计算每个前景像素到最近背景像素的距离
    #
    # DIST_L2：使用欧氏距离
    # 5：使用5×5距离变换掩膜
    #
    # 对于近似圆形的独立颗粒：
    # 颗粒边缘的距离值较小
    # 颗粒中心的距离值通常较大
    #
    # 利用距离变换可以寻找粘连颗粒的内部中心

    distance = cv2.distanceTransform(
        binary,
        cv2.DIST_L2,
        5
    )

    # 将原始浮点距离矩阵归一化至0～255
    # NORM_MINMAX表示最小值-最大值归一化
    # astype(np.uint8)转换为8位无符号整数
    #
    # 注意：该归一化结果仅用于可视化
    # 不用于后续实际分割计算

    distance_normalized = cv2.normalize(
        distance,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    # 使用TURBO颜色映射生成彩色距离热力图
    # 蓝色通常代表较小的距离
    # 红色通常代表较大的距离
    heatmap = cv2.applyColorMap(
        distance_normalized,
        cv2.COLORMAP_TURBO
    )

    # 将背景区域设置为纯黑色
    # 避免背景颜色干扰颗粒中心的观察
    heatmap[binary == 0] = 0

    # 保存距离变换热力图
    cv2.imwrite(
        str(sample_dir / "distance_heatmap.png"),
        heatmap
    )


    # ======================================
    # 7. Local maxima detection
    # 局部极大值检测与种子点生成
    # ======================================

    # 对距离矩阵进行高斯平滑
    # sigma=2表示高斯标准差为2像素
    # 减少局部噪声引起的伪峰值
    # 避免同一个颗粒内部产生过多种子点
    smooth_distance = ndi.gaussian_filter(
        distance,
        sigma=2
    )

    # 根据当前图片的最大距离值
    # 自适应计算局部极大值检测的邻域半径
    #
    # 0.15表示取最大距离值的15%
    # int()将浮点数转换为整数
    # max()确保邻域半径至少为3像素
    #
    # 参数过大可能导致小颗粒漏检
    # 参数过小可能产生过多种子点
    #
    # 注意：该参数实际控制最大值滤波窗口
    # 并不是严格的颗粒中心欧氏距离限制

    min_peak_distance = max(
        3, int(distance.max() * 0.15)
    )

    # 使用最大值滤波器寻找局部区域内的最大值
    #
    # 窗口边长为：
    # 2 × min_peak_distance + 1
    #
    # 例如min_peak_distance=10
    # 则窗口大小为21×21像素

    local_max = ndi.maximum_filter(
        smooth_distance,
        size=2 * min_peak_distance + 1
    )

    # 创建局部峰值布尔掩膜
    # 一个像素需要同时满足以下三个条件：
    #
    # 条件1：该像素是局部邻域内的最大值
    # 条件2：距离值大于全局最大距离的8%
    # 条件3：该像素属于颗粒前景区域
    #
    # &表示逻辑AND运算
    # 只有三个条件均为True才保留该像素

    peak_mask = (
        (smooth_distance == local_max)
        & (smooth_distance > 0.08 * distance.max())
        & (binary > 0)
    )

    # 对峰值掩膜中的连通区域进行编号
    #
    # markers：种子区域标签矩阵
    # num_markers：种子区域总数
    #
    # 0表示非种子区域
    # 1、2、3……表示不同的种子区域
    #
    # 注意：种子区域数量不一定等于真实颗粒数量

    markers, num_markers = ndi.label(peak_mask)


    # ======================================
    # 8. Visualize markers
    # 可视化检测到的颗粒中心种子点
    # ======================================

    # 复制原始图像
    # 避免直接修改原始图像数据
    marker_image = image.copy()

    # 根据图像尺寸自动确定标记圆点的半径
    # 取图像较短边长度的0.5%
    # 圆点半径至少为3像素
    dot_radius = max(
        3, int(min(height, width) * 0.005)
    )

    # 遍历所有种子区域
    # range的结束值不包含在循环范围内
    # 因此使用num_markers + 1
    for marker_id in range(1, num_markers + 1):

        # 获取当前种子区域的所有像素坐标
        # ys为行坐标，xs为列坐标
        ys, xs = np.where(markers == marker_id)

        # 计算种子区域的平均坐标
        # 作为可视化圆点的中心位置
        cx = int(xs.mean())
        cy = int(ys.mean())

        # 在图像上绘制红色实心圆点
        #
        # marker_image：需要绘制的图像
        # (cx, cy)：圆心坐标
        # dot_radius：圆点半径
        # (255, 0, 0)：RGB红色
        # -1：绘制实心圆
        #
        # 当前图像数组采用RGB通道顺序

        cv2.circle(
            marker_image,
            (cx, cy),
            dot_radius,
            (255, 0, 0),
            -1
        )

    # 保存颗粒中心种子点检测图
    Image.fromarray(marker_image).save(
        sample_dir / "markers.png"
    )


    # ======================================
    # 9. Watershed segmentation
    # 使用分水岭算法分离粘连颗粒
    # ======================================

    # 使用基于种子点的Watershed分割算法
    #
    # -smooth_distance：
    # 将距离矩阵取负值
    # 使颗粒中心的距离峰值变成低谷
    #
    # markers：
    # 指定不同颗粒的初始种子区域
    #
    # mask=(binary > 0)：
    # 限制算法只在前景颗粒区域内进行分割
    #
    # watershed_line=False：
    # 不额外设置零值分界线
    # 避免因为分界线而产生额外的颗粒面积损失
    #
    # labels是最终的颗粒标签矩阵
    # 每个正整数代表一个独立的分割区域

    labels = watershed(
        -smooth_distance,
        markers=markers,
        mask=(binary > 0),
        watershed_line=False
    )


    # ======================================
    # 10. Particle visualization
    # 颗粒可视化及边界颗粒识别
    # ======================================

    # 复制原始图像
    # 用于生成彩色颗粒分割结果
    result = image.copy()

    # 创建随机数生成器
    # 固定随机种子为42
    # 保证相同标签顺序下颜色生成结果一致
    rng = np.random.default_rng(42)

    # 创建空列表，储存当前图片的颗粒信息
    particles = []

    # 初始化当前图片的边界颗粒计数器
    edge_count = 0

    # 遍历Watershed生成的所有颗粒标签
    for label_id in range(1, num_markers + 1):

        # 提取当前标签对应的颗粒区域
        # True表示属于当前颗粒
        # False表示不属于当前颗粒
        region = labels == label_id

        # 统计颗粒区域中True像素的数量
        # 得到颗粒面积，单位为px²
        area = np.count_nonzero(region)

        # 如果当前颗粒区域没有有效像素
        # 则跳过当前标签
        if area == 0:
            continue

        # 随机生成RGB三个颜色通道的数值
        # 每个通道的取值范围为0～255
        color = rng.integers(0, 256, size=3)

        # 将随机颜色与原始图像进行半透明叠加
        # 50%为原始图像颜色
        # 50%为随机生成的颜色
        #
        # astype(np.uint8)转换为8位图像数据
        # 该操作只改变可视化图像
        # 不会改变实际颗粒标签矩阵

        result[region] = (
            0.5 * image[region]
            + 0.5 * color
        ).astype(np.uint8)

        # 获取当前颗粒内部所有像素的坐标
        ys, xs = np.where(region)

        # 计算颗粒区域的几何质心
        # 用于后续绘制颗粒编号
        cx = int(xs.mean())
        cy = int(ys.mean())


        # ----------------------------------
        # Detect edge particles
        # 检测边界颗粒
        # ----------------------------------

        # 检查当前颗粒是否接触图像的四条边
        #
        # region[0, :]：图像上边缘
        # region[-1, :]：图像下边缘
        # region[:, 0]：图像左边缘
        # region[:, -1]：图像右边缘
        #
        # any()检查是否至少存在一个True像素
        # or表示任意一个条件成立即可
        #
        # 只要颗粒接触任意一条图像外边缘
        # 就将其识别为边界颗粒
        #
        # True：边界颗粒
        # False：非边界颗粒

        touches_edge = (
            region[0, :].any()
            or region[-1, :].any()
            or region[:, 0].any()
            or region[:, -1].any()
        )

        # 如果当前颗粒属于边界颗粒
        # 则将边界颗粒计数增加1
        if touches_edge:
            edge_count += 1


        # ----------------------------------
        # Extract contours
        # 提取颗粒外部轮廓
        # ----------------------------------

        # 将布尔掩膜转换为OpenCV二值图像
        # True转换为255，False转换为0
        #
        # RETR_EXTERNAL：
        # 只提取颗粒的外部轮廓
        #
        # CHAIN_APPROX_SIMPLE：
        # 压缩冗余轮廓点，减少存储空间
        #
        # 下划线_表示不使用轮廓层级信息

        contours, _ = cv2.findContours(
            region.astype(np.uint8) * 255,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        # 将当前颗粒的信息保存为字典
        #
        # id：颗粒编号
        # cx：颗粒质心x坐标
        # cy：颗粒质心y坐标
        # area：颗粒像素面积
        # edge：是否属于边界颗粒
        # contours：颗粒外部轮廓坐标
        #
        # append()将该字典加入颗粒信息列表

        particles.append({
            "id": label_id,
            "cx": cx,
            "cy": cy,
            "area": int(area),
            "edge": touches_edge,
            "contours": contours
        })


    # ======================================
    # 11. Draw boundaries
    # 绘制颗粒轮廓
    # ======================================

    # 复制彩色分割结果
    # 用于绘制颗粒轮廓和编号
    annotated = result.copy()

    # 根据图像尺寸自适应计算轮廓线宽度
    # round()对计算结果取整
    # max()确保线宽至少为1像素
    line_width = max(
        1, round(min(height, width) / 500)
    )

    # 遍历当前图片中所有分割颗粒
    for particle in particles:

        # 根据颗粒的边界属性选择轮廓颜色
        #
        # 红色：边界颗粒
        # 白色：非边界颗粒
        #
        # 当前图像数组采用RGB通道顺序

        color = (
            (255, 0, 0)
            if particle["edge"]
            else (255, 255, 255)
        )

        # 绘制当前颗粒的轮廓
        #
        # annotated：用于绘制的图像
        # contours：当前颗粒的轮廓数据
        # -1：绘制列表中的所有轮廓
        # color：轮廓颜色
        # line_width：轮廓线宽度

        cv2.drawContours(
            annotated,
            particle["contours"],
            -1,
            color,
            line_width
        )


    # ======================================
    # 12. Draw particle IDs
    # 绘制颗粒编号及边界标记
    # ======================================

    # 将NumPy图像矩阵转换为PIL图像
    annotated_image = Image.fromarray(annotated)

    # 创建PIL绘图对象
    # 用于在图像上添加文字
    draw = ImageDraw.Draw(annotated_image)

    # 根据图像较短边长度计算字体大小
    # 取较短边长度的1.8%
    # 字体大小至少为12像素
    font_size = max(
        12, int(min(height, width) * 0.018)
    )

    # 加载指定大小的PIL默认字体
    font = ImageFont.load_default(size=font_size)

    # 遍历所有颗粒
    for particle in particles:

        # 将整数颗粒编号转换为字符串
        label = str(particle["id"])

        # 如果当前颗粒属于边界颗粒
        # 则在编号后面添加字母E
        # E代表Edge particle
        if particle["edge"]:
            label += " E"

        # 在颗粒质心位置绘制编号
        #
        # font：字体类型及大小
        # fill="white"：白色文字
        # anchor="mm"：文字中心与颗粒质心对齐
        # stroke_width=2：文字描边宽度
        # stroke_fill="black"：黑色文字描边
        #
        # 黑色描边用于提高编号的可读性

        draw.text(
            (particle["cx"], particle["cy"]),
            label,
            font=font,
            fill="white",
            anchor="mm",
            stroke_width=2,
            stroke_fill="black"
        )


    # ======================================
    # 13. Save segmentation results
    # 保存当前样品的分割结果
    # ======================================

    # 保存没有轮廓和编号的彩色颗粒分割图
    Image.fromarray(result).save(
        sample_dir / "segmented.png"
    )

    # 保存包含颗粒编号及边界标记的分割图
    annotated_image.save(
        sample_dir / "annotated.png"
    )

    # 将实际颗粒标签矩阵保存为NumPy文件
    #
    # labels.npy储存每个像素对应的颗粒编号
    #
    # 0：背景或未分配区域
    # 1：第1个颗粒
    # 2：第2个颗粒
    # 3：第3个颗粒
    # 以此类推
    #
    # 该文件是后续定量分析的重要基础
    # initial_psd.py通过读取这些文件
    # 计算颗粒面积、等效直径和粒径分布

    np.save(
        sample_dir / "labels.npy",
        labels
    )


    # ======================================
    # 14. Calculate summary statistics
    # 计算当前图片的分割统计数据
    # ======================================

    # 统计未被Watershed分配的前景像素数量
    #
    # binary > 0：属于颗粒前景
    # labels <= 0：没有获得有效颗粒标签
    #
    # 两个条件同时成立时
    # 说明该像素属于未分配的前景区域
    #
    # 该指标可用于检查分割覆盖的完整性
    # 但不能单独证明分割结果是否准确

    unassigned = int(np.count_nonzero(
        (binary > 0) & (labels <= 0)
    ))

    # 计算当前图片的处理时间
    # 当前时间减去开始处理时记录的时间
    # 单位为秒
    #
    # 包括图像读取、分割、可视化和结果保存
    # 并非仅指Watershed算法自身的运行时间

    elapsed_time = time.perf_counter() - start_time

    # 将当前图片的统计结果保存为字典
    # 再加入整个数据集的summary列表
    #
    # sample：样品名称
    # otsu_threshold：Otsu自动阈值
    # max_distance_px：最大距离变换值
    # markers：检测到的种子区域数量
    # particles：有效分割区域数量
    # edge_particles：边界颗粒数量
    # non_edge_particles：非边界颗粒数量
    # unassigned_pixels：未分配前景像素数量
    # runtime_s：当前图片处理时间（秒）
    #
    # round(elapsed_time, 3)保留三位小数

    summary.append({
        "sample": sample_id,
        "otsu_threshold": threshold_value,
        "max_distance_px": float(distance.max()),
        "markers": num_markers,
        "particles": len(particles),
        "edge_particles": edge_count,
        "non_edge_particles": len(particles) - edge_count,
        "unassigned_pixels": unassigned,
        "runtime_s": round(elapsed_time, 3)
    })

    # 在终端输出当前图片的统计结果
    print("Detected markers:", num_markers)
    print("Segmented particles:", len(particles))
    print("Edge particles:", edge_count)
    print("Non-edge particles:", len(particles) - edge_count)
    print("Unassigned pixels:", unassigned)
    print("Runtime:", round(elapsed_time, 3), "s")


# ==========================================
# 15. Export summary CSV
# 导出所有样品的汇总统计表
# ==========================================

# 设置汇总统计文件的保存路径
csv_path = output_dir / "summary.csv"

# 创建并打开CSV文件
#
# "w"表示写入模式
# 如果文件已经存在，则覆盖原有内容
#
# newline=""用于避免额外的空白行
# encoding="utf-8"设置文件字符编码
#
# 注意：该部分位于for循环外部
# 因此只在全部图片处理完成后执行一次

with open(csv_path, "w", newline="", encoding="utf-8") as file:

    # 创建CSV字典写入对象
    #
    # summary[0]表示第一张图片的统计字典
    # keys()获取字典中的所有字段名称
    # list()将字段名称转换为列表
    #
    # fieldnames用于设置CSV表格的列标题

    writer = csv.DictWriter(
        file,
        fieldnames=list(summary[0].keys())
    )

    # 将字段名称写入CSV文件的第一行
    writer.writeheader()

    # 将所有样品的统计数据逐行写入CSV文件
    writer.writerows(summary)


# 输出最终批量处理结果
print("\n" + "=" * 40)

# 提示全部样品处理完成
print("Batch processing completed.")

# 输出实际完成处理的图片数量
print("Processed images:", len(summary))

# 输出汇总统计文件的保存位置
print("Summary saved to:", csv_path)
