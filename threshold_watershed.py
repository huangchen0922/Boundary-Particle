
# 导入文件路径处理库
# Path可以统一处理Windows和macOS的文件路径
from pathlib import Path

# 导入OpenCV图像处理库
import cv2

# 导入NumPy数学计算与矩阵处理库
import numpy as np

# 导入PIL图像读取与保存工具
from PIL import Image


# ==========================================
# 1. File paths
# 设置文件路径
# ==========================================

# 获取当前Python文件所在的项目目录
root = Path(__file__).resolve().parent

# 设置需要进行颗粒分割的原始图像路径
# 当前处理的是Probe1的03号样品
image_path = root / "images/probe1/Au-50nm_Gianluca_x80k_03.png"

# 设置实验结果的保存目录
output_dir = root / "results"

# 如果results文件夹不存在，则自动创建
# exist_ok=True表示文件夹已经存在时不会报错
output_dir.mkdir(exist_ok=True)


# ==========================================
# 2. Load image
# 读取原始图像
# ==========================================

# 使用PIL打开原始显微图像
# convert("RGB")将图像统一转换为RGB三通道格式
# np.array将图像转换为NumPy矩阵
image = np.array(
    Image.open(image_path).convert("RGB")
)


# ==========================================
# 3. Grayscale conversion
# 灰度图像转换
# ==========================================

# 将RGB三通道图像转换为单通道灰度图像
# OpenCV使用加权灰度转换公式
# Gray = 0.299R + 0.587G + 0.114B
# 灰度范围为0至255
# 0代表黑色，255代表白色
gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


# ==========================================
# 4. Gaussian smoothing
# 高斯滤波与图像降噪
# ==========================================

# 使用5×5的高斯滤波核对灰度图像进行平滑
# 目的是减少图像噪声和局部灰度波动
# 避免噪声影响后续的阈值分割
# 最后的0表示由OpenCV自动计算高斯标准差
blurred = cv2.GaussianBlur(gray, (5, 5), 0)


# ==========================================
# 5. Otsu thresholding
# Otsu大津法自动阈值分割
# ==========================================

# 使用Otsu算法自动寻找最佳灰度阈值
# 原理是最大化前景与背景之间的类间方差
#
# blurred：经过高斯滤波的灰度图像
# 0：初始阈值，实际阈值由Otsu自动确定
# 255：前景像素的最大输出值
#
# THRESH_BINARY_INV表示反向二值化
# 因为原始TEM图像中颗粒较暗、背景较亮
# 反向二值化后：
# 白色（255）代表颗粒前景
# 黑色（0）代表图像背景

threshold_value, binary = cv2.threshold(
    blurred,
    0,
    255,
    cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
)


# ==========================================
# 6. Save intermediate results
# 保存中间处理结果
# ==========================================

# 获取原始图像的文件名，不包含.png后缀
# 用于自动命名所有实验输出文件
sample_id = image_path.stem

# 保存灰度图像
cv2.imwrite(
    str(output_dir / f"{sample_id}_gray.png"),
    gray
)

# 保存Otsu二值化图像
cv2.imwrite(
    str(output_dir / f"{sample_id}_threshold.png"),
    binary
)

# 在终端输出当前样品名称和自动计算的阈值
print("Sample:", sample_id)
print("Otsu threshold:", threshold_value)
print("Thresholding completed.")


# ==========================================
# 7. Distance transform
# 距离变换
# ==========================================

# 对二值化图像进行距离变换
# 计算每个前景像素到最近背景像素的距离
#
# DIST_L2表示使用欧氏距离
# 最后的5表示使用5×5距离变换掩膜
#
# 对于近似圆形的独立颗粒：
# 颗粒边缘的距离值较小
# 颗粒中心的距离值通常较大
#
# 距离变换可以帮助寻找相互接触颗粒的中心

distance = cv2.distanceTransform(
    binary,
    cv2.DIST_L2,
    5
)


# ==========================================
# 8. Normalize distance map
# 距离矩阵归一化
# ==========================================

# 原始距离矩阵为浮点数矩阵
# 为了能够以普通灰度图片形式显示
# 将距离值线性映射到0至255
#
# NORM_MINMAX表示最小值-最大值归一化
# astype(np.uint8)将数据转换为8位无符号整数
#
# 注意：归一化仅用于可视化
# 后续算法仍然使用原始距离矩阵

distance_normalized = cv2.normalize(
    distance,
    None,
    0,
    255,
    cv2.NORM_MINMAX
).astype(np.uint8)


# ==========================================
# 9. Generate heatmap
# 生成距离变换热力图
# ==========================================

# 使用TURBO颜色映射将灰度距离图转换为彩色热力图
# 不同颜色表示不同的距离大小
# 蓝色通常代表较小的距离
# 红色通常代表较大的距离
distance_heatmap = cv2.applyColorMap(
    distance_normalized,
    cv2.COLORMAP_TURBO
)

# 将原始二值图像中的背景区域设置为纯黑色
# 避免背景颜色干扰颗粒中心的观察
distance_heatmap[binary == 0] = 0


# ==========================================
# 10. Save distance transform results
# 保存距离变换结果
# ==========================================

# 保存归一化后的灰度距离图
cv2.imwrite(
    str(output_dir / f"{sample_id}_distance.png"),
    distance_normalized
)

# 保存彩色距离变换热力图
cv2.imwrite(
    str(output_dir / f"{sample_id}_distance_heatmap.png"),
    distance_heatmap
)

# 输出整个距离矩阵中的最大距离值
# 对于理想的独立圆形颗粒，该值近似对应最大内切圆半径
print("Maximum distance:", distance.max())
print("Distance transform completed.")


# ==========================================
# 11. Local maxima detection
# 局部极大值检测
# ==========================================

# 导入SciPy的多维图像处理模块
from scipy import ndimage as ndi

# 对原始距离矩阵再次进行高斯平滑
# sigma=2表示高斯滤波的标准差为2像素
# 目的是减少距离矩阵中的微小波动和伪峰值
# 避免同一个颗粒内部产生过多种子点

smooth_distance = ndi.gaussian_filter(
    distance,
    sigma=2
)

# 根据整张图像的最大距离值
# 自适应计算局部极大值检测的邻域半径
#
# 0.15表示取最大距离值的15%
# int将浮点数转换为整数
# max确保该参数至少为3像素
#
# 参数过大可能导致相邻小颗粒漏检
# 参数过小可能导致同一颗粒出现多个种子点
#
# 注意：这里实际控制的是最大值滤波窗口
# 并不是严格的颗粒中心欧氏距离限制

min_peak_distance = max(
    3, int(distance.max() * 0.15)
)

# 使用最大值滤波器寻找局部区域内的最大距离值
#
# size决定正方形滤波窗口的边长
# 例如min_peak_distance=10时
# 窗口大小为21×21像素

local_max = ndi.maximum_filter(
    smooth_distance,
    size=2 * min_peak_distance + 1
)

# 创建局部峰值的布尔掩膜
# 一个像素必须同时满足三个条件：
#
# 条件1：该像素是局部邻域内的最大值
# 条件2：距离值大于全局最大距离的8%
#         用于去除较弱的峰值和部分噪声
# 条件3：该像素必须属于颗粒前景区域
#
# &表示布尔AND运算
# 只有三个条件均为True时才保留该像素

peak_mask = (
    (smooth_distance == local_max)
    & (smooth_distance > 0.08 * distance.max())
    & (binary > 0)
)


# ==========================================
# 12. Generate markers
# 生成分水岭种子点
# ==========================================

# 对峰值掩膜中的连通区域进行编号
# 相互连接的峰值像素被归为同一个种子区域
#
# markers：种子点标签矩阵
# num_markers：检测到的种子区域总数
#
# 标签0表示非种子区域
# 标签1、2、3……表示不同的种子区域

markers, num_markers = ndi.label(peak_mask)

# 复制原始图像用于绘制颗粒中心
# 避免直接修改原始图像
marker_image = image.copy()

# 根据图像尺寸自动确定中心标记圆点的半径
# 取图像较短边长度的0.5%
# 并保证圆点半径至少为3像素

dot_radius = max(
    3, int(min(image.shape[:2]) * 0.005)
)


# ==========================================
# 13. Visualize particle centers
# 可视化颗粒中心种子点
# ==========================================

# 依次遍历所有种子点编号
# range不包含最后一个数值
# 因此使用num_markers + 1
for marker_id in range(1, num_markers + 1):

    # 找到属于当前种子区域的全部像素坐标
    # ys表示行坐标，即y方向
    # xs表示列坐标，即x方向
    ys, xs = np.where(markers == marker_id)

    # 计算当前种子区域的平均坐标
    # 作为可视化标记的位置
    cx = int(xs.mean())
    cy = int(ys.mean())

    # 在原始图像的副本上绘制红色圆点
    # (cx, cy)为圆心坐标
    # dot_radius为圆点半径
    # 当前图像数组采用RGB通道顺序
    # -1表示绘制实心圆
    cv2.circle(
        marker_image,
        (cx, cy),
        dot_radius,
        (255, 0, 0),
        -1
    )

    # 在种子点旁边显示种子编号
    #
    # str将整数编号转换为字符串
    # FONT_HERSHEY_SIMPLEX为字体类型
    # 0.6为字体缩放系数
    # (0, 255, 0)表示绿色
    # 2表示文字笔画粗细

    cv2.putText(
        marker_image,
        str(marker_id),
        (cx + dot_radius, cy),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )


# ==========================================
# 14. Save marker detection result
# 保存颗粒中心检测结果
# ==========================================

# 将NumPy图像矩阵转换为PIL图像并保存
Image.fromarray(marker_image).save(
    output_dir / f"{sample_id}_markers.png"
)

# 输出局部极大值检测参数
print("Minimum peak distance:", min_peak_distance)

# 输出检测到的种子区域数量
# 注意：种子数量不一定等于真实颗粒数量
print("Detected markers:", num_markers)
print("Marker detection completed.")


# ==========================================
# 15. Watershed segmentation
# 分水岭算法分离粘连颗粒
# ==========================================

# 从scikit-image库导入分水岭算法
from skimage.segmentation import watershed

# 使用基于种子点的Watershed进行颗粒实例分割
#
# 原始距离图中，颗粒中心通常为距离峰值
# 对距离矩阵取负值后，峰值变成低谷
# Watershed从不同种子区域出发向周围扩展
# 当不同区域相遇时，形成颗粒之间的分割边界
#
# markers指定分水岭算法的初始种子区域
#
# mask限制分割范围
# 只允许在二值图像的颗粒前景内进行分割
#
# watershed_line=False表示不额外设置零值分界线
# 从而避免因分界线造成额外的颗粒面积损失

labels = watershed(
    -smooth_distance,
    markers=markers,
    mask=(binary > 0),
    watershed_line=False
)


# ==========================================
# 16. Visualize separated particles
# 可视化分离后的独立颗粒
# ==========================================

# 复制原始图像用于生成彩色颗粒分割结果
result = image.copy()

# 创建随机数生成器
# 固定随机种子为42
# 保证相同标签遍历顺序下生成相同的颜色
rng = np.random.default_rng(42)

# 创建列表用于储存颗粒信息
particles = []

# 初始化边界颗粒计数器
edge_count = 0

# 遍历分水岭算法生成的所有颗粒标签
for label_id in range(1, num_markers + 1):

    # 提取当前标签对应的颗粒区域
    # 生成一个二维布尔掩膜
    # True表示属于当前颗粒
    # False表示不属于当前颗粒
    region = labels == label_id

    # 统计当前颗粒的非零像素数量
    # 得到颗粒面积，单位为px²
    area = np.count_nonzero(region)

    # 如果当前标签没有对应的有效像素
    # 则跳过该标签
    if area == 0:
        continue

    # 随机生成RGB三个颜色通道的数值
    # 每个颜色通道的取值范围为0至255
    color = rng.integers(0, 256, size=3)

    # 对颗粒区域进行半透明颜色叠加
    #
    # 50%来自原始图像
    # 50%来自随机生成的颜色
    #
    # 这样可以同时观察原始图像信息和分割结果
    result[region] = (
        0.5 * image[region] + 0.5 * color
    ).astype(np.uint8)

    # 获取当前颗粒内部所有像素的坐标
    ys, xs = np.where(region)

    # 计算颗粒区域的几何质心
    # 所有前景像素具有相同权重
    # 该质心用于后续显示颗粒编号
    cx = int(xs.mean())
    cy = int(ys.mean())

    # ======================================
    # Boundary particle detection
    # 判断颗粒是否接触图像外边界
    # ======================================

    # 检查颗粒掩膜是否接触图像的四条边
    #
    # region[0, :]：图像上边缘
    # region[-1, :]：图像下边缘
    # region[:, 0]：图像左边缘
    # region[:, -1]：图像右边缘
    #
    # any()表示是否至少存在一个True像素
    # or表示只需要满足任意一个条件
    #
    # 只要颗粒接触任意一条图像外边缘
    # 就将其标记为边界颗粒

    touches_edge = (
        region[0, :].any()
        or region[-1, :].any()
        or region[:, 0].any()
        or region[:, -1].any()
    )

    # 如果当前颗粒是边界颗粒
    # 则将边界颗粒计数增加1
    if touches_edge:
        edge_count += 1

    # ======================================
    # Contour extraction
    # 提取颗粒外部轮廓
    # ======================================

    # 将布尔掩膜转换为OpenCV使用的二值图像
    # True转换为255，False转换为0
    #
    # RETR_EXTERNAL表示只提取外部轮廓
    # 不提取颗粒内部孔洞的轮廓
    #
    # CHAIN_APPROX_SIMPLE压缩部分冗余轮廓点
    # 减少轮廓数据占用的存储空间
    #
    # 下划线_表示不使用返回的轮廓层级信息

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
    # contours：颗粒外部轮廓
    # edge：是否为边界颗粒

    particles.append({
        "id": label_id,
        "cx": cx,
        "cy": cy,
        "contours": contours,
        "edge": touches_edge
    })


# ==========================================
# 17. Draw boundaries and IDs
# 绘制颗粒边界和编号
# ==========================================

# 导入PIL中的绘图和字体工具
from PIL import ImageDraw, ImageFont

# 复制彩色分割结果
# 用于绘制颗粒轮廓和编号
annotated = result.copy()

# 根据图像尺寸自动调整轮廓线宽度
# round用于四舍五入
# max确保线宽至少为1像素

line_width = max(
    1, round(min(image.shape[:2]) / 500)
)

# 遍历所有已经保存的颗粒信息
for particle in particles:

    # 根据颗粒的边界属性选择轮廓颜色
    #
    # 红色：接触图像边缘的颗粒
    # 白色：不接触图像边缘的颗粒
    #
    # 此处图像数组的颜色通道顺序为RGB

    color = (
        (255, 0, 0)
        if particle["edge"]
        else (255, 255, 255)
    )

    # 在图像上绘制当前颗粒的轮廓
    #
    # annotated：需要绘制轮廓的图像
    # particle["contours"]：轮廓坐标
    # -1：绘制当前列表中的所有轮廓
    # color：轮廓颜色
    # line_width：轮廓线宽度

    cv2.drawContours(
        annotated,
        particle["contours"],
        -1,
        color,
        line_width
    )

# 将NumPy矩阵转换为PIL图像
annotated_image = Image.fromarray(annotated)

# 创建PIL绘图对象
# 用于在图像上添加文字
draw = ImageDraw.Draw(annotated_image)

# 根据图像较短边长度自动调整文字大小
# 取图像较短边长度的1.8%
# 字体大小至少为12像素

font_size = max(
    12, int(min(image.shape[:2]) * 0.018)
)

# 加载指定大小的PIL默认字体
font = ImageFont.load_default(size=font_size)

# 遍历所有颗粒并添加对应的编号
for particle in particles:

    # 将整数颗粒编号转换为字符串
    label = str(particle["id"])

    # 如果当前颗粒属于边界颗粒
    # 则在编号后面添加字母E
    # E代表Edge particle
    if particle["edge"]:
        label += " E"

    # 在颗粒质心位置绘制文字
    #
    # font：字体类型及大小
    # fill="white"：白色文字
    # anchor="mm"：文字中心与指定坐标对齐
    # stroke_width=2：文字描边宽度
    # stroke_fill="black"：黑色文字描边
    #
    # 黑色描边可以提高文字的可读性

    draw.text(
        (particle["cx"], particle["cy"]),
        label,
        font=font,
        fill="white",
        anchor="mm",
        stroke_width=2,
        stroke_fill="black"
    )


# ==========================================
# 18. Save final results
# 保存最终分割结果
# ==========================================

# 保存没有编号和轮廓线的彩色分割图
Image.fromarray(result).save(
    output_dir / f"{sample_id}_tw_filtered.png"
)

# 保存包含颗粒编号、轮廓及边界标记的分割图
annotated_image.save(
    output_dir / f"{sample_id}_tw_annotated.png"
)

# 将Watershed生成的颗粒标签矩阵保存为.npy文件
#
# 该文件储存的是每个像素对应的颗粒编号
#
# 0代表背景或未分配区域
# 1代表第1个颗粒
# 2代表第2个颗粒
# 3代表第3个颗粒
# 以此类推
#
# 该文件是后续颗粒定量分析的重要基础
# 可以用于计算：
# 颗粒面积
# 面积等效直径
# 等效半径
# 边界颗粒比例
# 颗粒粒径分布PSD

np.save(
    output_dir / f"{sample_id}_tw_labels.npy",
    labels
)


# ==========================================
# 19. Segmentation summary
# 分割结果统计
# ==========================================

# 统计被二值化识别为前景
# 但没有被Watershed分配给任何颗粒的像素
#
# binary > 0表示该像素属于前景
# labels <= 0表示该像素没有获得有效颗粒标签
#
# 该指标可以辅助检查前景分割的完整性
# 但不能单独证明分割结果是否准确

unassigned = np.count_nonzero(
    (binary > 0) & (labels <= 0)
)

# 输出分割实验统计结果
print("------------------------------")

# 检测到的种子区域数量
print("Detected markers:", num_markers)

# 最终具有有效面积的分割颗粒数量
print("Segmented particles:", len(particles))

# 接触图像外边缘的颗粒数量
print("Edge particles:", edge_count)

# 不接触图像外边缘的颗粒数量
print("Non-edge particles:", len(particles) - edge_count)

# 未被分配给任何颗粒的前景像素数量
print("Unassigned foreground pixels:", unassigned)

print("------------------------------")

# 提示整个分水岭分割程序运行结束
print("Watershed completed.")
