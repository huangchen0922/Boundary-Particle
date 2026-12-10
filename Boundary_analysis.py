
# 导入文件路径处理库
# 用于读取文件和创建文件夹
from pathlib import Path

# 导入Pandas数据分析库
# 用于读取CSV文件、处理表格和统计数据
import pandas as pd

# 导入NumPy数学计算库
import numpy as np

# 导入Matplotlib绘图库
# 用于生成柱状图、饼图等统计图表
import matplotlib.pyplot as plt


# ==========================================
# 1. File paths
# 设置输入和输出文件路径
# ==========================================

# 获取当前Python文件所在的项目根目录
root = Path(__file__).resolve().parent

# 设置输入文件路径
# 读取batch_watershed.py批量分割后生成的summary.csv
# 该文件包含每张图片的颗粒数量及边界颗粒数量
input_path = (
    root / "results/batch_watershed/summary.csv"
)

# 设置边界颗粒分析结果的保存目录
output_dir = root / "results/boundary_analysis"

# 自动创建输出文件夹
# parents=True：允许同时创建上级文件夹
# exist_ok=True：文件夹已经存在时不会报错
output_dir.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. Load segmentation data
# 读取批量颗粒分割数据
# ==========================================

# 使用Pandas读取CSV文件
# df是DataFrame，即二维数据表格
df = pd.read_csv(input_path)

# 从完整样品名称中提取样品编号
#
# str.split("_")：按照下划线拆分字符串
# str[-1]：提取拆分后的最后一个部分
#
# 例如：
# Au-50nm_Gianluca_x80k_25
# 提取后得到：25
#
# 创建新的sample_id列，方便后续绘图

df["sample_id"] = (
    df["sample"].str.split("_").str[-1]
)


# ==========================================
# 3. Calculate boundary particle ratio
# 计算每张图片的边界颗粒比例
# ==========================================

# 边界颗粒比例计算公式：
#
# R = N_edge / N_total × 100%
#
# edge_particles：接触图像外边缘的颗粒数量
# particles：图像中分割得到的颗粒总数
#
# replace(0, np.nan)：
# 如果某张图片的颗粒总数为0
# 则将分母替换为NaN，避免除以0
#
# NaN表示缺失或无效的数值
#
# 将计算结果保存到新的boundary_ratio_percent列

df["boundary_ratio_percent"] = (
    df["edge_particles"]
    / df["particles"].replace(0, np.nan)
    * 100
)


# ==========================================
# 4. Overall statistics
# 计算总体统计数据
# ==========================================

# 对所有图片的颗粒数量求和
# 得到整个数据集的颗粒总数
total_particles = df["particles"].sum()

# 对所有图片的边界颗粒数量求和
edge_particles = df["edge_particles"].sum()

# 对所有图片的非边界颗粒数量求和
non_edge_particles = df["non_edge_particles"].sum()

# 检查整个数据集是否包含有效颗粒
# 如果颗粒总数为0，则主动抛出错误
# raise ValueError用于终止程序并提示错误原因
if total_particles == 0:
    raise ValueError("No particles found.")

# 计算整个数据集的总体边界颗粒比例
#
# Overall ratio =
# 所有边界颗粒总数 / 所有颗粒总数 × 100%
#
# 该结果按照每张图片的颗粒数量进行加权
# 颗粒较多的图片对总体比例的影响更大

overall_ratio = (
    edge_particles / total_particles * 100
)

# 计算每张图片边界颗粒比例的算术平均值
# 每张图片具有相同权重
# 与overall_ratio的计算方法不同
# mean()默认忽略NaN缺失值
mean_ratio = df["boundary_ratio_percent"].mean()

# 计算不同图片之间边界颗粒比例的样本标准差
#
# Pandas的std()默认使用ddof=1
# 即分母为有效数据数量减1
#
# 标准差越大，说明不同图片之间的
# 边界颗粒比例差异越明显
#
# 单位为百分点（percentage points）
# 注意：这里不是PSD中的几何标准差sigma_g
std_ratio = df["boundary_ratio_percent"].std()


# ==========================================
# 5. Export CSV
# 导出边界颗粒统计数据表
# ==========================================

# 从原始DataFrame中选择需要保存的五列数据
#
# sample_id：样品编号
# particles：颗粒总数
# edge_particles：边界颗粒数量
# non_edge_particles：非边界颗粒数量
# boundary_ratio_percent：边界颗粒比例
#
# copy()创建独立的数据表副本

statistics = df[[
    "sample_id",
    "particles",
    "edge_particles",
    "non_edge_particles",
    "boundary_ratio_percent"
]].copy()

# 将统计结果保存为CSV文件
#
# index=False：不额外保存DataFrame的行索引
# float_format="%.4f"：浮点数保留四位小数
#
# CSV文件可以使用Excel、WPS或Origin打开

statistics.to_csv(
    output_dir / "boundary_statistics.csv",
    index=False,
    float_format="%.4f"
)


# ==========================================
# 6. Plot settings
# 设置全局绘图参数
# ==========================================

# rcParams用于统一设置Matplotlib的绘图格式
#
# font.size：默认字体大小
# axes.labelsize：坐标轴标签字体大小
# axes.titlesize：图表标题字体大小
# figure.dpi：图形显示时的分辨率
# savefig.dpi：保存图片时的默认分辨率
#
# 600 DPI适合用于高清实验报告图片

plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "figure.dpi": 150,
    "savefig.dpi": 600
})

# 为每张样品图片生成一个横坐标位置
#
# len(df)：DataFrame中的数据行数
# 如果有13张图片，则len(df)=13
#
# np.arange(13)生成：
# [0, 1, 2, ..., 12]
#
# 这些数字用于确定柱状图中每个柱子的位置

x = np.arange(len(df))


# ==========================================
# 7. Boundary particle ratio
# 绘制每张图片的边界颗粒比例柱状图
# ==========================================

# 创建画布和坐标轴
#
# fig：整个图形对象
# ax：图形中的坐标轴对象
# figsize=(10, 5)：画布宽10英寸、高5英寸

fig, ax = plt.subplots(figsize=(10, 5))

# 绘制边界颗粒比例柱状图
#
# x：每个柱子的横坐标位置
# boundary_ratio_percent：柱子的高度
# color：柱子的填充颜色，这里为蓝色
# edgecolor：柱子的边框颜色
# linewidth：柱子边框的线宽
#
# bars用于保存生成的柱状图对象
# 方便后面在柱子上添加数值标签

bars = ax.bar(
    x,
    df["boundary_ratio_percent"],
    color="#4472C4",
    edgecolor="black",
    linewidth=0.6
)

# 绘制一条水平参考线
# 表示整个数据集的总体边界颗粒比例
#
# overall_ratio：参考线对应的纵坐标数值
# color：红色
# linestyle="--"：虚线
# linewidth：参考线宽度
# label：图例中显示的文字
#
# :.2f表示数值保留两位小数

ax.axhline(
    overall_ratio,
    color="#C0504D",
    linestyle="--",
    linewidth=1.5,
    label=f"Overall ratio: {overall_ratio:.2f}%"
)

# 在每个柱子的上方显示对应的百分比数值
#
# fmt="%.1f%%"：
# 数值保留一位小数，并添加百分号
#
# padding=3：文字与柱子之间的间距为3点
# fontsize=9：数值标签的字体大小

ax.bar_label(
    bars,
    fmt="%.1f%%",
    padding=3,
    fontsize=9
)

# 设置横坐标刻度的位置
ax.set_xticks(x)

# 使用样品编号替换默认的数字刻度
# 例如01、03、05、07、25等
ax.set_xticklabels(df["sample_id"])

# 设置横坐标名称
ax.set_xlabel("Sample ID")

# 设置纵坐标名称
ax.set_ylabel("Boundary particle ratio (%)")

# 设置图表标题
ax.set_title("Boundary Particle Ratio per Image")

# 设置纵坐标的显示范围
#
# 下限固定为0
# 上限为最大边界颗粒比例的1.3倍
# 为柱子上方的百分比标签预留空间
#
# max(5, ...)确保纵坐标上限至少为5%

ax.set_ylim(
    0,
    max(5, df["boundary_ratio_percent"].max() * 1.3)
)

# 添加水平方向的网格线
# axis="y"表示按照纵坐标刻度绘制网格线
# alpha=0.25表示网格线的透明度
ax.grid(axis="y", alpha=0.25)

# 显示图例
# 用于说明红色虚线的含义
ax.legend()

# 自动调整图表布局
# 尽可能避免标题、坐标轴和文字被遮挡
fig.tight_layout()

# 保存600 DPI高清PNG格式图片
# bbox_inches="tight"用于减少图片周围多余的空白
fig.savefig(
    output_dir / "boundary_ratio.png",
    dpi=600,
    bbox_inches="tight"
)

# 保存PDF矢量图
# 矢量图放大时线条和文字不会因像素不足而模糊
fig.savefig(
    output_dir / "boundary_ratio.pdf",
    bbox_inches="tight"
)

# 关闭当前图形，释放内存
plt.close(fig)


# ==========================================
# 8. Particle count comparison
# 绘制边界与非边界颗粒数量对比图
# ==========================================

# 创建第二个图形
fig, ax = plt.subplots(figsize=(10, 5))

# 首先绘制非边界颗粒数量
# 使用蓝色柱子表示不接触图像边缘的颗粒

ax.bar(
    x,
    df["non_edge_particles"],
    color="#4472C4",
    label="Non-boundary particles"
)

# 再绘制边界颗粒数量
# 使用橙色柱子表示接触图像边缘的颗粒
#
# bottom=df["non_edge_particles"]：
# 将橙色柱子叠加在蓝色柱子的上方
#
# 这种绘图方式称为堆叠柱状图
# Stacked Bar Chart
#
# 每个完整柱子的高度等于：
# 非边界颗粒数量 + 边界颗粒数量
# 即该图片中的颗粒总数

ax.bar(
    x,
    df["edge_particles"],
    bottom=df["non_edge_particles"],
    color="#ED7D31",
    label="Boundary particles"
)

# 设置横坐标刻度位置
ax.set_xticks(x)

# 设置横坐标的样品编号
ax.set_xticklabels(df["sample_id"])

# 设置横坐标名称
ax.set_xlabel("Sample ID")

# 设置纵坐标名称
ax.set_ylabel("Number of particles")

# 设置图表标题
ax.set_title("Particle Count per Image")

# 添加水平网格线
ax.grid(axis="y", alpha=0.25)

# 显示图例
# 蓝色：非边界颗粒
# 橙色：边界颗粒
ax.legend()

# 自动调整图形布局
fig.tight_layout()

# 保存高清PNG格式的颗粒数量对比图
fig.savefig(
    output_dir / "particle_count.png",
    dpi=600,
    bbox_inches="tight"
)

# 保存PDF矢量格式的颗粒数量对比图
fig.savefig(
    output_dir / "particle_count.pdf",
    bbox_inches="tight"
)

# 关闭当前图形
plt.close(fig)


# ==========================================
# 9. Overall particle distribution
# 绘制总体边界颗粒分布饼图
# ==========================================

# 创建一个6×6英寸的正方形画布
fig, ax = plt.subplots(figsize=(6, 6))

# 绘制饼图
#
# 输入的数据为：
# 非边界颗粒总数和边界颗粒总数
#
# Matplotlib根据两组数据的数量自动计算比例
#
# labels：两个扇形区域的名称
# colors：两个扇形区域的颜色
#
# autopct="%1.2f%%"：
# 在扇形内部显示百分比，保留两位小数
#
# startangle=90：
# 从90度方向，即饼图顶部开始绘制
#
# wedgeprops：设置扇形区域的边框属性
# edgecolor="white"：白色分隔线
# linewidth=1.5：分隔线宽度

ax.pie(
    [non_edge_particles, edge_particles],
    labels=[
        "Non-boundary particles",
        "Boundary particles"
    ],
    colors=["#4472C4", "#ED7D31"],
    autopct="%1.2f%%",
    startangle=90,
    wedgeprops={
        "edgecolor": "white",
        "linewidth": 1.5
    }
)

# 设置饼图标题
ax.set_title("Overall Boundary Particle Distribution")

# 自动调整图表布局
fig.tight_layout()

# 保存600 DPI高清饼图
fig.savefig(
    output_dir / "boundary_distribution.png",
    dpi=600,
    bbox_inches="tight"
)

# 保存PDF矢量格式饼图
fig.savefig(
    output_dir / "boundary_distribution.pdf",
    bbox_inches="tight"
)

# 关闭当前图形
plt.close(fig)


# ==========================================
# 10. Export summary
# 导出总体边界颗粒统计报告
# ==========================================

# 使用f-string将统计结果转换为字符串
#
# f-string可以将变量直接插入字符串中
# \n表示换行
# :.4f表示数值保留四位小数
#
# 统计报告包含：
# 1. 图像总数
# 2. 颗粒总数
# 3. 边界颗粒总数
# 4. 非边界颗粒总数
# 5. 总体边界颗粒比例
# 6. 单张图片边界比例的平均值
# 7. 边界比例的样本标准差

summary_text = (
    f"Number of images: {len(df)}\n"
    f"Total particles: {total_particles}\n"
    f"Boundary particles: {edge_particles}\n"
    f"Non-boundary particles: {non_edge_particles}\n"
    f"Overall boundary ratio: {overall_ratio:.4f}%\n"
    f"Mean image boundary ratio: {mean_ratio:.4f}%\n"
    f"Standard deviation: {std_ratio:.4f} percentage points\n"
)

# 创建并打开TXT统计报告文件
#
# "w"表示写入模式
# 如果文件已经存在，则覆盖原有内容
#
# encoding="utf-8"表示使用UTF-8字符编码
#
# with open可以在写入结束后自动关闭文件

with open(
    output_dir / "boundary_summary.txt",
    "w",
    encoding="utf-8"
) as file:

    # 将总体统计报告写入TXT文件
    file.write(summary_text)


# ==========================================
# 11. Print results
# 在终端输出最终统计结果
# ==========================================

# 输出由45个等号组成的分隔线
print("=" * 45)

# 输出当前分析程序的名称
print("Boundary Particle Analysis")

# 输出分隔线
print("=" * 45)

# 将统计数据表转换为字符串并输出
#
# index=False表示不显示DataFrame的行索引
# 使终端中的统计表格更加整洁

print(statistics.to_string(index=False))

# 输出由45个减号组成的分隔线
print("-" * 45)

# 输出整个数据集的总体统计结果
print(summary_text)

# 输出实验结果的保存路径
print("Results saved to:", output_dir)

# 提示边界颗粒统计分析已经完成
print("Boundary analysis completed.")
