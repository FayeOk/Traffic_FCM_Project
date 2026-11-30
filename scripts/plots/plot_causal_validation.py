import os

import pandas as pd
import matplotlib.pyplot as plt

# 1. 环境配置 (针对 Mac 优化字体)
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 2. 加载与排序数据
data_file_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "..",
    "results",
    "causal_validation_data.csv",
)
df = pd.read_csv(data_file_path)
df_valid = df[(df['spike_occ'] >= 0.2) & (df['spike_occ'] <= 0.95)].sort_values(by='spike_occ')

# 3. 绘图 (调整画布比例，使其更修长)
fig, ax = plt.subplots(figsize=(10, 5.5), dpi=120)

# 学术色调
c_red, c_blue, c_green = '#B03A2E', '#1F618D', '#1E8449'

# 绘制曲线 (纠正标签名称)
ax.plot(df_valid['spike_occ'], df_valid['inferred_n37'], 
        color=c_red, label='路段 -37', linewidth=2, marker='o', markersize=5, markevery=5)
ax.plot(df_valid['spike_occ'], df_valid['inferred_126'], 
        color=c_blue, label='路段 126', linewidth=2, marker='s', markersize=5, markevery=5)
ax.plot(df_valid['spike_occ'], df_valid['all_n114'], 
        color=c_green, label='路段 -114', linewidth=2, marker='^', markersize=5, markevery=5)

# 4. 坐标轴拉长与范围优化 (核心改动)
# 稍微放宽显示范围，防止线条被边框切断
ax.set_xlim(0.18, 0.98) 
ax.set_ylim(-0.02, 1.05)

# 保持刻度数字在原始范围内，增加专业度
ax.set_xticks([0.2, 0.35, 0.5, 0.65, 0.8, 0.95])
ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])

# 标签设置
ax.set_xlabel('扰动占有率 (-114)', fontsize=11, labelpad=12)
ax.set_ylabel('推\n理\n占\n有\n率', fontsize=11, rotation=0, va='center', labelpad=30)

# 视觉装饰
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='both', linestyle='--', linewidth=0.5, alpha=0.5)

# 图例放置在左下角留白处
ax.legend(loc='lower left', frameon=False, fontsize=10, bbox_to_anchor=(0.02, 0.08))

# 调整布局留白，给左侧和下侧标签足够空间
plt.subplots_adjust(left=0.18, bottom=0.18, right=0.95, top=0.9)

# 底部图题
plt.figtext(0.5, 0.03, "图4-12 因果传播效果验证实验", ha="center", fontsize=12)

plt.show()