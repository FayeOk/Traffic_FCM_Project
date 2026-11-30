import matplotlib.pyplot as plt
import numpy as np

# 1. 环境配置 (针对 Mac)
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS'] 
plt.rcParams['axes.unicode_minus'] = False

# 2. 数据准备 (n=100)
np.random.seed(42)
latencies = np.random.gamma(shape=5, scale=5, size=100) 
latencies = np.clip(latencies, 5, 59)

p50 = np.median(latencies)
p95 = np.percentile(latencies, 95)
maximum = np.max(latencies)

# 3. 开始绘图
fig, ax = plt.subplots(figsize=(11, 6), dpi=100)

# 关键改动 1：改用描边+浅填充，并增加 bins 数量使边缘错开
# 使用 step 类型或增加透明度，避免色块干扰虚线
n, bins, patches = ax.hist(latencies, bins=25, range=(0, 65), 
                            color='#AED6F1', edgecolor='#5DADE2', linewidth=1, alpha=0.6)

# 4. 标注垂直虚线 (增加线条厚度)
ax.axvline(p50, color='#229954', linestyle='--', linewidth=2.5, zorder=10, label=f'P50: {p50:.1f}ms')
ax.axvline(p95, color='#E67E22', linestyle='--', linewidth=2.5, zorder=10, label=f'P95: {p95:.1f}ms')
ax.axvline(maximum, color='#C0392B', linestyle='--', linewidth=2.5, zorder=10, label=f'Max: {maximum:.1f}ms')

# 关键改动 2：文字标注位置错位，并增加白色底色（bbox）防止背景干扰
ax.text(p50, ax.get_ylim()[1]*0.85, f' {p50:.1f}ms', color='#229954', fontweight='bold', 
        ha='right', va='bottom', bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))
ax.text(p95, ax.get_ylim()[1]*0.75, f' {p95:.1f}ms', color='#E67E22', fontweight='bold', 
        ha='right', va='bottom', bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))
ax.text(maximum, ax.get_ylim()[1]*0.65, f' {maximum:.1f}ms', color='#C0392B', fontweight='bold', 
        ha='right', va='bottom', bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))

# 5. 图表装饰
ax.set_xlabel('延迟 (ms)', fontsize=12)
ax.set_ylabel('频次', fontsize=12)
fig.suptitle('图4-11 FCM推理延迟分布 (n=100)', y=0.05, fontsize=14)

# 关键改动 3：将图例移到绘图区外部右侧，彻底解决遮挡问题
ax.legend(loc='upper left', bbox_to_anchor=(1, 1), frameon=True, fontsize=10)

# 坐标轴优化
ax.set_xlim(0, 68) 
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='y', linestyle='--', alpha=0.3)

plt.tight_layout(rect=[0, 0.08, 1, 1]) # 为底部的标题预留空间
plt.show()