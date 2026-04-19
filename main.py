import matplotlib
matplotlib.use('Agg')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
# ==========================================
# 任务 1：数据预处理 [cite: 36108]
# ==========================================
df = pd.read_csv('ICData.csv')   # 默认就是逗号分隔

print(df.head())      # 看前5行
print(df.info())      # 看数据结构
df['交易时间'] = pd.to_datetime(df['交易时间'])

df['hour'] = df['交易时间'].dt.hour
df['ride_stops'] = abs(df['下车站点'] - df['上车站点'])
before = len(df)
df = df[df['ride_stops'] != 0]
after = len(df)
print("删除了：", before - after, "条异常数据")
print(df.isnull().sum())
# ==========================================
# 任务 2：时间分布分析 [cite: 36113]
# ==========================================
print("\n=== 任务2：时间分布分析 ===")
# (a) 早晚时段刷卡量统计（硬性要求：使用 numpy）[cite: 36114]
hours_arr = df['hour'].values
type_arr = df['刷卡类型'].values

# 使用 numpy 布尔索引进行多条件筛选（只统计上车刷卡 即类型=0） [cite: 36115, 36161]
total_boardings = np.sum(type_arr == 0)
# 早峰前：hour < 7 [cite: 36116]
early_morning_count = np.sum((hours_arr < 7) & (type_arr == 0))
# 深夜：hour >= 22 [cite: 36117]
late_night_count = np.sum((hours_arr >= 22) & (type_arr == 0))

early_pct = (early_morning_count / total_boardings) * 100
late_pct = (late_night_count / total_boardings) * 100

print(f"早峰前时段（<07:00）刷卡量：{early_morning_count} 次，占全天上车总量的 {early_pct:.2f}%") # [cite: 36118]
print(f"深夜时段（>=22:00）刷卡量：{late_night_count} 次，占全天上车总量的 {late_pct:.2f}%") # [cite: 36118]

# (b) 24小时刷卡量分布可视化 [cite: 36119]
boarding_df = df[df['刷卡类型'] == 0]
hourly_counts = boarding_df['hour'].value_counts().sort_index()

all_hours = np.arange(24)
counts = [hourly_counts.get(h, 0) for h in all_hours]

plt.figure(figsize=(12, 6))
# 颜色区分规则 [cite: 36122]
colors = ['#FF9999' if h < 7 else '#9999FF' if h >= 22 else '#66C2A5' for h in all_hours]
bars = plt.bar(all_hours, counts, color=colors)

# 图表格式设置 [cite: 36123]
plt.title("全天24小时公交刷卡量分布", fontsize=16)
plt.xlabel("小时", fontsize=12)
plt.ylabel("刷卡量 (次)", fontsize=12)
plt.xticks(np.arange(0, 24, 2)) # 步长为2 [cite: 36121]
plt.grid(axis='y', linestyle='--', alpha=0.7)

# 自定义图例 [cite: 36123]
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#FF9999', label='早峰前 (< 07:00)'),
    Patch(facecolor='#66C2A5', label='常规时段 (07:00 - 21:59)'),
    Patch(facecolor='#9999FF', label='深夜时段 (>= 22:00)')
]
plt.legend(handles=legend_elements)

plt.savefig('hour_distribution.png', dpi=150) # [cite: 36124]
plt.close()
print(">> 已成功保存可视化图像：hour_distribution.png")
# ==========================================
# 任务 3：线路站点分析 [cite: 36125]
# ==========================================
print("\n=== 任务3：线路站点分析 ===")

# 严格遵照题目给定的函数签名 [cite: 36126, 36127, 36165]
def analyze_route_stops(df, route_col='线路号', stops_col='ride_stops'):
    """
    计算各线路乘客的平均搭乘站点数及其标准差。
    Parameters
    ----------
    df : pd.DataFrame  预处理后的数据集
    route_col : str    线路号列名
    stops_col : str    搭乘站点数列名
    Returns
    -------
    pd.DataFrame  包含列：线路号、mean_stops、std_stops，按 mean_stops 降序排列
    """
    # 聚合运算：计算均值与标准差
    stats = df.groupby(route_col)[stops_col].agg(['mean', 'std']).reset_index()
    stats.columns = [route_col, 'mean_stops', 'std_stops']
    # 按均值降序排列，用0填补只有一条记录导致的标准差NaN
    stats = stats.sort_values(by='mean_stops', ascending=False).fillna(0)
    return stats

route_stats = analyze_route_stops(df)
print("【各线路平均搭乘站点数 (前10行)】：")
print(route_stats.head(10)) # [cite: 36128]

# Seaborn 水平条形图可视化 [cite: 36129]
top15_route_ids = route_stats.head(15)['线路号'].tolist()
# 从原数据中提取这 15 条线路的明细数据，供 seaborn 计算误差棒
df_top15 = df[df['线路号'].isin(top15_route_ids)]

plt.figure(figsize=(10, 8))
sns.barplot(
    x='ride_stops',
    y='线路号',
    data=df_top15,
    orient='h',
    palette="Blues_d",         # 指定色板 [cite: 36131]
    order=top15_route_ids,
    errorbar='sd',             # 使用标准差作为误差棒 [cite: 36130]
    capsize=0.3                # 误差棒宽度 [cite: 36130]
)

plt.title("乘客平均搭乘站点数最高的15条线路", fontsize=16) # [cite: 36132]
plt.xlabel("平均搭乘站点数 (均值±标准差)", fontsize=12) # [cite: 36132]
plt.ylabel("线路号", fontsize=12) # [cite: 36132]
plt.xlim(left=0) # [cite: 36132]

plt.savefig('route_stops.png', dpi=150) # [cite: 36133]
plt.close()
print(">> 已成功保存可视化图像：route_stops.png")