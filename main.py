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
