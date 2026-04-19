#焦正瑞25361028第三次人工智能编程作业
1. 任务拆解与 AI 协作策略
在本次作业中，我采取了**“模块化拆解、渐进式校验”**的协作策略，避免一次性生成冗长代码导致的逻辑混乱：

基础预处理层：首先引导 AI 完成 pandas 读取和数据清洗（去除 ride_stops=0 的记录），确保数据底座干净。

计算与可视化分离：针对任务 2 和 3，先让 AI 用 numpy 完成底层数值计算，确认逻辑无误后再调用 seaborn 进行绘图配置，确保误差棒（Standard Deviation）的统计意义正确。

复杂逻辑攻坚：针对任务 4 的高峰小时系数（PHF），通过多轮对话确立了以 resample 为核心的计算方案，并对 AI 容易忽略的“重复时间戳”索引问题进行了人工修正。

2. 核心 Prompt 迭代记录
初代 Prompt：帮我写任务 3 的代码，计算每条线路平均搭乘站点数并画图，要带误差棒。

AI 生成的问题：AI 直接在聚合后的均值数据上绘图，导致 seaborn 无法通过原始样本计算标准差，生成的图像缺失误差棒（Capsize）。

优化后的 Prompt：任务 3 的可视化部分，请先从 route_stats 中提取出前 15 条线路的 ID 列表，然后回到原始 DataFrame df 中筛选出这些线路的全量明细数据。最后将这个明细子集传给 sns.barplot，并指定 errorbar='sd'。

改进效果：图表成功显示了各线路站点的波动情况，符合工程统计要求。

3. Debug 记录
记录 A：非唯一索引导致的切片报错
报错现象：KeyError: "Cannot get left slice bound for non-unique label: Timestamp('2018-04-01 09:00:00')"

解决过程：分析发现 ICData.csv 中存在同一秒钟内多条刷卡记录。在使用 .loc[start:end] 切片时，Pandas 无法定位唯一的起始边界。

最终方案：放弃使用 .loc 切片，改为使用布尔索引筛选：df_time[(df_time.index >= start) & (df_time.index < end)]。这不仅解决了报错，还通过“左闭右开”原则确保了小时段统计的严谨性。

记录 B：GitHub 443 端口连接失败
报错现象：Failed to connect to github.com port 443: Could not connect to server

解决过程：这是由于本地 Git 环境无法稳定连接 GitHub 远程服务器。

最终方案：通过 git config --global --unset http.proxy 清理了失效的代理设置，并尝试改用 Gitee 平台进行托管，确保了代码和文件的准时提交。

4. 人工代码审查（逐行中文注释）
以下是任务 4 高峰小时系数（PHF）的核心计算逻辑及审查注释：

Python
# 设置时间索引，这是进行 resample 重采样的大前提
df_time = df.set_index('交易时间')

# 统计每小时刷卡量，找到流量最大的 60 分钟区间起始点
hourly_vol = df_time.resample('1H').size()
peak_start = hourly_vol.idxmax()
peak_volume = hourly_vol.max()  # 这就是公式里的 V

# 使用布尔筛选提取高峰小时内所有原始记录，避开非唯一索引切片的报错
peak_data = df_time[(df_time.index >= peak_start) & (df_time.index < peak_start + pd.Timedelta(hours=1))]

# 计算最大 5 分钟刷卡量 (Vmax5)
# 利用 '5T' 或 '5min' 频率进行重采样，size() 获取每个小区间的人次
vol_5min = peak_data.resample('5T').size()
max_5min_vol = vol_5min.max()

# 根据公式 PHF = V / ( (60/n) * Vmax_n ) 计算
# 这里的 12 代表一个小时内有 12 个 5 分钟
phf5 = peak_volume / (12 * max_5min_vol) if max_5min_vol > 0 else 0

print(f"高峰小时系数 PHF5 为: {phf5:.4f}")
📝 提交内容核对清单
[x] ICData.csv（数据文件）

[x] main.py（完整 Python 代码）

[x] hour_distribution.png（24 小时分布图）

[x] route_stops.png（Top 15 线路均值/标准差图）

[x] performance_heatmap.png（服务绩效热力图）

[x] 线路驾驶员信息/（包含 20 个线路 txt 的文件夹）

[x] README.md（本报告）

本报告结论说明：
通过对 24 小时刷卡量的分析，我们发现城市公交客流呈现明显的双峰结构。而在服务绩效热力图中，头部线路的客流量远超平均水平，说明运力资源高度集中。同时，Top 10 司机的服务人次分布较为均匀，体现了后台排班系统在任务分配上的合理性与公平性。你的姓名-你的学号-第三次人工智能编程作业
1. 任务拆解与 AI 协作策略
在本次作业中，我采取了**“模块化拆解、渐进式校验”**的协作策略，避免一次性生成冗长代码导致的逻辑混乱：

基础预处理层：首先引导 AI 完成 pandas 读取和数据清洗（去除 ride_stops=0 的记录），确保数据底座干净。

计算与可视化分离：针对任务 2 和 3，先让 AI 用 numpy 完成底层数值计算，确认逻辑无误后再调用 seaborn 进行绘图配置，确保误差棒（Standard Deviation）的统计意义正确。

复杂逻辑攻坚：针对任务 4 的高峰小时系数（PHF），通过多轮对话确立了以 resample 为核心的计算方案，并对 AI 容易忽略的“重复时间戳”索引问题进行了人工修正。

2. 核心 Prompt 迭代记录
初代 Prompt：帮我写任务 3 的代码，计算每条线路平均搭乘站点数并画图，要带误差棒。

AI 生成的问题：AI 直接在聚合后的均值数据上绘图，导致 seaborn 无法通过原始样本计算标准差，生成的图像缺失误差棒（Capsize）。

优化后的 Prompt：任务 3 的可视化部分，请先从 route_stats 中提取出前 15 条线路的 ID 列表，然后回到原始 DataFrame df 中筛选出这些线路的全量明细数据。最后将这个明细子集传给 sns.barplot，并指定 errorbar='sd'。

改进效果：图表成功显示了各线路站点的波动情况，符合工程统计要求。

3. Debug 记录
记录 A：非唯一索引导致的切片报错
报错现象：KeyError: "Cannot get left slice bound for non-unique label: Timestamp('2018-04-01 09:00:00')"

解决过程：分析发现 ICData.csv 中存在同一秒钟内多条刷卡记录。在使用 .loc[start:end] 切片时，Pandas 无法定位唯一的起始边界。

最终方案：放弃使用 .loc 切片，改为使用布尔索引筛选：df_time[(df_time.index >= start) & (df_time.index < end)]。这不仅解决了报错，还通过“左闭右开”原则确保了小时段统计的严谨性。

记录 B：GitHub 443 端口连接失败
报错现象：Failed to connect to github.com port 443: Could not connect to server

解决过程：这是由于本地 Git 环境无法稳定连接 GitHub 远程服务器。

最终方案：提交多次直到成功

4. 人工代码审查（逐行中文注释）
以下是任务 4 高峰小时系数（PHF）的核心计算逻辑及审查注释：

Python
# 设置时间索引，这是进行 resample 重采样的大前提
df_time = df.set_index('交易时间')

# 统计每小时刷卡量，找到流量最大的 60 分钟区间起始点
hourly_vol = df_time.resample('1H').size()
peak_start = hourly_vol.idxmax()
peak_volume = hourly_vol.max()  # 这就是公式里的 V

# 使用布尔筛选提取高峰小时内所有原始记录，避开非唯一索引切片的报错
peak_data = df_time[(df_time.index >= peak_start) & (df_time.index < peak_start + pd.Timedelta(hours=1))]

# 计算最大 5 分钟刷卡量 (Vmax5)
# 利用 '5T' 或 '5min' 频率进行重采样，size() 获取每个小区间的人次
vol_5min = peak_data.resample('5T').size()
max_5min_vol = vol_5min.max()

# 根据公式 PHF = V / ( (60/n) * Vmax_n ) 计算
# 这里的 12 代表一个小时内有 12 个 5 分钟
phf5 = peak_volume / (12 * max_5min_vol) if max_5min_vol > 0 else 0

print(f"高峰小时系数 PHF5 为: {phf5:.4f}")
📝 提交内容核对清单
[x] ICData.csv（数据文件）

[x] main.py（完整 Python 代码）

[x] hour_distribution.png（24 小时分布图）

[x] route_stops.png（Top 15 线路均值/标准差图）

[x] performance_heatmap.png（服务绩效热力图）

[x] 线路驾驶员信息/（包含 20 个线路 txt 的文件夹）

[x] README.md（本报告）

本报告结论说明：
通过对 24 小时刷卡量的分析，我们发现城市公交客流呈现明显的双峰结构。而在服务绩效热力图中，头部线路的客流量远超平均水平，说明运力资源高度集中。同时，Top 10 司机的服务人次分布较为均匀，体现了后台排班系统在任务分配上的合理性与公平性。
