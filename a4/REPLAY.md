# A4 数据、配置与复现

三个仓库同级放置，版本见主报告链接。Linux、Python 3.12.14，依赖沿用 requirements.txt，绘图另用 matplotlib。固定 BLAS 单线程，组合批次最多三个进程，CPU 完成。所有脚本从 quant-fusion 根目录执行。只加载自己生成的本地缓存。无需 API 密钥。

```bash
python -m pip install -r requirements.txt
sha256sum -c a3/SHA256SUMS
bash a4/prepare.sh
bash a4/replay.sh
sha256sum -c a4/SHA256SUMS
# 可选图形
python -m pip install matplotlib==3.10.8
python a4/plot.py
```

已有 A3 小时和分钟缓存可跳过 prepare。冷启动会下载 A0、A1 旧清单的公开档案，通过旧版快照日期和临时输出目录复建 A3 行情并逐字节比较 data.csv。没有读取新行情。若供应商修订原文件，应标注数据版本差异。新增 72 份 2021–23 BTC/ETH 现货分钟档案的摘要见 results/early.sha256。首次准备时早期分钟档案与 A1 的文件匹配范围重叠，现已单独存放在 cache/a4/early，重建的 14 个缓存摘要与实验输入一致。每币 1,576,800 个预期分钟、缺 1,073 分钟，缺失保留 NaN，从训练排除跨缺口窗口。正式回放三币各 1,553,940 分钟，完整连续。复现会在三个 a4/results 更新生成物，建议使用单独副本。原始行情、临时文件和可重建的 streams.pkl 不入库。

## 设计及记录范围

- streams.py 把已固定的 A3 经验分数按原时间轴接续，检查每笔可用时间。自行重建 S3 并断言信号相同。B2、E1 由独立动作模块重建并与 A3 逐个计划核对。训练首轮试跑发现负时间偏移被误当成未成交，已改用订单状态。失败试跑未产生有效候选。
- run.py 定义第一轮全部 100 行配置，含原版、单项、现金、等分、不同策略路由和重复对照。core 为 E1/B2/S3，wide 为 E1/E7/B2/S3/S4_permanent/B_confirm/E_confirm，learn 为两币扩张树及 S3。action 前缀改变两币决策，SOL 固定 S3。每个影子模型按自身已成熟订单决定开关，组合现金竞争不会改写影子路径。单独改变成本时固定主口径决策和学习标签，逐档重算本金与扣费。此举测量同一策略的费率敏感性。
- second.py 是观察首轮后形成的组合及压力对照，15 配置 × 3 场景。压力保留按标准成交假设训练的模型，重新执行分钟路径和影子开关。ETH 确认回撤先冻结资金等待一小时，收盘高于信号收盘才按确认价减 0.25 倍信号 ATR，延迟后再等到下一整点。未穿透或未确认释放。BTC 保留 B2 原订单，仅在季度联合模型通过时触发。SOL 质量版只改变经验权重。全部使用原退出。
- fixed.py 读取存下的季度权重直接预测，初始冻结、扩张及等权混合形成 12 个同结构更新对照。support.py 是观察破位切片后追加的 24 个消融配置。按信号时收盘是否低于前 48 小时最低价过滤 E1 或 E_joint，组合搭配 B_joint 和 S3。没有额外阈值搜索。181 行含重复复核及压力场景，不能当作独立策略数。
- thin.py 每年每组 200 次随机删减，同一专家同一季度的提议数量完全相同。只作归因。verify.py 独立校验三库时间、账户、复利、现金、同币互斥、双边费用以及跨脚本结果。基础批次含 157 行配置，用时约 81 秒，复跑 33 文件哈希一致。随后单独复跑 24 行支撑消融及合并汇总，4 文件一致。时间不含新数据下载及探索脚本开发。首轮 100 行内包含对照重复项，例如 B_base 与 B2。

## 文件字典

|阶段|年度、季度及全期|逐单|日权益|
|---|---|---|---|
|首轮|[metrics](results/metrics.csv)|[orders](results/orders.csv.gz)|[daily](results/daily.csv)|
|压力|[second](results/second.csv)|[orders](results/second_orders.csv.gz)|[daily](results/second_daily.csv)|
|学习对照|[refits](results/refits.csv)|[orders](results/refit_orders.csv.gz)|[daily](results/refit_daily.csv)|
|破位消融|[support](results/support.csv)|[orders](results/support_orders.csv.gz)|[daily](results/support_daily.csv)|

[汇总](results/summary.csv)按 stage 和 model 标识配置，收益及回撤为小数。r0、r5、r12、r20 为单边费率下的收益，现金为零，直接用 r12 作对现金增量。be 为全期复利盈亏平衡单边 bp，负数表示需补贴。无成交时不定义。dd 为该期起始净值及期内分钟收盘计算的最大回撤，无法捕捉分钟内极值。usage 和 pending 是平均持仓与冻结资金占权益比。top3 为最大三次正现金利润占全部正现金利润比。季末本金不重置，日表末行仅到快照时刻。quarter 收益以净值结算，订单按信号、成交统计按入场归期，跨界时笔数口径可能不同。

订单 s、post、expire、j、end 为相对 2024-01-01 UTC 的分钟数，分别指信号、提交或计划提交、到期、成交和资金释放。j 为 −1 表示未成交。持仓到最后完整分钟按收盘扣卖费估值，未成交预算到期或末端释放。每笔锁定预算 budget，现金贡献 pnl。先释放再按优先级占用。同币互斥。标准限价需严格穿透，按挂价成交，不使用跳空改善。市价按规定分钟开盘或保护退出收盘近似。没有队列、滑点曲线、可交易容量或部分成交保证。

[资金贡献](results/second_cash.csv)按信号年，单位为相对全期初始本金的现金额。[相关性](results/correlation.csv)为按平仓日聚合的净收益，空闲日填零，稀疏成交可能压低相关系数。[随机原始记录](results/placebo.csv.gz)的 draw 为 −1 时表示实际规则。机器清单见 [candidates.json](candidates.json)。SHA256SUMS 锁定研究代码、权重与数值结果，图表不参与字节校验。下一阶段正式前瞻评价仍需另行确定起点及账户初值。
