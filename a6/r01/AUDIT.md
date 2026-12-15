# 独立源码审查与问题登记

定位按 [固定版本](README.md) 行号。S 表示外部 Self，A 表示 quant-fusion/a6，V2 表示 A/patches/self_engine_v2.py。复现列为 test_r01.py 中去掉 test_ 的测试名，或明确写出的静态核查步骤。旧代码在原路径导入，未打补丁。严重程度按对成交、经济账本和下一轮决策的潜在影响确定，不推算历史损失。

## 已确认问题

|位置|触发条件与机制|经济影响及级别|最小复现或证据|旧结果与 R01 处理|
|---|---|---|---|---|
|S/sim/engine.py 141–146、541–548|买限价 103，下一棒 O100 H101 L99。只判 L≤103 就按原价记账|直接，高|v0_outside、marketable、stops|旧成交 103 越界。新按 100 成交，若新开盘不满足则等待。V2 186–217 已有开盘改善，不重复归罪|
|S/sim/rules.py 18–51，V2 482–489|真值检查放过负价，逆序 TP2 还可被静默拉平|直接，高|old_negative_stop、price_validation、tp2，另以买 100/96/105/103 调 enforce|旧可接受负 SL 或改 TP2 到 105。新拒绝非正或逆序，单独保留明示 rr1 夹取|
|S/sim/engine.py 655–666，V2 468–488|已有挂单仍收到第二个 place，未检查 pending|改成交路径，高|old_overwrite、replace_atomic、cancel_expiry_duplicate|旧 100 被 101 覆盖。新保留原单，显式替换全量重校验，AI 须先撤单|
|V2 220–267|多仓 100，SL96，目标 105/110，开盘 113 后跌到 90，全棒 SL 优先抹掉开盘已跨目标|直接，高|v2_gap_profit、gap_profit、gap_stop|旧止损。新先按开盘平两半，毛额 +13。开盘价格改善幅度仍属模拟|
|V2 57–83、235–236、327–347、404，A/data_perp.py 189–205|入场记棒头，TP1 与退出记棒尾，并把毫秒资金费规整至分钟。早已出场仍可能被下一边界计费|直接，高|v2_late_funding、funding_boundary、funding_sign_quantity|旧 (0,900] 计入 900 秒，无法分辨早退。新按模拟穿越与原始结算时点归并，早退后 0 费，同刻先结算，分批后半量|
|V2 327–355，S/sim/engine.py 390–426|父类先算动作归因，子类后写含资金费净 R|影响学习，高|v2_review_order、real_state_feedback|单次下单跨资金费的旧 action_R 与结果不等。新同账本被动回放，单动作无后续干预时相等|
|V2 413–423、524–552|买限价 99，SL95，开 90。主引擎同价进出，被动分支直接返回 −1R，且一般被动路径没有结算表|影响学习，高|passive_gap、limit_gap_beyond_sl|旧被动 −1R。新毛额 0，5bp 净 −0.0225R，动作和不动共用 advance|
|A/audit_v1.py 128–131、165–196，S/sim/engine.py 491–501|旧最后一棒仍可决策，V1 窗口末索引加一且含右端，冻结末棒下单可能在窗口外成交|改变审计结果，高|v1_extra_bar、terminal_bar_no_new_order|旧极简末棒指令在下一棒成交。新末棒只执行已有订单和收尾，末棒不再下单。不能由此推定五笔全受此项影响|
|S/sim/engine.py 644–653、488–490|重画时提示截到 j−1 而区间 ATR 取 j。初始带宽也等首个激活棒收完才赋值|影响触区，中|legacy_rezone_clock、clock|旧 320 取到 319。新统一到已闭合 320，初始带宽固定在规划时。未证明旧 AI 看过未来棒|
|A/run_self.py 135–147，S/sim/config.py 24，S/sim/prompt.py 126–185|压缩决策只写周期五选一，示例只给买卖，且“至少等于 tp1”与空单方向相冲突|改变拒单率，高|检查两句，json、tp2、manage_after_partial|旧可能给 M15、残留价位或混淆空单。新明确五种状态、空字段和对称不等式，双向合法指令通过|
|A/run_self.py 331–385、390–413、455–464|中断时仅从调用行数续种子，跳过现有整局 JSON。卡片先于整局存盘可产生孤立记录|影响重跑与后续输入，高|对照旧文件存在分支，pending_resume、resume_mid_position、reuse_answer、interrupted_journal|旧无局内恢复。新持久化完整状态和调用日志，重建卡片，未决请求停止。未证明旧数据重复发卡|
|A/run_self.py 264–271，A/REPLAY.md 65–70，A/EXPERIMENTS.md 46–56|按 balanced10 续压缩分组，样本为 001/004/008…，与已完成 001/002/003 不同|可改变样本，中|对照 A/results/episode_schedule.json 第 4–15 行及 source|旧命令无法从头复现已报顺序。新逐项冻结三局 ID、时间、状态与索引，不走旧 subset|

## 假设、澄清和待验证事项

|位置|触发机制与性质|经济影响及级别|最小复现或核查|旧结果与 R01 结论|
|---|---|---|---|---|
|V2 270–290|卖限价 102，O100 H103 L91 C100。先低后高和先高后低的入场后轨迹不同|直接，高，假设|v2_prior_high、same_bar、entry_after_low|旧可用全棒低价获利。新主路径仍持仓，替代路径出场，标歧义。无法证明真实先后|
|V2 106–146|跳空改变实际风险，限价不一定 maker，0bp 仍含资金费|直接，中，口径|fixed_r_gap、cost_recompute|旧实际价分母与混合费率属选择。新事前风险 4，实际 7，损失 −1.75R。独列毛额和三档，不沿用混合费率|
|S/sim/engine.py 668–701，V2 492–495|持仓时请求移动 SL 或挂单时 modify|潜在高，未复现绕过|old_locked_modify、partial_lock、replace_atomic|原实现已锁 SL，未找到通过原 modify 绕过挂单校验。新拒绝非法修改并留痕|
|A/audit_v1.py 96–102，A/autopsy.py 132–151|买单开盘 102、盘中回撤至 100 也会命中 gap_fav，按 fb+4/80 收盘量后续收益|解释偏差，中|代入 o=102、fpx=100，查看 fwd_R 下标|旧标志不能识别价差或精确持有时长。新用事件时刻，不把事后路径放进输入|
|S/sim/ai_decider.py 71–83，S/microstructure/replay.py 23–47、96–110，context.py 7–26，tradeflow.py 82|秒与毫秒并存，快照异常旧版可退回纯 PA|潜在中，未证泄漏|flow_future、clock|旧有截止约束。新以已收 M15 重算，as_of 超前即拒绝，不恢复真实深度|
|A/run_self.py 46–56，S/sim/data.py 35–46、52–84，A/data_perp.py 153–163|旧清理变量未清 lru_cache，跨标的同进程切换有风险。表内 SMA14 与运行时 Wilder 不同|潜在中|查看缓存装饰器和 rolling/ewm，clock|未证明历史串币。新单标的直接读表、重算、注入封闭 H1|
|S/sim/ai_decider.py 105–149、188–220，S/sim/cards.py 461–476|无效响应回退、重试后仍可保留动作，旧卡已有成熟过滤|行为差异，高|model_invalid_plan、invalid_turn、cards_mature|新无效规划登记终止，动作显式不变，不自动纠偏。新卡还要求严格早于局首|
|A/run_self.py 138–142、373–385，A/EXPERIMENTS.md 46–56|源文件有显式 tp2 条款，历史日志只存整轮哈希，存在运行中改版疑点|潜在高，未决|evidence.py 读取每局 trace 并匹配 calls 行|云端缺原文，mixed_observed 为 null。新逐次保存全文与冻结摘要|
|A/bench_llm.py 270，A/results/llm_benchmark_all.csv 6，A/REPLAY.md 70|36864 脚本、32768 基准和 24576 压缩运行用途不同|可截断，中|对照三处并执行 context|未推定实际服务参数。新仅压缩 24576，超预算停止，服务端需本机核验|

## 历史证据边界

[两份原 CSV 的扫描](results/historical.json) 得原长版 2/2、压缩版 3/3 越界，且各自 2/2、3/3 出现 V1 分歧。依赖旧标志，非五局逐笔重新推理。V1 原注释已承认非等价。五局有 278 次调用，另载中断 108 和 7，共 393，距任务背景 399 差 6。19 张卡与表内 1+1+7+9+1 一致。无法把差额归因给特定调用或版本。历史长短提示组、旧结果与中断记录不改不补。
