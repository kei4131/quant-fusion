# 模型与提示词冻结

|版本|固定证据及 SHA-256|用途|
|---|---|---|
|Self 长版|sim/prompt.py · 464e81bdb6d6f6d1af160a9eaded0eba6f3e582298356b03b15b9a79ec890db5|只读参考，含外部 8 个种子文本的单独摘要|
|A6 压缩版|run_self 两个 compact 构造函数的源码顺序连接 · 612a6de7773181d534a0de6236594a7004a0adaca5535e18b5ff5fada491b81f|只读参考，代表提交时源码，不能给历史每次请求倒签版本|
|R01 压缩版|protocol.py · 10602b744f1bf2351be6af3698b73360e8f4605a08661ccc83d438cd1d24833c|唯一准备运行的模型组，叠加下述状态与协议澄清|

[freeze.json](freeze.json) 还绑定引擎、运行器、外部源码、A6 适配源、配置、行情清单和样本表。文本 UTF-8，通用换行规范化。运行时对清单按键排序、紧凑 JSON、非 ASCII 原字节算 SHA-256，结果 `8b781ed9fcf95d6844b99bfe3d7fb91b0a4e2bdd4d6e981e247e57117e77d213`。每次保存完整 messages、哈希、实际渲染模板哈希、输入长度、种子、返回体、用量和解析状态，逐个文件入检查点摘要。测试和文档以 Git 版本为准。

## 真实请求约束

- 本地 Qwen2.5-7B-Instruct-Q4_K_M，llama.cpp，单槽，ctx 24576，K/V 均 q8_0，temperature 0.3，每局从 4131 加局内请求序号，最多 512 输出。不扩窗、不切模型。A6/results/llm_benchmark.json 第 4–18 行与 bench_llm.py 270 为 36864，llm_benchmark_all.csv 第 6 行为 32768。原长版平均 29298.6 token，报告 JSON 解析率 1、协议通过率 0.4。24576 取自 REPLAY.md 的压缩指令，不能套用长版成绩。实际 GGUF、程序摘要及服务属性需本机取证。
- 仅回环地址。先用 /apply-template 和 /tokenize 检查长度，保留 512+64。超长停止，真实 usage 差异超过 8、缺用量、截断或非 stop 均记无效。未假定估算长度与真实推理完全一致。示例中的 M15 行号以最新 0 为基准，隐藏绝对时间、样本编号和卡片成熟时间。
- 规划必须返回单个 JSON 对象，键恰为 cycle、upper、lower、skip、reason。cycle 仅极速上涨、极速下跌、上涨通道、下跌通道、震荡区间，H1 和 M15 是时间粒度。upper > lower > 0，skip 为整数 0 或 5–50，不跳时宽度至少为当时 3 ATR。reason 为字符串。
- 决策和管理键为 cycle、upper、lower、reason、action、side、entry、sl、tp1、tp2、flow_effect。后者为字符串，无影响写 none。区间始终要求正且有序，宽度不足规划时 3 ATR 不更新边界。所有字段必填，非有限值、布尔价、重复键、额外正文、未知动作均拒绝。

|动作|字段与状态|
|---|---|
|hold|side 空串，四个价格全 0|
|cancel|同 hold，且必须有挂单|
|place_limit、place_stop|空仓无单，side 为 buy 或 sell。买要求 sl < entry < tp1 ≤ tp2，卖要求 sl > entry > tp1 ≥ tp2，四价严格为正，TP1 距入场 ≥ 当前 3 ATR。突破须在收盘外侧|
|modify|持仓时 side 空串，entry、sl 填 0，不改目标填 0。至少一项外延，半仓后只许改 TP2，止损锁死|

响应不合法不重试，不转为任何规则信号。规划失败终止并标 invalid_plan，决策失败标 invalid_no_action，执行校验失败标 rejected，已有保护仍有效。服务异常停止留档。没有强制方向、主动平仓或新因子。与旧版有实际行为差异，尤其是去除自动重画与容错、拒绝无效参数、反馈修正账本、有限卡片和终点处理。所有差异在真实推理前固定。

## 经验与历史版本

从空库开始。只对无错误且已结束的本组局，取已接受的非 hold 动作，在同一真实模拟截止时刻比较动作前后两份状态各自被动运行的 5bp 净 R。后续不追加模型决策，若仍持仓按截止收盘退出。每张卡记录动作、方向、周期、简短原因、两支 R 与差值。这是有限窗口归因，窗口受实际结束时刻影响，不能当作无偏动作价值。只在下一局取 end 严格早于该局起点且同周期的最近正差、非正差各至多两张。规则和 AI 不共享卡，不读旧 V0 卡训练。

历史混版核对用 evidence.py 按 arm 扫描 steps.extra.trace.system 中的决策文本，检查字面量“tp2 绝不能填 0”，并按旧版 system、换行三短横换行、user 拼接哈希比对 calls.jsonl 行号。不同整轮哈希可能只来自行情或重试。两种字面状态同时存在才标该条款混用，只有一种也仅覆盖已保存的 trace。缺失、孤立重试、措辞等价和未完局不能靠摘要排除。云端历史值为空，详见 [审查](AUDIT.md)。
