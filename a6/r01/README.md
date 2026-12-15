# A6-R01-A · V2-R01.1 离线经济基准

本分支只做工程验收与本机准备。**已确认盈利策略 0 个**。云端仅做确定性测试、历史证据回读及三局有限规则重放。没有运行模型推理、训练、策略选优、交易接口或 R01-B。没有归并 main。

|入口|用途|
|---|---|
|[独立审查](AUDIT.md)|定位旧版缺陷、反例、未决证据|
|[撮合与经济规范](ENGINE_SPEC.md) · [引擎](engine.py)|事件顺序、路径歧义、三档单边成本|
|[验收记录](TEST_REPORT.md) · [测试](test_r01.py) · [验收入口](accept.py)|旧版复现、合成闭环、三局规则复算|
|[冻结协议](PROTOCOL.md) · [适配器](protocol.py) · [摘要](freeze.json)|原长版、历史压缩版、R01 版本边界|
|[实验计划](EXPERIMENT_PLAN.md) · [预注册](config.json)|三个已观察样本，后续另行运行|
|[Windows 交接](LOCAL_HANDOFF.md) · [运行器](run.py) · [复算](verify.py) · [追溯](evidence.py)|本机预检、运行、停止与恢复|

## 版本与边界

远端开始时回读如下。新分支 `a6/r01-a` 从下表 A6 提交派生，开工时无同名远端头。仅增加本目录。保留所有历史负结果与实例，不回写外部源码、旧缓存或原始数据。

|只读来源|提交|
|---|---|
|quant-fusion · a6/ext-03-a6|75777422fe80407731e7fe88ccb0468ddc1aef28|
|quant-fusion · main|a1c8a9fd3b120d4f9e6fec17c1dc4d478aa06964|
|Self-Evolving_Trader|e0e77cf0e5dd73d013dfba61a26d80399ae4a174|
|quant-math|eb2978d2d541d5b2f30e2d89ceda83662ce98f63|
|quant-ai|c7225849e09d5d0d22d665c1f7dad8452979c11b|
|autotrade|aeb46f6cf8369e805f9fbab389d6b42753b00d37|

从 quant-fusion 根执行 `python a6/r01/accept.py`。Python 3.12，依赖版本见 [tests.json](results/tests.json)。外部 [Self](https://github.com/rosemarycox5334-debug/Self-Evolving_Trader/tree/e0e77cf0e5dd73d013dfba61a26d80399ae4a174) 用同级目录 Self-Evolving_Trader 或环境变量 SELF_ROOT 指定，按其 AGPL-3.0 许可证使用。脚本运行时导入，未复制外部仓库。验收无需 GGUF、行情缓存或推理服务。

本版保留价格行为决策框架，**部分行为语义有变化**，包括拒单、失败处理、区间时间、经验归因、执行与 R 口径。不可把旧动作带入新账本宣称闭环等价，也不能推断作者原始业绩。技术条件在云端已测，本机资产和真实模型协议仍待验证。
