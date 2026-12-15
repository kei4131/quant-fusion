# EXT-03 正式结项与恢复索引

已确认盈利策略 0。原作者专项暂停，冻结 AlphaMaster 纯 OHLCV 公式搜索，A6-R02 未启动、暂缓。终止 7B 直接生成绝对价格指令路线。保留 V2-R01.1 经济模拟引擎、数学与 AI 联合研究思想及独立 AutoTrade 软件资产。

## 可恢复版本（顺序继承，各阶段只新增文件）

- main 基线 a1c8a9fd3b120d4f9e6fec17c1dc4d478aa06964
- a6/ext-03-a6 75777422fe80407731e7fe88ccb0468ddc1aef28 见 a6/REPLAY.md、EXPERIMENTS.md 和 results 数据清单、失败及对照。
- a6/r01-a fdeb9cecf7bb5d318b15f473026677baeecf6dff 见 a6/r01 的 ENGINE_SPEC、PROTOCOL、freeze.json、LOCAL_HANDOFF 和 TEST_REPORT。
- a6/r01-b b1b6e6039246241e1b897ff2fccae00f64b33395 见 a6/r01_b 的 RESULTS、AUTOPSY、ai_call_forensics.csv、summary_r01b.json、verify_*.json 及 assets_manifest.json。

从新克隆运行 git worktree add --detach ../review 对应完整SHA，运行 git fsck --full。分别在 a6 和 a6/r01_b 以 utf-8-sig 读取 SHA256SUMS，按相对路径先校验原字节（13、6 项通过），余项仅在内存将 LF 转 CRLF 后再核对（26、7 项全部匹配）。历史清单保留。未重跑，未动历史分支及本机缓存、模型、检查点，云端无法保证本机资产完整，恢复前须在原机对照清单。

## 已观察 BTC 三局

224 次真实调用，217 次逐棒决策全部被冻结协议拒收，AI 零成交，两局未成交，一局规划异常终止。事后去围栏仅 14/217 通过引擎，202/217 违反 ATR 距离，216 个可解析内部动作中 214 个意图做多。确定性突破三局正收益不足以确认经济优势。

## 主 GPT 审计保留意见，均未关闭

1. AUTOPSY 和 summary 部分事后 20 小时涨跌幅不一致。
2. 仅现存已完成局未观察到 TP2 混用，已清理缓存不可核验。
3. 锁定止损是否为经济缺陷未独立消融。
4. 固定 OHLC 柱内路径存在方向偏差。
5. 推理延迟未进入实际经济模拟。
6. 主 GPT 未独立复现本机全部原始模型响应。
