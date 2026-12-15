# EXT-03-A6｜复现与断点续跑指南（REPLAY.md）

本目录保存 EXT-03-A6 阶段性实证研究的全部独立脚本、补丁模块、预注册样本表、原始审计表与汇总指标。**未修改任何外部原作者仓库，亦未改动 A0–A5 历史成果。**

---

## 1. 固定研究基线（只读核验）

| 仓库 | 固定基线 SHA | 核验状态 |
|---|---|---|
| `kei4131/quant-math` | `eb2978d2d541d5b2f30e2d89ceda83662ce98f63` | 远端一致 |
| `kei4131/quant-ai` | `c7225849e09d5d0d22d665c1f7dad8452979c11b` | 远端一致 |
| `kei4131/quant-fusion` | `a1c8a9fd3b120d4f9e6fec17c1dc4d478aa06964` | 候选分支 `a6/ext-03-a6` |
| `rosemarycox5334-debug/Self-Evolving_Trader` | `e0e77cf0e5dd73d013dfba61a26d80399ae4a174` | 只读未改 |
| `rosemarycox5334-debug/Detect_support_and_resistance_levels` | `4a61584c22b94aba79a6e363b3f6360a40bb2b07` | 只读未改 |
| `rosemarycox5334-debug/AlphaMaster` | `432f04a120eb149f95ab5c344f81793a22ceed60` | 只读未改 |
| `rosemarycox5334-debug/PA_Agent` | `51e9036b4fa61e518547ccbb8113d4e482942ab7` | 只读未改 |
| `kei4131/autotrade` | `aeb46f6cf8369e805f9fbab389d6b42753b00d37` | 只读未改 |

---

## 2. 本机目录布局（大型数据/模型/缓存位于 git 仓库外）

```text
<WS_ROOT>/
├── quant-fusion/a6/               # 本次提交的脚本、补丁、结果表与报告
├── Self-Evolving_Trader/          # 只读原版仓库
├── AlphaMaster/                   # 只读原版仓库
├── tools/llama/llama-server.exe   # llama.cpp b13304 Windows CUDA 12.4
├── models/                        # 3 个已校验 SHA-256 的开源 GGUF 模型（不入 git）
├── venv/                          # Python 3.12 + PyTorch 2.6.0+cu124
└── cache/
    ├── perp/                      # 47 个月 Binance USD-M 永续 M15/H1/Funding + market_perp.sqlite3
    ├── a6_runs/                   # 完整逐局 JSON、calls.jsonl、cards/*.jsonl（支持断点续跑）
    └── alphamaster_runs/          # 各组 checkpoints/ckpt_step_*.pt 与日志（支持断点续跑）
```

---

## 3. 从零复现步骤

### 3.1 数据准备（免费公开 Binance USD-M 永续归档）
```powershell
python a6/data_perp.py
python a6/episode_schedule.py
```
产出 `a6/results/data_manifest.json`（含 SHA-256）与预注册非重叠样本表 `a6/results/episode_schedule.json`。

### 3.2 本地模型基准测试（A6-0）
```powershell
python a6/bench_llm.py
```

### 3.3 确定性规则基线全量 36 局（V0 / V1 / V2 + 解剖）
```powershell
python a6/run_self.py --arm rule_dummy_v0 --engine v0 --decider dummy --subset all36
python a6/audit_v1.py --arm rule_dummy_v0
python a6/run_self.py --arm rule_dummy_v2 --engine v2 --decider dummy --subset all36
python a6/run_self.py --arm rule_breakout_v2 --engine v2 --decider rule_breakout --subset all36
python a6/run_self.py --arm rule_limit_v2 --engine v2 --decider rule_limit --subset all36
```

### 3.4 `Self-Evolving_Trader` 原版机制＋替代模型断点续跑（A6-1 / A6-2）
`run_self.py` 自动检测 `cache/a6_runs/<arm>/episodes/<episode_id>.json`，已完成的交易局将自动跳过（`[resume skip]`），不会重复推理。

**续跑原版压缩提示词组（保留已完成的前 3 局及 17 张经验卡）：**
```powershell
python a6/run_self.py --arm v0_qwen7b_compact --engine v0 --decider ai --symbol BTCUSDT `
  --subset balanced10 --prompt-mode compact_prompt --cards-per-side 2 --use-cards --write-cards --use-flow `
  --model-file qwen2.5-7b-instruct-q4_k_m.gguf --ctx 24576 --kv q8_0 --port 18090 --max-tokens 512
```

**运行 V1 固定决策审计与 A6-3 逐笔解剖：**
```powershell
python a6/audit_v1.py --arm v0_qwen7b_orig
python a6/audit_v1.py --arm v0_qwen7b_compact
python a6/autopsy.py v0_qwen7b_orig v0_qwen7b_compact rule_dummy_v0 rule_dummy_v2 rule_breakout_v2 rule_limit_v2
```

### 3.5 `AlphaMaster` 检查点汇总与续训（A6-5）
已完整保存每 20 步的 PyTorch 检查点（`native_rl` 至 240 步、`fixed_cs_rl` 至 180 步、`fixed_ts_rl` 至 160 步）。重新汇总当前所有已落盘检查点：
```powershell
<WS_ROOT>/venv/Scripts/python.exe a6/finalize_interim.py
```
