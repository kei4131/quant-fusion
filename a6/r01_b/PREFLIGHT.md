# A6-R01-B 执行前预检与历史证据核查报告 (`PREFLIGHT.md`)

本报告完整记录 A6-R01-B 任务书第四节要求的 **8 项执行前预检** 与 **3 项 A6 历史遗留问题取证调查**。所有校验均在独立建立的本机工作树（从固定 `a6/r01-a` 基线签出至 `a6/r01-b`）中实测完成，未重新下载任何既有模型或数据，未覆盖 A6 或 AlphaMaster 缓存。

---

## 一、8 项执行前预检结果（8/8 通过）

| # | 检查项 | 预期基准 | 实测结果 | 判定 |
|---|---|---|---|---|
| 1 | 远端候选 `a6/r01-a` SHA 回读 | `fdeb9cecf7bb5d318b15f473026677baeecf6dff` | `git ls-remote origin refs/heads/a6/r01-a` 与本地 `HEAD` 均为 `fdeb9cecf7bb5d318b15f473026677baeecf6dff` | **PASS** |
| 2 | 外部 `Self-Evolving_Trader` 固定 SHA | `e0e77cf0e5dd73d013dfba61a26d80399ae4a174` | `git rev-parse HEAD` 精确一致，工作区 `git status --short` 为空（只读未改） | **PASS** |
| 3 | 56 项确定性技术测试 (`a6/r01/accept.py`) | 56/56 通过且无失败/跳过 | `Ran 56 tests in 5.63s — OK` (`0 failed, 0 errors, 0 skipped`) | **PASS** |
| 4 | A6 行情数据文件摘要 (`run.py check`) | 匹配 `a6/results/data_manifest.json` | `CHECK_EXIT=0`，3 个 parquet 文件 SHA-256 与行数逐字节匹配（详见下表） | **PASS** |
| 5 | 冻结配置摘要 (`freeze_sha256`) | `8b781ed9fcf95d6844b99bfe3d7fb91b0a4e2bdd4d6e981e247e57117e77d213` | `accept.py` 与 `run.py check` 实算摘要完全一致 | **PASS** |
| 6 | 本地 GGUF 模型文件校验 | 匹配本机既有拉取记录 | `qwen2.5-7b-instruct-q4_k_m.gguf` SHA-256 = `2bada8a7450677000f678be90653b85d364de7db25eb5ea54136ada5f3933730`（与本机拉取清单完全一致） | **PASS** |
| 7 | `llama.cpp` 版本、参数及 GPU 状态 | CUDA 单槽、ctx=24576、q8_0 KV、无 YaRN | `llama-server.exe` `1.1.1-dev (build 13304, commit 2dbf557c4)`，`n_slots=1, n_ctx_slot=24576`，RTX 4060 Laptop GPU `8188 MiB` 驱动 `566.07` | **PASS** |
| 8 | 历史提示词与调用取证 (`evidence.py`) | 保存完整证据并解释 3 个历史问题 | `EVIDENCE_EXIT=0`，原始 JSON 已保存至本机 `cache/a6_r01/evidence.json`，脱敏摘要见 `historical_evidence_summary.json` | **PASS** |

---

## 二、核心资产密码学摘要（复核清单）

### 2.1 本地行情数据 (`cache/perp/`)

| 文件 | SHA-256 | 校验状态 |
|---|---|---|
| `BTCUSDT_M15.parquet` | `958604ed25131386367606a085059c9b70e9cbe1882b15df1d54c989faf17174` | `run.py check` 精确匹配 |
| `BTCUSDT_H1.parquet` | `c01c5a6bef585655179f7a022a0cfcdc8fc99c53da82af01173b168fb8ca97e0` | `run.py check` 精确匹配 |
| `BTCUSDT_funding.parquet` | `53edd71aeba4427b07f898dc2177f9663744efa16fd6820f4099a61132a1104f` | `run.py check` 精确匹配 |

### 2.2 推理引擎、模型与计算环境

| 组件 | 规格 / 版本 / SHA-256 |
|---|---|
| 操作系统 | Windows 11 Home China (`10.0.26100`) |
| CPU / RAM | AMD Ryzen 9 7940HX (`16C/32T`) / `31.22 GB` RAM |
| GPU / 驱动 | NVIDIA GeForce RTX 4060 Laptop GPU (`8188 MiB` VRAM) / Driver `566.07` |
| Python 环境 | Python `3.12.0`，PyTorch `2.6.0+cu124 (CUDA: True)`，pandas `3.1.2`，numpy `2.5.5`，pyarrow `26.0.1`，httpx `0.29.0` |
| GGUF 模型 | `qwen2.5-7b-instruct-q4_k_m.gguf`（SHA-256: `2bada8a7450677000f678be90653b85d364de7db25eb5ea54136ada5f3933730`） |
| 推理服务二进制 | `llama-server.exe` `1.1.1-dev (build 13304, commit 2dbf557c4, Clang 22.1.8 Windows x86_64)`（SHA-256: `623d1f00c4531e2bf5f23a54131297eb614f3c832444cf978b983caaf69c5f40`） |
| 实际启动参数 | `-c 24576 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 --cache-reuse 256 -np 1 --port 18090 --host 127.0.0.1 -b 1024 -ub 512`（严禁 YaRN） |
| 端点实测探测 | `/health`、`GET /props`、`POST /apply-template`、`POST /tokenize` 均在启动后立即通过，实测 `n_slots = 1`、`n_ctx_slot = 24576`、`kv_unified = false` |

---

## 三、三项 A6 历史遗留问题的本机取证结论

通过运行 `a6/r01/evidence.py` 并交叉核对本机 `cache/a6_runs/` 原始调用日志（`calls.jsonl`）、局文件（`episodes/*.json`）与历史服务日志（`cache/llama_*.log`），三个历史疑点均已获得**可核实事实级**解答（完整结构化摘要见 `historical_evidence_summary.json`）：

### 问题 1：压缩提示词组 (`v0_qwen7b_compact`) 的 `tp2` 约束是否混用？

- **核查结论**：**否（`mixed_observed = false`）**。
- **已核实事实**：
  - `v0_qwen7b_compact` 全部 3 个已完成历史局（`a6_btc_001`、`a6_btc_002`、`a6_btc_003`）共享**唯一一个**系统提示词 SHA-256：`6e155cd6df7c4e4125b5d8d01f6d6f5448a638fa61a49bd31cc90ab014c5d11e`，且全部包含显式 `tp2` 要求（`explicit_tp2 = true`）。此前不含显式 `tp2` 的试跑在完成 0 局时已被清空重跑，故未与后续 3 局混用。
  - `v0_qwen7b_orig` 全部 2 个已完成历史局（`a6_btc_001`、`a6_btc_004`）同样共享**唯一一个**系统提示词 SHA-256：`13e9432f73ebcd7fdc67d140770afebda7bd8b92da9943d91351d851b3ef5ec4`（`explicit_tp2 = false`，原版长提示词）。
  - 两个历史 AI 组的已完成局（`a6_btc_001..004`）与本轮 R01-B 预注册三局（`a6_btc_009`、`a6_btc_010`、`a6_btc_015`）**交集为空**。

### 问题 2：历史 `393` 次与 `399` 次（以及磁盘 `400` 行）调用统计差异从何而来？

- **核查结论**：**完全源于 `v0_qwen7b_compact` 被中断的第 4 局（`a6_btc_004`）在不同统计时间点的实时增量快照，并非丢失或伪造调用**。
- **已核实事实**：
  - `v0_qwen7b_orig/calls.jsonl` 磁盘固定为 **`170` 行** = `62` 次已完成调用（`a6_btc_001`: 52 + `a6_btc_004`: 10）+ `108` 次被中断的第 3 局尾部调用。
  - `v0_qwen7b_compact/calls.jsonl` 包含 **`216` 次已完成调用**（`a6_btc_001`: 83 + `a6_btc_002`: 129 + `a6_btc_003`: 4）以及被中断第 4 局（`a6_btc_004`）的追加记录：
    - `07:38:02 UTC`（写入 `EXPERIMENTS.md` 时）：第 4 局已落盘 `7` 行 → `216 + 7 = 223`，合计 `170 + 223 = 393`。
    - 随后 60 秒收尾等待期间（写入最终汇报时）：第 4 局再落盘 `6` 行 → `216 + 13 = 229`，合计 `170 + 229 = 399`。
    - `07:39:53 UTC`（终止进程前最后一个在途请求落盘）：第 4 局再落盘 `1` 行 → `216 + 14 = 230`，合计 `170 + 230 = 400`（与当前本机磁盘精确一致）。

### 问题 3：`24576`、`32768`、`36864` 三种上下文配置差异从何而来？

- **核查结论**：**源于基准脚本 (`bench_llm.py`) 与实际压缩组运行参数不同，叠加 `llama.cpp` 对超过模型原生训练长度的自动截断（clamping）**。
- **已核实事实**：
  - 基准测试阶段：`bench_llm.py` 对 `Qwen2.5-7B-q8kv` 传入了 `-c 36864`，而 `llama-server` 检测到模型原生 `n_ctx_train = 32768`，在日志中明确告警 `W llama_context: n_ctx_seq (36864) > n_ctx_train (32768)` 并将实际分配槽位截断为 `n_ctx_slot = 32768`。因此 `llm_benchmark.json` 记录了请求值 `36864`，而 `llm_benchmark_all.csv` 记录了实际生效值 `32768`。
  - 实际压缩组运行阶段（`llama_run_18090.log`）：显式传入 `-c 24576` 且未开启 YaRN，服务端实际初始化 `n_ctx_slot = 24576`。
  - 本轮 R01-B 严格冻结并实测核验为 `n_ctx_slot = 24576`（无 YaRN，无截断告警）。

---

## 四、预检结论

全部 8 项执行前预检 100% 通过，模型、数据、代码、引擎与冻结配置摘要均无任何实质不一致；三项历史疑点均已由本机原始文件完整溯源。预检后按授权顺序直接执行了三局确定性规则对照与三局冻结真实 AI 独立闭环。
