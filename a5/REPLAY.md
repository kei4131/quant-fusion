# EXT-03-A5 离线复现

## 版本与存放

全部成果集中在 quant-fusion/a5。另两自研库只读。七个完整 Git 克隆同级，名称与 GitHub 一致。见 [固定版本](pins.json) 和 [提交树、许可证摘要与提交数](results/sources.csv)。接续时七个 origin/main 与固定 SHA 相同，版本差为零，三个 kei4131 仓库连接权限均为 pull、push，外部项目仅 pull。开始时自研三库各有六个提交、仅 main，未发现既有 a5 路径。quant-fusion 此后使用包含本目录的交付提交，其余六个检出 pins 中的确切提交。外部三个 AGPLv3 项目及 Detect 的 GPLv3 项目在本地从各自仓库加载，遵守各自 LICENSE。本目录只放研究脚本和衍生结果，不再分发外部源码、原始行情或基础模型。运行时无需安装交易终端。

在一份全新的 quant-fusion 检出中执行，目录外的同名仓库如已存在请先确认版本。Linux x86-64，Python 3.12.14，4 核 CPU，16 GiB 内存。Torch 为 CPU 版，PyQt6 仅满足 PA 数据模块的传递导入，无需显示器。制图用 Matplotlib 与 Noto Sans CJK 字体，当前机器注册的字体族为 Noto Sans CJK JP。

```bash
python - <<'PY'
import json, pathlib, subprocess
for repo,rev in json.load(open('a5/pins.json')).items():
    if repo.endswith('/quant-fusion'):
        continue
    d=pathlib.Path('..')/repo.split('/')[-1]
    if not d.exists():
        subprocess.run(['git','clone','https://github.com/'+repo+'.git',str(d)],check=True)
        subprocess.run(['git','-C',str(d),'checkout','--detach',rev],check=True)
    assert subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD'],text=True).strip()==rev
PY
python -m venv ../a5-env
source ../a5-env/bin/activate
python -m pip install torch==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r a5/requirements.txt
sha256sum --quiet -c a5/SHA256SUMS
python a5/check.py
(cd ../Self-Evolving_Trader && python -m pytest -q tests/test_{entry_bar,execution_review,card_environment,manual_decision,micro_replay}.py)
# 全量重建会重写副本内的 a5/results。只在临时克隆执行。
bash a5/replay.sh
git diff --stat -- a5/results
```

上游脚本通过环境变量选择行情。请在无项目专用变量的干净 shell 中运行。check.py 可直接用归档数值复算 96 行账户、检查 PA 路由、支撑标签、模型权重、换手和费用。加 --cache 会额外复算 275 行 Alpha 收益、核对 12 组行情及 15 局引擎路径。校验清单针对提交文件；异机浮点、压缩格式或供应商数据变更须分开核对。研究使用固定种子 4131，作者随机局为 42，ShiftPlacebo 内置 20260814 并依赖进程 hash，故入口另设 PYTHONHASHSEED。不要导入未知 pickle、旧模型检查点或外来缓存。

## 数据复建和边界

- a4/prepare.sh 仅准备数据和 A1 特征。A0 的 180 个小时档案、A1 的 120 个档案按原清单校验，其中用到现货分钟 72 个。A3 的 150 个压缩包和 6 个尾段 API 响应复建在临时目录，原 data.csv 逐字节相同。2026-12-15 03:00 UTC 排他。分钟串为每币 1,052,640 + 501,300 行。common.py 复核连续性和 OHLC，取原始成交量列，与作者 Binance 格式对齐。以 UTC 自然边界合成 15、60、240、1440 分钟，只保留完整柱。[校验](results/data.json)为行数和 time/O/H/L/C/volume 小端 float64 矩阵 SHA-256。预测、训练与经济计算不读取边界以后行情。
- [A 股清单](results/stocks.csv)用腾讯公开未复权日线，按每两年请求 2018–25。哈希覆盖每行前六列紧凑 JSON，供应商附加信息不入样本。作者 adj_factors 中按代码排序，取其 MD5 训练、测试桶各前 12 只符合 00/30/60 前缀的股票，000029 缺首段而剔除。使用作者 apply_factor 后复权、to_symbol、run_walkforward 和概率模型。保留其末端因子缩放 tick 的行为，不能排除这一尺度选择受样本末端影响。A 股样本不是原作者私有股票池。对股票复算保留原脚本尾段可能缩短的反应窗口，币种明确排除最后 51 根及跨分段的训练标签。
- [黄金来源和哈希](results/gold_inputs.json)分别锁定两份公开替代数据。emjeh 的 M5 按原始时间聚合，取 2023 至 2025-12-01 04:15 记录，未补齐闭市、缺失或末端不完整分桶。Snail000 的 2025 年 6 月 21 个工作日按 time_msc 聚合 bid 与笔数，路径冲突走作者 tick 读取器，bid/ask 乘 100 适配作者存储。两源各自时间不换算、不拼接，均无作者私有 MT5 基准的等价保证。单独的 Dukascopy 查询返回 503，未入结果。
- A5 新实验分币、分段从单位本金起步。所有日历均已观察。黄金和 A 股只是各自公开源覆盖段。A4 对照从原成交提案流水重算，跨年延续账户。A4 初期 72 个额外分钟档案未用到，本轮无需拟合 A4。

## 本地模型 B

本机使用原版 sim.runner.run_one、AIDecider 和经验卡库，只把 llm.chat 绑定到本机 GGUF。脚本隔离每次运行的卡库和逐局落盘目录，禁止复用已有调用日志，不建立外部服务。请使用干净仓库，勿运行原项目联网入口。未传模型时不会自动选择远程 API。

```bash
# 已运行 common.py 后，可直接重放已提交的两次 B 响应，不需要模型依赖
python a5/local.py --replay a5/results/B_plan.jsonl --max-calls 2 --out cache/a5/recorded
cmp a5/results/B_partial.json cache/a5/recorded/partial.json
cmp a5/results/B_plan.jsonl cache/a5/recorded/calls.jsonl

# 以下仅用于自行推理
python -m pip install llama-cpp-python==0.3.38 --only-binary=llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
curl -fLsS https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf -o cache/a5/qwen.gguf
echo '6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e  cache/a5/qwen.gguf' | sha256sum -c -
python a5/local.py --gguf cache/a5/qwen.gguf --max-calls 2 --asset BTC --start 960 --out cache/a5/B1
python a5/local.py --replay cache/a5/B1/calls.jsonl --max-calls 2 --asset BTC --start 960 --out cache/a5/B2
```

归档使用未加载额外微观快照的默认模式。另有 --market 从 flow.py 生成的独立 SQLite 数据库注入作者订单流和分布摘要，会改变提示哈希，不可用该模式重放默认响应。重新生成可能受硬件和推理库影响。首次推理及重试在本机共耗时约 23 分钟。原生成过程在第 2 次写出后中断。仓库入口用 --max-calls 2 在下一次调用前退出。第一次无效响应会触发上游警告，适配器没有填写供应商专用 finish_reason，判定以实际 JSON 解析和转移状态为准。

--start 为从 2024 元旦开始的 M15 开盘索引，--count 多局间隔 336 根，单币按时间顺序发卡。--max-calls N 允许只验证前 N 次请求，在下一次请求前写 partial.json 并退出，重放时也要指定同一上限。重放逐次匹配 system、user 合并哈希，无补写。原始局文件包含行情和完整提示，仅留本机。替代接口 temperature 0.3，未给输出上限时取 512，种子为 4131 加调用序号。B 只作流程验证。CPU 建议 16 GiB 内存，默认 3 线程。可自行安装兼容 GPU 版 llama-cpp-python 并传 --gpu-layers -1。小模型 32K 空卡建议预留至少 6 GiB 显存，估计值未实测。积累卡片后的完整决策文本可超过 20 万字符，需要另外核对模型实际上下文及 KV 缓存，不能只提高 --ctx 或静默删卡。本机入口允许替换兼容的指令 GGUF，须另记模型摘要。
