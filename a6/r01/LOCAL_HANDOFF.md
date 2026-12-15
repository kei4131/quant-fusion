# Windows / Gemini 交接

留待主 GPT 独立审查和后续授权。本轮不启动 AI。目标是三局新的离线闭环。不要运行原 run_self、原数据构建、训练或自动追加样本。以下使用本机 PowerShell，未在云端实际调用 Windows 或 CUDA。

## 1. 独立检出和预检

在终端 A 从原工作区取同级独立工作树。首次执行。将交付报告中的 40 位 SHA 粘贴到提示处。原工作树、cache/perp、cache/a6_runs、原版 Self 均保留。若工作树已存在，跳过 fetch 和 worktree add，核对 HEAD 后再运行其余命令。

```powershell
$ErrorActionPreference = 'Stop'
$ws = 'C:\Users\fake\.gemini\antigravity\scratch\ext-03-a6'
$repo = "$ws\quant-fusion-r01"
$py = "$ws\venv\Scripts\python.exe"
$env:SELF_ROOT = "$ws\Self-Evolving_Trader"
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$pin = Read-Host 'R01-A full SHA'
if ($pin -notmatch '^[a-f0-9]{40}$') { throw 'Invalid SHA' }
git -C "$ws\quant-fusion" fetch origin refs/heads/a6/r01-a
if ($LASTEXITCODE -or ((git -C "$ws\quant-fusion" rev-parse FETCH_HEAD) -ne $pin)) { throw 'Wrong remote' }
git -C "$ws\quant-fusion" worktree add --detach $repo $pin
if ($LASTEXITCODE) { throw 'Checkout failed' }
Set-Location $repo
if ((git rev-parse HEAD) -ne $pin) { throw 'Wrong checkout' }
if ((git -C $env:SELF_ROOT rev-parse HEAD) -ne 'e0e77cf0e5dd73d013dfba61a26d80399ae4a174') { throw 'Wrong Self' }
& $py a6/r01/accept.py
if ($LASTEXITCODE) { throw 'Acceptance failed' }
& $py a6/r01/run.py check
if ($LASTEXITCODE) { throw 'Asset mismatch' }
& $py a6/r01/evidence.py
if ($LASTEXITCODE) { throw 'Old log read failed' }
& "$ws\tools\llama\llama-server.exe" --version
```

核对 56 项、冻结摘要、原 A6 数据摘要和依赖版本。记录实际模型 SHA-256、服务程序 SHA-256、GPU/驱动、版本与启动参数。A6 提及 b13304 和 Python 3.12，但仓库没有可用的原始 GGUF 对照摘要，需同本机既有校验记录核对。未通过先留档，禁止改清单或用 cloud_rule 绕过。evidence 输出需保存，记录每组调用行数、tp2 条款、trace 与行号匹配、未匹配覆盖和三局是否已有完成档。服务器和扩展不可用时停止，不下载模型，不切付费服务。

## 2. 同样本规则对照

终端 A，使用唯一写入进程，不并行启动第二份同组脚本。

```powershell
& $py a6/r01/run.py rule
if ($LASTEXITCODE) { throw 'Rule failed' }
& $py a6/r01/verify.py rule
if ($LASTEXITCODE) { throw 'Rule ledger failed' }
```

## 3. 后续获准后才启动推理

终端 B 前台运行已有服务软件，专用回环端口。端口被占用先查明原因，不接管其他实例。保存启动输出，确认 K、V 都显示 q8_0，单槽 24576，无 YaRN。

```powershell
$ws = 'C:\Users\fake\.gemini\antigravity\scratch\ext-03-a6'
& "$ws\tools\llama\llama-server.exe" -m "$ws\models\qwen2.5-7b-instruct-q4_k_m.gguf" -c 24576 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 --cache-reuse 256 -np 1 --port 18090 --host 127.0.0.1 -b 1024 -ub 512
```

终端 A 就绪后核查模板和分词端点。以下检查不生成回复。程序另外检查 /props 的 default_generation_settings.n_ctx 与 model_path，无法从这些字段证明实际二进制、KV 类型和驱动一致，需结合启动输出。

```powershell
$base = 'http://127.0.0.1:18090'
Invoke-RestMethod "$base/health"
Invoke-RestMethod "$base/props" | Select-Object model_path, default_generation_settings
$probe = Invoke-RestMethod "$base/apply-template" -Method Post -ContentType 'application/json' -Body '{"messages":[{"role":"user","content":"probe"}]}'
if (!$probe.prompt) { throw 'Template unavailable' }
$body = @{content=$probe.prompt; add_special=$true; parse_special=$true} | ConvertTo-Json
$tok = Invoke-RestMethod "$base/tokenize" -Method Post -ContentType 'application/json' -Body $body
if (!$tok.tokens.Count) { throw 'Tokenizer unavailable' }
```

仅在上述核验完成且已获准时从终端 A 运行。不得在网页或第三方客户端另发试单或推理。

```powershell
& $py a6/r01/run.py ai
Get-Content "$ws\cache\a6_r01\ai\register.json" -Encoding UTF8
```

确认三局均到终态再运行 `& $py a6/r01/verify.py ai`。检查 invalid_plan 和 errors，复算通过也不代表响应有效。

## 4. 停止和恢复

另开终端 C。要停止规则组将路径末尾 ai 改为 rule。先等当前调用返回并保存。运行器每次推进前检查 STOP。确认运行器退出后，在 B 用 Ctrl+C 停止本次服务器。突然断电或强制结束可能留下未决请求。

```powershell
$ws = 'C:\Users\fake\.gemini\antigravity\scratch\ext-03-a6'
$arm = "$ws\cache\a6_r01\ai"
New-Item -ItemType File -Path "$arm\STOP" -Force
Get-Content "$arm\register.json" -Encoding UTF8
```

恢复时只重命名停止标记，在 C 执行下行。随后按原参数重启 B（若已退出），A 中确认环境后重新运行同一条 run.py ai。不得清空或移除缓存。

```powershell
Rename-Item "$arm\STOP" ("STOP.saved." + (Get-Date -Format yyyyMMddHHmmss))
```

- 已完成局验证摘要并跳过模型调用，依序重新生成派生卡。旧 A6 仅有整局跳过，旧中断局从头重跑会改变种子序列。R01 不自动从头重启未完成局。
- 本版每次推进写同目录临时文件，刷新后原子替换 checkpoint.json。保存市场时间、计划、订单、仓位、账本、调用计数、日志摘要、成熟卡、归因快照、配置和数据绑定。局内恢复沿用已落盘的真实回答。位于检查点之外的完整下一条回答在请求一致时只消费一次。固定种子与序号可重建，未保存 GPU 内部状态、KV 或采样器内存，不能保证未生成的后续回复逐位一致。
- 只有 request 无 answer、服务异常、哈希漂移、模板不兼容或文件损坏时，保全整目录并停止报告，禁止删请求重试、补样或跨版拼接。硬中断后 register 可能滞后，以检查点和调用文件联合核对。需要重新起局时只可另立新实验并明确标注，当前程序不提供清空开关。

## 5. 回传

原始输出只写 cache/a6_r01/{rule,ai}。保全 register.json、cards.json、各局 checkpoint.json、calls/*.json、实际配置与服务日志。checkpoint.state 中 turns 为动作和错误，bars 为每棒现金账与结算输入，book.events 为订单成交与资金费，book.ambiguity 为替代路径，reviews 为动作前后状态。先回传三局全量状态表、错误数、实际调用数与耗时、资金费与三档 R、复算输出、旧版证据覆盖和配置摘要。不要提交原始行情、模型、密钥或私人路径日志到 Git。未成交、未完成和异常局均保留。
