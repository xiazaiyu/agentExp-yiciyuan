# AgentExp 亿次元批量论文抽取使用指南（多人自适应分发版）

> **交给 AI Agent 自动操作？**  
> 本包根目录内置了专门给 Agent 看的完整操作手册 **[AGENT_RUNBOOK.md](AGENT_RUNBOOK.md)**。建议同学**先自己在本机把个人 Key 填进 `.env`**（避免在云端聊天记录里明文发送密钥），再把压缩包路径与论文/输出路径发给 Agent，让它严格按 `AGENT_RUNBOOK.md` 执行即可。

本分发包面向多位同学**同时共享亿次元（`yiciyuan.one` / `国产大模型` / `deepseek-v4.1-flash`）账号并发池**执行批量论文经验抽取与评审：

- **自动命中低价 `base` 档**：默认采用经 18 篇盲评验证合格单价最低的 **`--strategy warmup`**（零提示词改动 + 随包内置的 DeepSeek-V4.1 精确分词器逐窗 `max_tokens=1` 快预热），相比直发每条合格经验省约 **30%**。
- **去中心化多人自适应并发**：**不需要同学之间在群里手动分配并发数**！所有人直接用同一条默认命令（`start=6, min=2, max=170`；注：`170` 是单客户端自适应上限，多位同学同时跑时会动态共享同一账号的实时可用并发池）：
  - **1 人独跑（如夜间或空闲时段）**：自动平滑爬坡至 **`170`** 并发（提额后已实测 `170/170` 满负载持续重叠 `≥77s` 零错、100% `base` 命中、首包 P50 `3.42s`）；
  - **5–15 人同时跑或遇到共享池繁忙时段**：温和起步（`6` 路/人，不发生启动撞墙），通过真实首包延迟（TTFE `12s/20s`）与流内限流信号（`gateway_concurrency_limit` / `upstream_stream_truncated`）立即乘性降速，并在触发限流后保持约 **`35s` 冷静观察期**（防止立刻回弹震荡且兼顾多人公平，远离零输出 `base2` 扣费）；
  - **繁忙时段过去或其他同学跑完退出后**：仍在运行的客户端自动感知延迟回落，平滑重新爬高回 `170`。
- **窗口级断点续跑、防强杀记账与渠道保护**：每个成功窗口会立即落盘至 `windows_done.jsonl`（单篇部分窗口失败不再误记为整篇完成，续跑只补齐缺失窗口不重复计费）；每笔 API 用量实时落盘至 `cost-events.jsonl`（强杀也不丢累计费用）；默认开启 `--strict-channel-guard`，异常时主动停机并返回非零退出码；所有异常日志先脱敏密钥再写入。

---

## 第一步：安装环境（推荐 Python 3.11+）

解压 `agentExp-yiciyuan-kit.zip` 并进入目录：

```bash
cd agentExp-yiciyuan-kit

# 方式 A：使用 uv 按锁文件安装（推荐，速度最快）
uv sync --locked --extra yiciyuan

# 方式 B：使用 pip + venv
python3 -m venv .venv
.venv/bin/pip install -e ".[yiciyuan]"
```

> 请确保安装了 `yiciyuan` 依赖组（内含 `openai`、`httpx`、`tokenizers`、`pypdf`），否则无法启用内置 DeepSeek-V4.1 精确分词器。

---

## 第二步：配置老师发给你的个人 API Key

复制 `.env.example` 为 `.env` 并填入你的个人 Key：

```bash
cp .env.example .env
# 编辑 .env，把 YICIYUAN_API_KEY=REPLACE_WITH_YOUR_PERSONAL_KEY 替换为你的真实 Key
```

> **安全提醒**：脚本默认**只读取 `YICIYUAN_API_KEY`**，不会误读其他服务的 `DEEPSEEK_API_KEY`。**切勿将 `.env` 或 Key 上传 Git、发到群聊或打包回传。**

---

## 第三步：离线预检（不消耗任何额度）

先把分配给你的论文（`.md` / `.pdf` / `.txt` 文件夹）放到例如 `./my_papers`，运行离线检查：

```bash
.venv/bin/python scripts/yiciyuan_bulk.py ./my_papers --out ./runs/batch1 --require-exact-tokenizer --check
```

确认输出中出现：
- `[check] tokenizer=exact_v41 strategy=warmup ...`（说明内置精确分词器已就绪）；
- `[check-corpus] papers=... runnable=... over_limit=... read_err=... windows=...`（核对可运行论文篇数、是否超限及平均窗口数正常）。

---

## 第四步：启动正式批量抽取与评审

### 标准推荐命令（默认：抽取 `high` + 评审 `low`）

默认配置已启用**抽取 `high` + 评审 `low`**（45 条同批实测评审省 `27.3%` 费用、提速 `1.36×`，均分 MAE `0.236` 零系统偏差），直接运行即可：

```bash
.venv/bin/python scripts/yiciyuan_bulk.py ./my_papers \
  --out ./runs/batch1 \
  --require-exact-tokenizer
```

*(若个别批次需要评审也用 `high`，追加 `--review-reasoning-effort high`。)*

### 接续旧版 `agentExp-bulk-kit` 已跑进度（无缝断点续跑）

如果之前已经用旧版抽完了一部分论文（旧 Key 已停用），**不要移动原来的论文文件夹和旧的 `--out` 输出文件夹**，直接在新版目录里把论文路径和 `--out` 指回原来位置即可：

```bash
.venv/bin/python scripts/yiciyuan_bulk.py /你原来的论文目录 \
  --out /你原来的输出目录 \
  --require-exact-tokenizer
```

新旧版的 `papers_done.jsonl` 与 `reviews_done.jsonl` 格式 **100% 兼容**，程序会自动跳过所有已完成的论文与评审，接着抽完剩余部分（且已内置修复英文经验混出问题）。

### 大批次切片建议

如果分配到的论文超过 `5,000` 篇，建议按 `3,000–5,000` 篇一个独立 `--out` 目录分批跑（例如 `--offset 0 --limit 3000`、`--offset 3000 --limit 3000`），避免单个 JSONL 过大、方便核对账单和断点续跑。

---

## 第五步：看懂进度日志与回传产物

运行期间每 15 秒打印一行状态，重点看三个指标：
- `conc=14/16 (zone=green)`：当前在途并发 / 自适应上限（多人跑时会自动收敛，单人空闲时段可爬至 `170`）；
- `base 抽=41/54 评=48/63`：实时 `base` 命中率（正常约 `75%–95%`）；
- `估费=$...`：按亿次元当日价表估算的累计费用（含全部预热与失败重试）。

跑完后把 `--out` 目录下的以下文件打包回传即可（**不要回传 `.env`**）：
- `papers_done.jsonl`（抽取结果与轨迹证据；**注意：内含本机绝对路径与论文原文段落**，原文件请保留在本地续跑，对外共享前请按课题组规范处理）
- `reviews_done.jsonl`（评审得分与评语）
- `failures.jsonl`（如有超限、无法读取或部分失败记录）
- `summary.json`、`cost-report-*.json`、`cost-runs.jsonl`、`cost-events.jsonl`（吞吐、命中率、模型/评分规则版本/提示词哈希与防强杀累计成本汇总；注意续跑时 `summary.json` 仅记最后一轮增量，全量总数请按 `papers_done.jsonl`、`reviews_done.jsonl` 与 `cost-report-*.json` 的 `cumulative` 字段核对）

---

## 常见问题

1. **提示 `channel_aborted` 自动中止了怎么办？**  
   说明上游网关通道出现异常（如静默丢失 `system` 提示词或连续丢失思考链），保护机制已主动停机避免浪费额度。请截图发给老师确认账号分组是否被改动。
2. **中途合盖/断网怎么续跑？**  
   直接重新执行**完全相同的命令**（保持 `--out` 目录和参数一致），程序会自动跳过已完成的论文和评审，并在 `cost-runs.jsonl` 中自动累计多轮总成本。**切换 `--review-reasoning-effort` 或模型时请换新的 `--out` 目录。**
3. **需要手动调 `--max-concurrency` 吗？**  
   一般**不需要**。默认 `start=6, min=2, max=170` 已针对多人共享账号与时段波动标定好：空闲时可跑到满速 `170`，拥堵时会自动降速并经短暂冷静期后再平滑回探，不建议私自调高于 `170`。
