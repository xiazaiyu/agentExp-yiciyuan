# Agent 执行手册（`agentExp-yiciyuan-kit`）

本文件是给 **AI Coding Agent（Claude Code / Codex / Cursor / Antigravity 等）** 的完整标准操作规程（SOP）。  
当你收到同学发来的 `agentExp-yiciyuan-kit.zip`、个人亿次元 API Key，以及论文/旧进度路径时，请**严格按以下步骤执行**，不要自行改动未要求的参数。

---

## 零、硬性红线（务必遵守）

1. **严禁泄露或回显 API Key**：只把同学提供的 Key 写入本目录 `.env` 文件的 `YICIYUAN_API_KEY=...`（更推荐让同学在本机直接编辑 `.env`，避免在云端对话中明文粘贴 Key）；不要在对话回复、脚本代码、日志或回传压缩包中打印或包含 Key，不要提交 `.env`。
2. **严禁改动默认策略与保护参数**：
   - 保持默认 **`--strategy warmup`**（零提示词改动 + 精确逐窗快预热；**不要**私自改成 `static`，因为盲评已证实 `static` 会显著拉低 `evidential_support`）。
   - 保持默认 **`--strict-channel-guard`**（**严禁**加 `--no-strict-channel-guard` 绕过通道保护）。
   - 保持默认多客户端自适应并发 **`--start-concurrency 6 --min-concurrency 2 --max-concurrency 170`**（**严禁**把 `--max-concurrency` 私自调过 `170`，`170` 是客户端上限，多位同学同时跑时会共享同一账号的实时可用并发池，超限会触发 `base2` 零输出白扣费）。
   - 必须传 **`--require-exact-tokenizer`**，禁止静默降级为估算分词。
3. **接续旧进度时绝不移动原路径**：如果同学之前已用旧版 `agentExp-bulk-kit` 抽过一部分论文，**不要移动或重命名原来的论文文件夹和旧的 `--out` 输出文件夹**，直接把新命令的论文路径和 `--out` 指向原绝对路径即可自动续跑（`papers_done.jsonl` 按绝对路径去重，`windows_done.jsonl` 按窗口断点补齐部分失败论文，`reviews_done.jsonl` 按 `unit_id` 去重，新旧版兼容；若旧版 `papers_done.jsonl` 存在 `errors` 非空记录，脚本会给出告警并保留原文件供核查）。

---

## 一、定位路径与旧进度（执行前先确认）

向同学确认或在其本地查找以下路径（若同学消息里已给出则直接使用）：
- `KIT_DIR`：解压后的 `agentExp-yiciyuan-kit` 目录绝对路径
- `PAPERS_DIR`：论文目录（或清单 `.json`/`.jsonl`）的绝对路径
- `OUT_DIR`：输出与断点检查点目录的绝对路径
  - **接续旧进度**：直接复用同学旧版已有的 `--out` 目录（先检查里面是否有 `papers_done.jsonl` / `reviews_done.jsonl`，不要清空或改名！）
  - **全新开始**：在 `KIT_DIR/runs/batch1`（或同学指定位置）创建新目录
- `REV_EFFORT`：默认已是 **`low`**（抽取 `high` + 评审 `low`，无需额外传参）；仅当同学明确说明“评审用 high”时，才追加 `--review-reasoning-effort high`

---

## 二、安装依赖（需要 Python >= 3.11；兼容 `zsh` 与 `bash`）

进入 `KIT_DIR`，优先使用 `uv` 按锁文件安装，没有 `uv` 则用 `venv + pip`。两种方式都会在当前目录生成 `.venv/bin/python`，后续命令**统一直接调用 `.venv/bin/python`**（避免 `zsh` 下带空格命令变量展开失败）：

```bash
cd "$KIT_DIR"

if command -v uv >/dev/null 2>&1; then
  uv sync --locked --extra yiciyuan
else
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -e ".[yiciyuan]"
fi
```

验证关键依赖与内置分词器均已就绪（无报错才进入下一步）：

```bash
.venv/bin/python -c "import agentexp, openai, httpx, tokenizers; print('ENV_OK')"
test -f assets/deepseek_v41_tokenizer/verified.json && echo "TOKENIZER_OK"
```

---

## 三、写入 `.env`（仅写入，不回显）

在 `KIT_DIR/.env` 写入以下内容（将 `<KEY>` 替换为同学给的 Key；不要覆盖已有系统其他 Key，脚本默认只读 `YICIYUAN_*`）：

```env
YICIYUAN_API_KEY=<KEY>
YICIYUAN_BASE_URL=https://yiciyuan.one/v1
YICIYUAN_MODEL=deepseek-v4.1-flash
```

---

## 四、离线预检（必须执行，0 费用）

运行离线检查，核对精确分词器、最大窗口上限（`--max-windows 20`）、可运行篇数与平均窗口数：

```bash
cd "$KIT_DIR"
.venv/bin/python scripts/yiciyuan_bulk.py "$PAPERS_DIR" \
  --out "$OUT_DIR" \
  --require-exact-tokenizer \
  --check
```

**通过标准**：
1. 退出码为 `0`（若全部文档超限或损坏，脚本会返回非零退出码）；
2. 输出包含 `[check] tokenizer=exact_v41 strategy=warmup ext_effort=high rev_effort=low`；
3. `[check-corpus]` 显示 `runnable=...` 正常，若有 `over_limit>0` 或 `read_err>0` 先告知同学确认。

若离线预检失败，**停止并排查依赖或路径**，不要直接发起联网请求。

---

## 五、启动正式批量抽取与评审（持久化运行 + 首轮健康巡检）

### 标准启动命令（默认：抽取 `high` + 评审 `low`）

```bash
cd "$KIT_DIR"
mkdir -p "$OUT_DIR"

nohup .venv/bin/python scripts/yiciyuan_bulk.py "$PAPERS_DIR" \
  --out "$OUT_DIR" \
  --require-exact-tokenizer \
  >> "$OUT_DIR/run.log" 2>&1 &
echo "PID=$!"
```

*(如本机在 `tmux` / `screen` 中或 Agent 具备长任务托管能力，也可在托管后台运行，同时把输出写入 `"$OUT_DIR/run.log"`。若为全新大批次且论文总数超过 `5,000` 篇，建议告知同学按 `3,000–5,000` 篇一个独立 `--out` 目录用 `--offset` / `--limit` 分批跑。)*

### 启动后 1–3 分钟必须巡检一次 `$OUT_DIR/run.log`

检查日志确认以下 4 项正常，然后向同学汇报“已正常启动（附 PID、跳过旧篇数、当前并发与首轮 `base` 命中情况）”：
1. `[START] papers=... (skipped=...)`：若是接续旧进度，确认 `skipped` 与之前已完成篇数一致；
2. `[init] strategy=warmup ext_effort=high rev_effort=low ... tokenizer=exact_v41 strict_guard=True`；
3. 出现 `[T+ ...]` 进度行且开始有 `base 抽=X/Y` 命中（正常稳态约 `75%–95%`）；
4. **未出现** `channel_aborted` 或 `CRITICAL CHANNEL ALERT`。

---

## 六、运行中异常处理规范

| 现象 | Agent 正确做法 |
| --- | --- |
| 偶发 `429` / `gateway_concurrency_limit` / `stream_truncated` | **正常现象**（多位同学共享并发池或平台繁忙时段）。内置 `YiciyuanAdaptiveGate` 会自动乘性降速并在约 `35s` 冷静期后平滑恢复，**不要杀进程重启，也不要手动调并发参数**。 |
| 出现 `channel_aborted` / `CRITICAL CHANNEL ALERT` | 脚本会**主动停止领取新任务、保存已成功窗口与费用并返回非零退出码（2）**。请立即告知同学联系老师检查账号分组，待通道恢复后重跑同一命令即可续跑未开始与部分完成的论文！严禁通过 `--no-strict-channel-guard` 强行继续跑。 |
| 电脑休眠、断网或进程被强制终止 | 直接重新运行**完全相同的第五步命令**（同一个 `$PAPERS_DIR` 和 `$OUT_DIR`）：已成功窗口已落盘至 `windows_done.jsonl` 不会重复计费，逐笔费用已实时落盘至 `cost-events.jsonl` 不会因强杀丢失。 |
| 需要改 `--review-reasoning-effort` 或模型 | 必须换一个新的 `$OUT_DIR`，避免新旧配置结果混在同一目录。 |

---

## 七、全部完成后的验收与打包回传

进程正常退出（退出码 `0`）后，检查 `$OUT_DIR/summary.json`、`$OUT_DIR/papers_done.jsonl` 全量记录与最新的 `$OUT_DIR/cost-report-*.json`，向同学汇报：
- 本轮与全量已完成 / 部分完成 / 失败 / 未开始论文数（`papers_done` / `papers_partial` / `papers_failed` / `papers_not_started`；注意续跑时 `summary.json` 只记本轮新增，全量请按 `papers_done.jsonl` 核对）
- 产出经验总数 / 完成评审数 / 均分（`units_formed` / `reviews_done` / `mean_review_score`）
- 抽取与评审 `base` 命中率、本轮估费及跨轮累计估费（`cumulative.total_est_usd`，含缺失用量次数 `cumulative.total_unknown_calls`）

如需打包回传给老师：
- **只打包 `$OUT_DIR` 下的结果文件**（`papers_done.jsonl`、`reviews_done.jsonl`、`failures.jsonl`、`summary.json`、`cost-report-*.json`、`cost-runs.jsonl`、`cost-events.jsonl`），**绝对不要把 `.env` 或 API Key 打进压缩包**；
- 注意 `papers_done.jsonl` 内含本机绝对路径及论文原文轨迹段落（用于证据校验与续跑），请按课题组要求保留原始检查点在本地、回传前如需脱敏路径请按老师指引处理。
