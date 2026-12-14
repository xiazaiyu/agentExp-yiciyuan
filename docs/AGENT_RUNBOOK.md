# Agent 执行手册（`agentExp-yiciyuan-kit` v2.0.0）

本文件是给 **AI Coding Agent（Claude Code / Codex / Cursor / Antigravity 等）** 的完整标准操作规程（SOP）。  
当你收到同学的**原地升级请求**或**全新运行请求**时，请**严格按以下步骤执行**，不要自行改动未要求的参数。

---

## 零、从旧版（v1.0.0 压缩包）通过 GitHub 原地升级（已有目录优先看这里！）

如果同学本机**已经有之前解压并配置好 `.env` 的 `agentExp-yiciyuan-kit` 目录**，**绝对不要删除或覆盖 `.env`、`.venv/`、论文目录和旧 `--out` 输出目录**，按以下 4 步原地升级即可无缝续跑：

### 0.1 记录原路径并优雅停止旧进程（如有）
先查看正在运行的旧版 `yiciyuan_bulk.py` 进程，**顺手记下原命令里的 `$PAPERS_DIR`（论文路径）与 `--out`（输出目录）**，再发送 `SIGTERM`（不要用 `kill -9`）等待其落盘退出；若旧进程已停，直接在本机已有 `agentExp-yiciyuan-kit` 目录及其 `runs/`（或原 `--out` 历史日志）确认原路径即可，无需让同学手动重找：
```bash
pgrep -af "scripts/yiciyuan_bulk.py" || true
# 记下原命令行里的论文路径和 --out 路径，若有旧 PID 先优雅停止：kill <PID>，等待 3~5 秒确认退出
```
*(已完成的论文、单个成功窗口和评审均已实时落盘在 `papers_done.jsonl` / `windows_done.jsonl` / `reviews_done.jsonl` 中，不会丢失。)*

### 0.2 原地接入 GitHub 仓库并拉取最新版（100% 保留 `.env` 与 `.venv`）
默认官方仓库地址为 `https://github.com/xiazaiyu/agentExp-yiciyuan.git`。**严禁执行 `git clean`！**

```bash
cd "$KIT_DIR"

if [ -d .git ]; then
  # 已经接入过 Git 的目录：直接快进拉取最新更新
  git fetch --tags origin
  git pull --ff-only origin main
else
  # 首次从 v1.0.0 压缩包目录原地接入 GitHub（兼容 Git < 2.28）：
  # 只接管受追踪源码文件，绝不触碰未追踪的 .env、.venv/ 和 runs/！
  git init
  git symbolic-ref HEAD refs/heads/main
  git remote add origin "https://github.com/xiazaiyu/agentExp-yiciyuan.git"
  git fetch --tags origin
  git reset --mixed v1.0.0
  git checkout -- .
  git merge --ff-only origin/main
  git branch --set-upstream-to=origin/main main
fi

cat VERSION && git log -n 2 --oneline
```

### 0.3 同步依赖（仅当 `uv.lock`/`pyproject.toml` 有更新时需要，耗时几秒）
```bash
cd "$KIT_DIR"
if command -v uv >/dev/null 2>&1; then
  uv sync --locked --extra yiciyuan
else
  .venv/bin/pip install -e ".[yiciyuan]"
fi
```

### 0.4 预检并直接用**原论文路径 + 原 `--out` 路径**重启续跑
直接跳到下方「第四步（离线预检）」和「第五步（启动与 1–3 分钟巡检）」即可。
- 预检应输出：`[check] kit_version=2.0.0 tokenizer=exact_v41 strategy=spec ext_effort=high rev_effort=low ... base_gate=(in>=7000,cache>=5000)`；
- 接续旧版 `--out` 目录时，首行出现 `[WARN RESUME CONFIG DIFF] strategy: prev='warmup' -> cur='spec'` 属于**预期正常提示**（旧版已完成的论文与评审会被自动跳过、不重复计费，剩余未完成部分立即按更省钱的新策略 `spec` 继续跑）。

---

## 一、硬性红线（务必遵守）

1. **严禁泄露或回显 API Key**：只把同学提供的 Key 写入本目录 `.env` 文件的 `YICIYUAN_API_KEY=...`（更推荐让同学在本机直接编辑 `.env`，避免在云端对话中明文粘贴 Key）；不要在对话回复、脚本代码、日志或回传压缩包中打印或包含 Key，不要提交 `.env`。
2. **严禁改动默认策略与保护参数**：
   - 保持默认 **`--strategy spec`**（v2.0.0 零范例严格反幻觉嵌套共享三档 `T6144 ⊂ T7168 ⊂ T8192`，专为亿次元 2026-12-14 `输入>=7000 & 缓存>=5000` 双门槛与多池隔离架构设计，0 逐窗预热费；**不要**改回 `warmup` 或带合成正例的 `static`）。
   - 保持默认 **`--reasoning-effort high --review-reasoning-effort low`**（**不要**把抽取降为 `low`，实测抽取 `low` 会导致高分 `>=4.0` 经验腰斩）。
   - 保持默认 **`--strict-channel-guard`**（**严禁**加 `--no-strict-channel-guard` 绕过通道保护）。
   - 保持默认多客户端自适应并发 **`--start-concurrency 6 --min-concurrency 2 --max-concurrency 170`**（**严禁**把 `--max-concurrency` 私自调过 `170`）。
   - 必须传 **`--require-exact-tokenizer`**，禁止静默降级为估算分词。
3. **接续旧进度时绝不移动原路径**：**不要移动或重命名原来的论文文件夹和旧的 `--out` 输出文件夹**，直接把新命令的论文路径和 `--out` 指向原绝对路径即可自动续跑（`papers_done.jsonl` 按绝对路径去重，`windows_done.jsonl` 按窗口断点补齐部分失败论文，`reviews_done.jsonl` 按 `unit_id` 去重，新旧版 100% 兼容）。

---

## 二、首次获取与安装依赖（需要 Python >= 3.11；兼容 `zsh` 与 `bash`）

如同学是全新开始（尚无本地目录），优先直接从 GitHub 克隆：
```bash
git clone "https://github.com/xiazaiyu/agentExp-yiciyuan.git" agentExp-yiciyuan-kit
cd agentExp-yiciyuan-kit
```

安装依赖（两种方式都会在当前目录生成 `.venv/bin/python`，后续命令**统一直接调用 `.venv/bin/python`**）：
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

## 三、写入 `.env`（仅写入，不回显；原地升级时跳过此步）

若 `KIT_DIR/.env` 尚不存在，写入以下内容（将 `<KEY>` 替换为同学给的 Key；不要覆盖已有系统其他 Key，脚本默认只读 `YICIYUAN_*`）：

```env
YICIYUAN_API_KEY=<KEY>
YICIYUAN_BASE_URL=https://yiciyuan.one/v1
YICIYUAN_MODEL=deepseek-v4.1-flash
```

---

## 四、离线预检（必须执行，0 费用）

运行离线检查，核对精确分词器、最大窗口上限（`--max-windows 20`）、可运行篇数及 `T6144/T7168/T8192` 零预热覆盖率：

```bash
cd "$KIT_DIR"
.venv/bin/python scripts/yiciyuan_bulk.py "$PAPERS_DIR" \
  --out "$OUT_DIR" \
  --require-exact-tokenizer \
  --check
```

**通过标准**：
1. 退出码为 `0`（若全部文档超限或损坏，脚本会返回非零退出码）；
2. 输出包含 `[check] kit_version=2.0.0 tokenizer=exact_v41 strategy=spec ext_effort=high rev_effort=low ... base_gate=(in>=7000,cache>=5000)`；
3. `[check-corpus]` 显示 `runnable=...` 与 `zero_warm=...`（通常 `95%–100%`），若有 `over_limit>0` 或 `read_err>0` 先告知同学确认。

若离线预检失败，**停止并排查依赖或路径**，不要直接发起联网请求。

---

## 五、启动正式批量抽取与评审（持久化运行 + 首轮健康巡检）

### 标准启动命令（默认：v2 `spec` + 抽取 `high` + 评审 `low`）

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

检查日志确认以下 4 项正常，然后向同学汇报“已正常启动/升级完成（附版本 `2.0.0`、PID、跳过旧篇数、当前并发与首轮 `base` 命中情况）”：
1. `[init] kit_version=2.0.0 ... strategy=spec ext_effort=high rev_effort=low ... tokenizer=exact_v41 strict_guard=True`；
2. `[START] papers=... (skipped=...)`：若是接续旧进度，确认 `skipped` 与之前已完成篇数一致；
3. 出现 `[tier-warm] ... ready (pings=4/4, ...)` 及 `[T+ ...]` 进度行，且正式请求开始稳定命中 `base`（稳态通常 **`85%–98%`**，启动前几条偶有 1–2 次冷未命中属正常）；
4. **未出现** `channel_aborted` 或 `CRITICAL CHANNEL ALERT`。

---

## 六、运行中异常处理规范

| 现象 | Agent 正确做法 |
| --- | --- |
| 偶发 `429` / `gateway_concurrency_limit` / `stream_truncated` | **正常现象**（多位同学共享并发池或平台繁忙时段）。内置 `YiciyuanAdaptiveGate` 会自动乘性降速并在约 `35s` 冷静期后平滑恢复，**不要杀进程重启，也不要手动调并发参数**。 |
| 出现 `channel_aborted` / `CRITICAL CHANNEL ALERT` | 脚本会**主动停止领取新任务、保存已成功窗口与费用并返回非零退出码（2）**。请立即告知同学联系老师检查账号分组，待通道恢复后重跑同一命令即可续跑！严禁通过 `--no-strict-channel-guard` 强行继续跑。 |
| 电脑休眠、断网或进程被强制终止 | 直接重新运行**完全相同的第五步命令**（同一个 `$PAPERS_DIR` 和 `$OUT_DIR`）：已成功窗口已落盘至 `windows_done.jsonl` 不会重复计费，逐笔费用已实时落盘至 `cost-events.jsonl` 不会因强杀丢失。 |
| 老师发布新版本更新 | 严格按顶部「第零步」停旧进程 → `git pull --ff-only origin main` → 原命令重启续跑即可。 |

---

## 七、全部完成后的验收与打包回传

进程正常退出（退出码 `0`）后，检查 `$OUT_DIR/summary.json`、`$OUT_DIR/papers_done.jsonl` 全量记录与最新的 `$OUT_DIR/cost-report-*.json`，向同学汇报：
- 本轮与全量已完成 / 部分完成 / 失败 / 未开始论文数（`papers_done` / `papers_partial` / `papers_failed` / `papers_not_started`；注意续跑时 `summary.json` 只记本轮新增，全量请按 `papers_done.jsonl` 核对）
- 产出经验总数 / 完成评审数 / 均分（`units_formed` / `reviews_done` / `mean_review_score`）
- 抽取与评审 `base` 命中率、本轮估费及跨轮累计估费（`cumulative.total_est_usd`，含缺失用量次数 `cumulative.total_unknown_calls`）

如需打包回传给老师：
- **只打包 `$OUT_DIR` 下的结果文件**（`papers_done.jsonl`、`reviews_done.jsonl`、`failures.jsonl`、`summary.json`、`cost-report-*.json`、`cost-runs.jsonl`、`cost-events.jsonl`），**绝对不要把 `.env` 或 API Key 打进压缩包**；
- 注意 `papers_done.jsonl` 内含本机绝对路径及论文原文轨迹段落（用于证据校验与续跑），请按课题组要求保留原始检查点在本地、回传前如需脱敏路径请按老师指引处理。
