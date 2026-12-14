# AgentExp 亿次元批量论文抽取使用指南（v2.0.0 GitHub 协作版）

> **交给 AI Agent 自动操作 / 升级？**  
> 本仓库根目录内置了专门给 Agent 看的完整操作手册 **[AGENT_RUNBOOK.md](AGENT_RUNBOOK.md)**（顶部含 **GitHub 原地一键升级 SOP**）。  
> - **已经在跑旧版（v1.0.0 压缩包）的同学**：不需要重新下载压缩包、不需要重填 `.env` Key、不需要移动论文或旧输出目录！直接把老师发的 GitHub 仓库地址和升级指令发给你的 Agent，它会自动停旧进程 → 原地接入 GitHub 拉取 `v2.0.0` → 无缝续跑。  
> - **全新开始的同学**：直接让 Agent `git clone` 本仓库，建议**先自己在本机把个人 Key 填进 `.env`**（避免在聊天中明文发送密钥），再按 `AGENT_RUNBOOK.md` 运行即可。

本工具包面向多位同学**同时共享亿次元（`yiciyuan.one` / `国产大模型` / `deepseek-v4.1-flash`）账号并发池**执行批量论文经验抽取与评审：

- **v2.0.0 零范例反幻觉共享三档（默认 `--strategy spec`）**：针对平台 `2026-12-14` 收紧的双硬门槛（`输入 >= 7,000` 且 `缓存读取 >= 5,000`）与底层快/慢多池路由，抽取采用严格嵌套共享前缀 **`T6144 ⊂ T7168 ⊂ T8192`**（原版 Prompt + 纯反幻觉核验规范，0 合成正例、0 随机占位），评审（默认 `low`）采用 **`T6144 ⊂ T7168`**。启动时 4 路轻探针一次性打热多个上游池，后续 **0 逐窗预热费**，全员共享保活，稳态 `base` 命中率 **`85%–98%+`**，将合格经验单价直降 **54%**（盲评 `>=3.5` 达标率 `79.2%` 与原版完全持平）。
- **去中心化多人自适应并发**：**不需要同学之间在群里手动分配并发数**！所有人直接用同一条默认命令（`start=6, min=2, max=170`；`170` 是单客户端自适应上限，多人同时跑时自动共享同一账号的实时可用并发池）。
- **窗口级断点续跑、防强杀记账与渠道保护**：每个成功窗口实时落盘至 `windows_done.jsonl`；每笔 API 用量按 2026-12-14 最新实扣价表（`base: $0.12/$0.09/$0.48`，`base2: $0.48/$1.44`）实时落盘至 `cost-events.jsonl`；默认开启 `--strict-channel-guard` 与异常密钥脱敏。

---

## 快速上手（手动操作参考）

### 1. 获取或升级代码

```bash
# 全新克隆
git clone https://github.com/xiazaiyu/agentExp-yiciyuan.git agentExp-yiciyuan-kit
cd agentExp-yiciyuan-kit

# 已有 Git 目录后续升级（绝不动 .env 和进度目录）
git pull --ff-only origin main
```

*(若当前是从旧版 v1.0.0 压缩包解压出来的非 Git 目录，请见 [AGENT_RUNBOOK.md](AGENT_RUNBOOK.md) 第零步的原地接入命令。)*

### 2. 安装环境（推荐 Python 3.11+）

```bash
# 方式 A：使用 uv 按锁文件安装（推荐）
uv sync --locked --extra yiciyuan

# 方式 B：使用 pip + venv
python3 -m venv .venv
.venv/bin/pip install -e ".[yiciyuan]"
```

### 3. 配置个人 API Key（升级用户已有 `.env` 无需重做）

```bash
cp .env.example .env
# 在本机编辑 .env，将 YICIYUAN_API_KEY=REPLACE_WITH_YOUR_PERSONAL_KEY 替换为你的真实 Key
```

> **安全提醒**：脚本默认**只读取 `YICIYUAN_API_KEY`**，不会误读 `DEEPSEEK_API_KEY`。**切勿将 `.env` 或 Key 上传 Git、发到群聊或打包回传。**

### 4. 离线预检（0 费用）

```bash
.venv/bin/python scripts/yiciyuan_bulk.py ./my_papers --out ./runs/batch1 --require-exact-tokenizer --check
```

确认输出包含：
- `[check] kit_version=2.0.0 tokenizer=exact_v41 strategy=spec ext_effort=high rev_effort=low ... base_gate=(in>=7000,cache>=5000)`；
- `[check-corpus] runnable=... over_limit=... read_err=... windows=... zero_warm=... tiers={'T6144': ..., 'T7168': ...}`。

### 5. 启动正式抽取与评审（或接续旧进度）

```bash
.venv/bin/python scripts/yiciyuan_bulk.py ./my_papers \
  --out ./runs/batch1 \
  --require-exact-tokenizer
```

*(接续旧版 `v1.0.0` 进度时，保持原论文目录和原 `--out` 目录不动、直接重跑即可。所有已完成论文与评审 100% 自动跳过，日志首行出现 `strategy: prev='warmup' -> cur='spec'` 属于预期正常提示。)*

---

## 回传产物清单（切勿回传 `.env`）

跑完后把 `--out` 目录下的以下文件打包回传：
- `papers_done.jsonl`（抽取结果与轨迹证据；**注意：内含本机绝对路径与论文原文段落**，原文件保留在本地续跑，对外共享前按课题组规范处理）
- `reviews_done.jsonl`（评审得分与评语）
- `failures.jsonl`（如有超限、无法读取或部分失败记录）
- `summary.json`、`cost-report-*.json`、`cost-runs.jsonl`、`cost-events.jsonl`（吞吐、命中率、版本 `kit_version`/评分规则版本/提示词哈希与防强杀累计成本汇总；续跑后全量总数以 `papers_done.jsonl`、`reviews_done.jsonl` 与 `cost-report-*.json` 的 `cumulative` 字段为准）
