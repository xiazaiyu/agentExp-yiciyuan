# AgentExp

[English](README.md) | **简体中文**

**面向经验驱动智能体的工作台：在一个本地 Web 应用里提问、对比、学习，并维护智能体积累的经验。**

智能体在一次任务中解决了问题，下次遇到同类问题时，常常还会重复同样的弯路。AgentExp 把学到的东西保存为**经验**，在适用时再交还给智能体。它的 Web 界面把整个闭环放在同一个界面里：提一个问题，看有无经验时回答有什么不同；评判两份回答，让经验库从中学习；再对库里的经验做评估、整理和调试。

![AgentExp Web 界面：同一个任务在无经验与有经验时的回答并排对比](docs/images/web-ui.png)

AgentExp 是综述[《From Trajectories to Experience: A Survey of Experience-Driven LLM Agents》](https://www.preprints.org/manuscript/202610.0937)的参考实现（另有[相关论文列表](https://github.com/xiaohuiyan/awesome-experience-driven-agents)）。各页面按综述中的生命周期组织：**获取**（形成）、**使用**（利用）、**维护**、**评估**。

> 当前为预发布版本 `0.1.0.dev0`。

## 快速开始

```bash
pip install "agentexp[ui]"          # 或在源码目录下：uv sync --extra all

export ZHIPUAI_API_KEY=...           # 模型（默认 GLM-5.4，其他提供方见下文）
export TAVILY_API_KEY=...            # 联网搜索，会话对比页需要
agentexp ui --db demo.db             # → http://127.0.0.1:8765
```

经验库为空时，点击横幅中的**载入示例**，导入综述中的示例：一次因缺少依赖而失败的测试运行。然后就可以在**会话**页提任何问题。下次直接运行 `agentexp ui`，会打开上次用过的经验库和模型。API 密钥也可以在**设置**页填写，不必导出环境变量。

界面支持中文和英文（在侧边栏底部切换），跟随系统的浅色或深色主题，无需构建步骤或 CDN。

## 闭环

```
   提问 ──▶ 对比 ──▶ 评判 ──▶ 学习 ──▶ 候选经验 ──▶ 准入 ──▶ 下次提供给智能体
                                    ▲                        │
        资料 · 轨迹 · Skill ────────┘         评估 · 精炼 · 合并 · 淘汰
```

1. **提问与对比**：每个问题得到两份基于同一次联网搜索的回答，一份**仅联网搜索**，一份**经验 + 联网搜索**。
2. **评判与学习**：给两份回答打 👍/👎，或让模型来评判。点**学习**，两次运行都会转为候选经验。
3. **获取更多经验**：读一篇论文、从已存储的轨迹中提炼，或导入 Agent Skill。
4. **维护**：准入候选经验，找出低质经验，做去重、冲突处理、精炼、合并、淘汰或提炼。每次改动都有版本记录，可以回滚。
5. **调试与评估**：查看某条经验为什么被检索到或没被检索到，并在一批任务上对比有经验和无经验时的效果。

## 页面

侧边栏上方是项目和会话，下方是各个页面，分组如下。

### 会话（主页面）

会话页是对话式的线程。对每个问题：

- **一次共享的联网搜索**：两份回答引用同一组编号来源 `[1]..[n]`。
- **查询经验库**：一个可折叠的步骤展示整个查询过程：为什么查询经验库、查询内容、每个检索到的候选及其得分、哪些经验被选中或排除及原因（包括逐条检查过的适用条件）、它们如何被调整，以及最终放进提示词的原文。
- **并排对比**：两份回答并排显示，附耗时和 token 数。有经验的那份回答会注明实际采用了哪几条经验。
- **对比分析**（开关）：模型对两份回答做盲评对比，标出更好的一份。
- **分步**（开关）：模型先列出任务的关键决策点，按决策点分别检索经验，再对照经验检查自己的回答。
- **评判与学习**：评判每一侧，然后点**学习**。只有当至少一侧由人判定过时，新经验才会被准入；若两侧判定都来自模型，新经验会保持候选状态。

**项目**像桌面聊天客户端那样组织会话和经验。项目内的会话优先使用本项目的经验，其次是通用经验，最后才是其他项目的经验。

### 经验库

| 页面 | 内容 |
|---|---|
| **经验总览** | 经验库学到了什么，以卡片形式按任务族分组。每张卡片展示指导内容（经验教训、操作流程或先例）、适用条件、来源证据、可靠性、使用次数与增益，以及评审得分。 |
| **经验列表** | 所有状态的全部经验（候选、已准入、延后、已拒绝、已退役），可筛选、批量准入。详情抽屉显示链接到轨迹步骤的证据、版本历史、关系、索引键和使用记录。 |
| **质量评估** | 经验库的整体质量：评审得分与覆盖率、无问题的经验数、按严重程度统计的有问题经验数，以及各项评分。下方是**低质经验与问题**列表：评审低分、单项薄弱（附评审评语）、使用失败、可靠性低、维护标记、绑定来源案例或内容过长。每条经验都可以查看、重新评估、退役，或**带问题去精炼**（问题会预填为修改意见）。综述 §7.2 的对照参照审计折叠在“高级”中。 |

### 经验获取

| 页面 | 来源 |
|---|---|
| **从资料中学习** | 文章或论文：粘贴全文，上传 `.txt` / `.md` / `.pdf` / `.html`，或给出 URL（支持 arXiv）。模型只保留可执行的指导。每条经验都引用它所依据的段落，引文不在这些段落中的经验会被拒绝。 |
| **从轨迹中提炼** | 经验库中存储的任务过程（来自会话、MCP 记录或 API），可按结果、项目或文本筛选。 |
| **从 Skill 中提炼** | Agent Skill（`SKILL.md` 文件夹），可来自服务器路径、上传文件、zip 包或 GitHub URL。也可以把整个 Skill 作为一条操作流程导入。 |

新经验一律以**候选**身份进入经验库；模型阅读期间会显示进度条。

### 经验维护

| 页面 | 作用 |
|---|---|
| **经验去重** | 找出近似重复的经验对：候选经验被吸收进它所重复的已准入经验，两条已准入经验则合并。 |
| **冲突检测** | 找出相互矛盾的经验和适用条件重叠的经验，可选由模型逐对判定。 |
| **经验精炼** | 根据你的修改意见或使用失败的记录，借助模型改写一条经验。 |
| **经验合并** | 把两条及以上经验合并：保留一条并吸收其余经验的证据，或由模型综合改写为一条统一的经验。 |
| **经验淘汰** | 淘汰不可靠的经验，默认有覆盖度保护；已退役的经验可以恢复或彻底清除。 |
| **经验提炼** | 把一组相关的经验提炼为更少、更通用的规则，并检查每条原始适用条件仍被覆盖。 |

每项操作都先给出预览，写入版本历史，并且可以回滚。

### 经验调试

| 页面 | 作用 |
|---|---|
| **检索调试** | 对任意查询，展示每个候选经验的得分和来源（直接匹配，或经由带类型的关系扩展而来）、选择阶段如何处理它，以及智能体最终会收到的文本。不产生任何记录。 |
| **批量评估** | 在经验库副本上，对一组任务分别在有经验和无经验两种条件下运行，报告成功率、配对差值及其标准误、两种条件之间的成功与失败转移情况，以及成本。 |

### 设置

设置涵盖经验库文件（打开最近使用的或新建）、模型（可“测试连接”）、向量模型和联网搜索。“保存并应用”会切换正在运行的应用。设置保存在 `settings.yaml` 中，API 密钥保存在它旁边的 `.env` 中，都不会发送到浏览器。

## 模型与密钥

| 提供方 | `--llm` | 密钥 |
|---|---|---|
| 智谱 GLM Coding Plan（默认，GLM-5.4） | `glm[:model]` | `ZHIPUAI_API_KEY` |
| DeepSeek | `deepseek[:model]` | `DEEPSEEK_API_KEY` |
| Anthropic | `anthropic[:model]` | `ANTHROPIC_API_KEY` |
| 任意 OpenAI 兼容接口（vLLM、Ollama、网关） | `openai:<model>@<base_url>` | `OPENAI_API_KEY` |
| Tavily 联网搜索 | （设置页） | `TAVILY_API_KEY` |

检索默认使用 BM25 关键词匹配，离线可用，中文会先分词。设置 `DASHSCOPE_API_KEY` 后，新建的经验库改用阿里云 Qwen 向量模型，表述不同的请求也能匹配到。`--embedder` 可以指定其他选项：`zhipu`、`openai:<model>` 或 `st:<sentence-transformers 模型>`。经验默认用中文书写。

## 什么是一条经验

每条经验是 `E = <指导, 适用条件, 证据, 可靠性>`：

- **指导**：该做、该避免或该检查什么，形式为*经验教训*、*操作流程*（步骤或代码）或*先例*（一段可供参考的轨迹）。
- **适用条件**：何时适用；提供给智能体之前会对照请求逐条检查。
- **证据**：它所依据的轨迹步骤或文档段落。
- **可靠性**：这些证据的支持有多强。经验在实际使用中是否有用（**效用**）另行统计，依据的是采用了它的那些回答。

经验和轨迹存放在同一张带类型的图中（关系如 `fixed_by`、`requires`、`contradicts`、`supersedes`），整个经验库就是一个 SQLite 文件。

## 界面会改变什么、不会改变什么

- **对比、浏览、检索调试和质量评估都不会修改经验**；评审结果单独保存。
- **只有在你明确要求时才会学习**：*学习*、*阅读并提炼*、*提取经验*或*载入示例*。新经验在准入前都是候选。
- **维护操作有版本记录**：每次改动都写入历史，可以回滚；退役是软删除。
- **批量评估和参照审计在经验库副本上运行**。
- **每次模型调用和联网搜索都会计量**，成本体现在经验库的成本报告中。

界面没有身份认证，默认只监听 `127.0.0.1`，请保持这一设置。

## 不用浏览器时

同一个经验库也可以脱离浏览器使用：

- **Python**：`ExperienceLibrary.open("exp.db")`，然后调用 `form()`、`maintain()`、`utilize()`、`record_outcome()`、`assess()`。见 [`examples/01_quickstart.py`](examples/01_quickstart.py)（可离线运行）和 [`src/agentexp/`](src/agentexp/) 下各包的 README。
- **命令行**：`agentexp ingest | read | maintain | assess | search | list | show | export | import-pack | stats`（见 `agentexp --help`）。
- **MCP**：`agentexp mcp --db exp.db` 让 Claude Code 或任意 MCP 客户端查询经验库、记录任务过程并报告结果（[`examples/03_mcp_claude_code.md`](examples/03_mcp_claude_code.md)）。
- **经验包**：`agentexp export pack.jsonl` / `agentexp import-pack pack.jsonl` 在经验库之间共享经验。[`docs/packs/agentExp-paper.jsonl`](docs/packs/agentExp-paper.jsonl) 包含阅读综述学到的 231 条经验。

设计、数据模型和不变量见 [docs/design.md](docs/design.md)。Web 界面的完整参考（启动选项、接口、`settings.yaml`）见 [`src/agentexp/web/README.md`](src/agentexp/web/README.md)。

### 批量阅读论文

`bulk-read` 默认用简体中文生成经验、适用条件和评审意见。原文引证、代码、标识符、领域标签及固定的 JSON 字段保留原样，便于核对证据。需要英文时可以指定 `--language en`。

在环境变量 `DEEPSEEK_API_KEY` 中设置对应服务的密钥。使用兼容网关时，把 `--llm` 改成 `deepseek:模型名@接口地址`。以下命令会将论文内容发给所选服务，并在抽取和评审时都请求高思考强度。省略 `--reasoning-effort high` 会沿用服务的默认设置。

```bash
agentexp bulk-read ./papers --out ./runs/zh-high --llm deepseek \
  --language zh --reasoning-effort high --review
```

续跑会跳过检查点中已完成的论文。切换语言或模型后，请使用新的输出目录，以免新旧结果混在一起。已有经验库不会被自动改写。

使用亿次元 `deepseek-v4.1-flash` 时，可参考[论文经验抽取的 base 命中策略](docs/base-cache.zh-CN.md)。文档给出了预热前缀的计算方法、并发实测和费用核对步骤。当前 `bulk-read` 不会额外发送预热请求。

## 开发

```bash
uv sync --extra all
uv run pytest          # 离线运行，无需 API 密钥
uv run ruff check
uv run agentexp ui
```

## 引用

如果使用了 AgentExp，请引用该综述：

```bibtex
@misc{yan2026trajectories,
  title        = {From Trajectories to Experience: A Survey of Experience-Driven {LLM} Agents},
  author       = {Yan, Xiaohui and Zhang, Yingchen and Liu, Shiyao and
                  Huang, Xiaofei and Yue, Yuxin and Xia, Zaiyu and Yao, Jiayu and
                  Chen, Xinjie and Hu, Yun and Li, Furong and Liu, Shenghua and
                  Fan, Yixing and Li, Zixuan and Zhang, Ruqing and Guo, Jiafeng},
  year         = {2026},
  howpublished = {Preprints.org},
  url          = {https://www.preprints.org/manuscript/202610.0937},
  note         = {Preprint}
}
```

## 许可证

Apache-2.0
