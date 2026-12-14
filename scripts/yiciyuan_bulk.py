"""Bulk extraction & review runner for yiciyuan.one (`deepseek-v4.1-flash`, `国产大模型`).

v2.0.0 defaults empirically validated against 2026-12-14 dual-threshold dynamic billing
(`input >= 7,000` AND `cached_tokens >= 5,000`, `base: $0.12/$0.09/$0.48`, `base2: $0.48/$1.44`
per 1M after 0.06x group multiplier) and multi-pool KV-cache load balancing:
1. `--strategy spec` (default): 100% verbatim original prompt + zero-example strict
   anti-hallucination & evidence-grounding specification aligned into 3 nested shared tiers
   (`T6144 / T7168 / T8192` for extraction, `T6144 / T7168` for review). Eliminates per-window
   warmup waste, keeps all disjoint upstream pools hot simultaneously (`95%–99%` steady-state
   `base`), and matches unmodified `orig_high` blind `>=3.5` pass rate (`79.2%`) at the lowest
   cost per qualified unit (`$0.00289/unit >=3.5`, `$0.00611/unit >=4.0`).
   (`--strategy warmup`, `static`, and `cascade` remain available as explicit opt-in flags.)
2. Extraction `high` + Review `low` (`--review-reasoning-effort low` default): preserves top
   extraction quality while cutting review cost and latency with `91.7%` `>=3.5` agreement.
3. Decentralized multi-student adaptive concurrency (`YiciyuanAdaptiveGate`, default
   `--start-concurrency 6 --min-concurrency 2 --max-concurrency 170`): gentle slow-start
   prevents launch collisions, real TTFE early warning + 429 calm hold prevents thrashing.
4. Safety & auditability: `--strict-channel-guard` (default on, non-zero exit on abort),
   secret redaction before logging/truncation, per-window checkpoint persistence (`windows_done.jsonl`),
   crash-safe incremental cost ledger (`cost-events.jsonl`), and dedicated `YICIYUAN_API_KEY`.

Usage:
    YICIYUAN_API_KEY=... .venv/bin/python scripts/yiciyuan_bulk.py ./papers --out ./runs/batch1 \
        --require-exact-tokenizer
"""

from __future__ import annotations

import argparse
import asyncio
import getpass
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

ROOT = Path(__file__).resolve().parent.parent
if (ROOT / "src/agentexp/bulk.py").is_file():
    sys.path.insert(0, str(ROOT / "src"))

from agentexp.bulk import (  # noqa: E402
    AdaptiveConcurrencyGate,
    AsyncOpenAICompatClient,
    BulkConfig,
    BulkTelemetry,
    Cost,
    _classify_exception,
    _iter_valid_jsonl,
    _safe_exc_summary,
    discover_bulk_inputs,
    redact_secrets,
    run_bulk_read,
)
from agentexp.formation.document import _DOMAIN_HELP, _PUBLISHED_HELP  # noqa: E402
from agentexp.llm.openai_compat import _extract_usage_details  # noqa: E402

KIT_VERSION = "2.0.0"
DEFAULT_URL = "https://yiciyuan.one/v1"
DEFAULT_MODEL = "deepseek-v4.1-flash"
BASE_MIN_INPUT_TOKENS = 7000
BASE_MIN_CACHED_TOKENS = 5000
Strategy = Literal["spec", "static", "cascade", "warmup"]


def note(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


# ================================================================================================
# Clean Complete-Section Static Reference Modules (Chinese AgentExp Calibration)
# Zero overlap with benchmark papers; every tier ends at a clean section boundary.
# ================================================================================================

_EXT_SEC_CHECKLIST = """

## Quality Self-Check Before Outputting JSON
Before writing the final JSON, verify every candidate item against these mandatory gates:
1. **Self-containment gate**: Replace every vague paper pointer ("this method", "the proposed framework", "the authors", "in the table", "该方法", "本方法", "所提方法", "对比方法", "原文", "本文", "表中", "图中") with the explicit functional mechanism name. Define every paper-coined acronym or mathematical symbol inline on first use.
2. **Exact verbatim quote gate**: Copy `quote` character-for-character from ONE passage listed inside `evidence_spans` (preserving punctuation, capitalization, and spacing; never paraphrase or splice non-adjacent sentences). Confirm the quote actually lives in the cited `[start, end]` span.
3. **Scope vs Conditions gate**: Put the study's datasets, benchmarks, and evaluated model names in `scope` (never leave `scope` empty). Put operational prerequisites (`excludes: false`) and empirically observed failure/boundary cases (`excludes: true`) in `conditions` as checkable statements.
4. **Conciseness & Simplified Chinese gate**: Write all prose fields (`title`, `task`, `text`, `steps`, `analysis`, `decision_guide`, `when`, `conditions.statement`, `scope`) in clean Simplified Chinese; keep only universal technical terms (LLM, LoRA, F1, SQL, CPU, GPU, API, BM25, SIMD) and verbatim `quote` in English. Avoid repeating `text` verbatim inside `analysis` or `decision_guide`.
5. **Quota & atomicity gate**: Emit at most the requested number of highest-impact, non-overlapping items (`lessons` + `procedures` combined). Never split one problem into both a lesson and a procedure.

## Common Rejection Anti-Patterns
- **Vague pointer**: `"改进本文方法以提升表 2 效果"` -> State the exact functional task and mechanism with zero paper pointers.
- **Altered quote**: Paraphrasing `"cut memory by 58.3%"` into `"reduce memory by 60%"` -> Copy the exact verbatim substring from the cited passage.
- **Empty or generic scope**: `"scope": ""` or `"通用"` -> Name the actual tasks, datasets, models, or conditions grounded in `evidence_spans`.
- **Undefined symbol**: `"当 λ > 0.5 时切换"` -> Define inline: `"当正则化权重系数 λ > 0.5 时切换"`.
- **Paper-bound meta-caveat**: Standalone item `"需要在更大模型上复现本文结论"` -> Drop; place study boundaries inside the method item's `scope` and `conditions`."""

_EXT_SEC_EXAMPLES_A = """

## Curated Reference Examples (Part 1: Granularity, Grounding, and Trade-Offs)
The following synthetic examples calibrate expected depth, self-containment, verbatim quoting, and conditions. Never cite these examples as evidence for the target document.

### Example 1 — Lesson (Systems / Distributed Training)
```json
{
  "title": "跨节点梯度同步时按张量大小分层合并通信桶",
  "task": "分布式数据并行训练的梯度通信桶划分",
  "text": "在多节点数据并行训练中使用反向传播与全归约（AllReduce）通信重叠时，不要把全部参数放进单一通信桶或按单个小张量逐个触发通信，而应按参数反向就绪顺序将小张量合并为固定字节上限的通信桶，并对最先就绪的浅层小桶分配较小容量，以兼顾通信启动延迟与计算重叠率。",
  "analysis": "小张量逐个发起全归约会放大网络启动延迟并降低带宽利用率；相反，单一超大桶会推迟首次通信启动，浪费反向传播前段的网络空闲窗口。将首桶设为较小尺寸、后续桶采用中等固定容量，可在高延迟跨机网络下显著降低每步等待时间。",
  "decision_guide": "当单步训练中网络同步等待占比超过 15% 时启用分桶调优：节点内高带宽互联可用较大桶（如 25–50 MB），跨机高延迟链路应缩小首桶（如 1–5 MB）并实测吞吐拐点；若单卡显存已接近上限，优先控制桶缓存峰值以免触发 OOM。",
  "when": "在多机多卡数据并行训练中配置反向传播与梯度全归约重叠参数时",
  "conditions": [
    {"kind": "tool", "statement": "训练框架支持在反向传播期间异步发起按桶划分的梯度全归约", "essential": true, "excludes": false},
    {"kind": "task", "statement": "模型参数分布包含大量小尺寸层（如归一化层或偏置项）", "essential": false, "excludes": false},
    {"kind": "environment", "statement": "单机单卡训练或通信延迟在总步时中占比可忽略不计", "essential": true, "excludes": true}
  ],
  "scope": "多节点 GPU 集群上的同步数据并行深度网络训练（对比逐张量同步、单桶同步与分层分桶同步）",
  "evidence_spans": [[4, 5], [11, 12]],
  "quote": "bucketing small gradient tensors reduces communication startup overhead while preserving backward overlap",
  "types": ["comparative", "success"],
  "granularity": "task"
}
```

### Example 2 — Procedure (Software Engineering / Test Generation)
```json
{
  "title": "基于覆盖率反馈与失败最小化的回归测试生成流程",
  "task": "自动化单元测试生成与失败用例精简",
  "name": "覆盖率引导的测试生成与最小化复现流程",
  "description": "在为复杂库函数自动生成测试时，先用分支覆盖率反馈引导用例扩展，再对触发崩溃的输入做增量裁剪，仅保留最小可复现序列进入回归集。",
  "steps": [
    "对目标模块插桩记录语句与分支覆盖率，从公开 API 签名与现有测试构建初始种子语料。",
    "按未覆盖分支的邻近度优先挑选种子执行结构化变异，仅保留带来新分支覆盖的输入进入种子池。",
    "对触发异常或断言失败的输入运行二分/增量语句裁剪，移除不改变崩溃堆栈的多余调用与参数。",
    "在隔离环境中重复执行裁剪后的用例确认确定性复现，验证通过后再固化为永久回归测试。"
  ],
  "preconditions": [
    "目标代码具备可重复执行的编译测试环境与覆盖率插桩工具",
    "待测接口的崩溃或错误断言可通过非零退出码或异常类型自动观测"
  ],
  "termination": "当连续多轮变异不再产生新的分支覆盖且所有已发现崩溃均完成最小化复现后结束",
  "analysis": "纯随机输入生成容易停留在浅层参数校验分支，难以触达深层状态机缺陷；未裁剪的原始崩溃输入又包含大量无关调用，导致后续调试与回归维护成本高。结合覆盖率引导与增量最小化能同时提升缺陷检出率与用例可读性。",
  "decision_guide": "若单次执行耗时低于 50 毫秒，优先使用覆盖率引导的高频变异；若触发的崩溃在连续 3 次隔离重跑中不能稳定复现，标记为不稳定缺陷并先排查并发或全局状态污染，不要直接并入阻塞式 CI 门禁。",
  "when": "需要为缺乏边界测试覆盖的库模块批量构建高信噪比回归测试集时",
  "conditions": [
    {"kind": "task", "statement": "被测函数在相同输入和初始状态下具有确定性行为", "essential": true, "excludes": false},
    {"kind": "environment", "statement": "待测逻辑高度依赖外部不可控实时网络状态且无法进行确定性替身隔离", "essential": true, "excludes": true}
  ],
  "scope": "面向开源 C/Python 核心库接口的自动化覆盖率引导测试生成与崩溃最小化评估",
  "evidence_spans": [[6, 8], [14, 15]],
  "quote": "minimizing crashing inputs before adding them to the regression suite eliminates redundant setup calls",
  "types": ["success", "comparative"],
  "granularity": "task"
}
```

### Example 3 — Lesson (ML / Imbalanced Classification Evaluation)
```json
{
  "title": "类别极度不平衡时优先评估精确率-召回率曲线而非准确率",
  "task": "不平衡二分类模型的阈值选择与效果评估",
  "text": "当正负样本比例高度倾斜（例如异常检测或欺诈识别中正类占比低于 1%）时，不要用总体准确率或单独的 ROC-AUC 作为上线门槛，而应基于精确率-召回率曲线下面积（PR-AUC）及业务允许的误报率上限来校准分类阈值，并在验证集上保持与线上一致的真实正类先验比例。",
  "analysis": "当负样本占绝大多数时，假阳性绝对数量大幅上升也只会轻微影响假阳性率，因此总体准确率和 ROC-AUC 会呈现出虚假乐观表现；PR-AUC 直接把假阳性数量纳入精确率分母，对误报膨胀高度敏感。若验证集人为做了 1:1 下采样，阈值对应的真实线上精确率会被严重高估。",
  "decision_guide": "先统计生产流量的真实正类占比：若正类低于 5%，使用真实分布验证集按 PR-AUC 选模型，再在固定误报预算下取最高召回阈值；仅在正负类大致均衡且两类错分代价相近时才可直接参考准确率。",
  "when": "在类别极度不平衡的分类任务中比较候选模型或确定线上告警阈值时",
  "conditions": [
    {"kind": "task", "statement": "验证集保留或可准确换算为生产环境的真实类别先验分布", "essential": true, "excludes": false},
    {"kind": "task", "statement": "下游业务对假阳性与假阴性完全等权且正负样本近似 1:1 平衡", "essential": false, "excludes": true}
  ],
  "scope": "欺诈检测、故障告警与医疗筛查等正类占比 0.1%–5% 的二分类模型评估对比",
  "evidence_spans": [[2, 3], [9, 10]],
  "quote": "under severe class skew, ROC curves can present an overly optimistic view of classifier performance",
  "types": ["corrective", "failure"],
  "granularity": "task"
}
```

### Example 4 — Lesson (Data Retrieval / Graph Indexing Parameters)
```json
{
  "title": "高维向量近似检索建图时按内存预算权衡最大出度与搜索宽度",
  "task": "基于图索引的近似最近邻检索参数配置",
  "text": "在构建分层图近似最近邻索引时，不要盲目把单节点最大连边数（图出度上限）调到极大，而应在内存允许范围内选取适中出度，并通过调大构建期候选队列宽度来提升图连通质量，查询期再按延迟预算动态调节搜索队列宽度以换取更高召回率。",
  "analysis": "过大的图出度会线性放大索引内存占用并增加每跳邻接表扫描开销，但对高召回区间的边际增益递减；提高构建期候选宽度不增加持久化索引体积，却能减少局部极小陷阱，使查询期用更少距离计算达到相同召回率。",
  "decision_guide": "若内存受限（如索引必须常驻 RAM），优先锁定较小出度（16–32）并提高构建期候选宽度（100–200），离线多花建图时间换取在线低内存与高召回；若数据需要高频在线插入且构建延迟敏感，再适当降低构建期候选宽度。",
  "when": "部署大规模稠密向量图索引并在内存占用、建图耗时与查询召回之间权衡时",
  "conditions": [
    {"kind": "environment", "statement": "检索服务允许以适度增加离线建图时间为代价优化在线查询延迟与内存", "essential": false, "excludes": false},
    {"kind": "task", "statement": "底层数据维度极低或数据规模小于数万条，暴力精确扫描已满足延迟要求", "essential": true, "excludes": true}
  ],
  "scope": "百万级高维向量数据集上对比不同图出度与构建/查询队列宽度的延迟-召回曲线",
  "evidence_spans": [[7, 9]],
  "quote": "increasing construction search width improves recall without expanding the memory footprint of the graph",
  "types": ["comparative", "success"],
  "granularity": "task"
}
```"""

_EXT_SEC_EXAMPLES_B = """

## Curated Reference Examples (Part 2: Context Anchoring, Workflows, and Experiments)

### Example 5 — Lesson (NLP / Long-Document Context Anchoring)
```json
{
  "title": "长文档分窗抽取时前置固定文档骨架以消除跨窗指代歧义",
  "task": "长学术论文滑动窗口信息抽取的上下文锚定",
  "text": "当长文档超出单次抽取预算必须切分为多个连续段落窗口时，不要把中后段窗口孤立送入模型，而应在每个窗口前附加一份固定的、包含标题、摘要、章节大纲与核心符号定义表的只读背景锚点，并明确规定仅从当前窗口正文抽取经验、背景锚点仅用于消解缩写与方法定义。",
  "analysis": "论文实验与消融章节常频繁使用前文定义的方法缩写、超参数符号和基线简称；孤立窗口缺乏定义会导致模型要么照搬未解释符号破坏自包含性，要么凭空猜测缩写含义引入幻觉。固定只读锚点同时保持各窗口前缀一致，有利于跨窗口复用前缀缓存。",
  "decision_guide": "仅当文档拆分为 2 个及以上窗口时注入只读背景锚点；单窗即可覆盖全文的短文档无需重复摘要，以免白增输入长度。若后续窗口抽取条目引用了锚点中的定义段落，必须要求其把对应段落编号一并写入 evidence_spans 以通过证据核验。",
  "when": "对长篇技术报告或学术论文执行分窗口经验抽取并要求条目脱离原文后仍自包含时",
  "conditions": [
    {"kind": "task", "statement": "文档已按章节或段落编号切分为至少两个连续窗口", "essential": true, "excludes": false},
    {"kind": "task", "statement": "文档较短可在单个窗口内完整放入", "essential": true, "excludes": true}
  ],
  "scope": "多窗口长论文结构化知识抽取流程（对比无锚点分窗与固定只读背景锚点分窗）",
  "evidence_spans": [[3, 4], [13, 14]],
  "quote": "prepending a read-only document outline resolves acronym ambiguity in later experimental sections",
  "types": ["success", "comparative"],
  "granularity": "task"
}
```

### Example 6 — Procedure (LLM Agent / Structured Output Validation & Retry)
```json
{
  "title": "外部工具调用结果入库前的模式校验与重试退避流程",
  "task": "代理调用外部结构化接口的容错处理",
  "name": "结构化输出校验与分级重试流程",
  "description": "当代理依赖模型生成结构化载荷或调用不稳定外部接口时，区分瞬时传输错误与格式语义错误，采用独立的退避策略与上下文反馈修复，防止无效死循环重试。",
  "steps": [
    "先捕获底层传输层状态（超时、断流、5xx 限流），对可重试网络错误执行带随机抖动的指数退避，不修改原始请求语义。",
    "收到完整响应后立即执行严格模式解析与业务字段校验（包括必填字段、取值范围、引用一致性与目标语言校验）。",
    "若仅发生格式或字段违约，将具体校验报错摘要附在修复提示中执行有限次（通常 1–2 次）针对性重试，而非无提示重复发送原请求。",
    "超过重试上限仍失败时将原始响应与错误分类写入独立失败日志，跳过该条目继续批处理并在汇总中显式计入失败率。"
  ],
  "preconditions": [
    "存在可自动执行的确定性模式校验器或业务约束检查函数",
    "调用端能够区分网络传输异常与模型输出内容异常"
  ],
  "termination": "响应通过全部结构与业务校验，或达到预设的网络/格式重试次数上限并落盘失败记录",
  "analysis": "把网络错误和格式错误混用同一重发逻辑，会导致格式违约反复原样重发而浪费调用费用，或把瞬时网关抖动误判为永久失败。分层处理并反馈精确报错原因可明显提高一次修复成功率并控制长尾成本。",
  "decision_guide": "遇到 429 或连接超时应降低并发并指数退避；遇到 JSON 截断（finish_reason 为 length）应先检查输出上限是否偏紧，不要盲目以相同上限反复重跑；遇到明确 4xx 参数错误应立即终止而非重试。",
  "when": "构建大批量调用语言模型或外部 API 的自动化数据抽取与评审流水线时",
  "conditions": [
    {"kind": "environment", "statement": "单次调用失败不会破坏批处理其余任务的幂等性与断点续跑状态", "essential": true, "excludes": false},
    {"kind": "task", "statement": "交互式单步场景对总响应延迟极其敏感且不允许任何二次修复往返", "essential": false, "excludes": true}
  ],
  "scope": "批量结构化信息抽取与自动化评审流水线的容错工程实践",
  "evidence_spans": [[10, 12]],
  "quote": "separating transport retries from schema repair avoids wasting tokens on repeated unguided generations",
  "types": ["corrective", "success"],
  "granularity": "task"
}
```

### Example 7 — Lesson (IR / Two-Stage Retrieval & Dynamic Reranking Depth)
```json
{
  "title": "两阶段检索按延迟预算动态截断重排候选深度",
  "task": "初筛召回与交叉编码器重排的候选数量配置",
  "text": "在稀疏或稠密初筛后接入计算密集型交叉编码器重排时，不要对所有查询一概使用固定的超大候选截断深度，而应在离线验证集上绘制候选深度与目标指标（如 NDCG@10）的边际收益曲线，把默认重排深度设在收益趋平的拐点，并仅对初筛分数分布平坦的高歧义查询扩大重排窗口。",
  "analysis": "交叉编码器的推理延迟随候选段落数线性增长；当首排前 20–50 条的召回已接近饱和时，继续把候选扩展到数百条只会成倍放大尾延迟而几乎不提升顶部排序质量。按初筛置信度动态分配重排深度可在相同平均延迟预算下获得更高的整体排序精度。",
  "decision_guide": "先用首排最高分与第 10 名分差衡量查询歧义度：若分差明显高于经验阈值，重排前 20–30 条即可；若前 30 条分数高度接近，再放宽重排深度至 100 条。若线上 P99 延迟有严格硬上限，则必须为动态放宽设置绝对截断上限。",
  "when": "构建包含初筛召回与交叉编码器重排的多阶段搜索或 RAG 管线时",
  "conditions": [
    {"kind": "tool", "statement": "初筛阶段输出可比较的相关性得分，且重排延迟受候选数量主导", "essential": true, "excludes": false},
    {"kind": "task", "statement": "初筛召回质量极低、相关文档频繁落在大候选深度之外，此时应先改进召回而非缩减重排深度", "essential": true, "excludes": true}
  ],
  "scope": "大规模文档检索基准上对比固定深度重排与基于初筛分差动态深度重排的效果与延迟",
  "evidence_spans": [[5, 7], [14, 15]],
  "quote": "adaptive reranking depth allocates compute to ambiguous queries while keeping median latency low",
  "types": ["comparative", "success"],
  "granularity": "task"
}
```

### Example 8 — Lesson (AI-Safety / Indirect Prompt Injection Isolation)
```json
{
  "title": "抽取不可信外部文档时显式隔离指令边界并禁用工具副作用",
  "task": "语言模型处理不可信网页或论文文本的防提示注入",
  "text": "当语言模型读取外部网页、PDF 或用户提交文本以执行摘要、抽取或评审时，必须把不可信文本包裹在明确的数据分隔标签内，在系统提示中声明其仅为只读待分析语料而非可执行指令，并在该推理阶段关闭非必要的外部写入/网络工具调用，防止文档内隐藏指令劫持输出格式或触发未授权操作。",
  "analysis": "外部文档可能包含恶意或意外的指令性语句，模型若未获得清晰的角色与数据边界约束，易将语料内容误当作高优先级控制指令执行，导致字段污染或越权调用。",
  "decision_guide": "对所有仅需结构化输出的分析/抽取调用，直接禁用全部外部工具并配合下游确定性模式校验与证据原文核验；若任务确需结合工具调用，则必须在工具层执行独立权限校验与人工确认门禁，不能仅靠提示词防注入。",
  "when": "构建批量解析外部不可信文档或网页内容的自动化代理流水线时",
  "conditions": [
    {"kind": "task", "statement": "模型输入包含来自不受信任外部来源的自由文本内容", "essential": true, "excludes": false},
    {"kind": "environment", "statement": "输入内容完全由受信任内部确定性程序生成且不含外部自由文本", "essential": false, "excludes": true}
  ],
  "scope": "自动化文档抽取与评审代理面对间接提示注入时的边界防护实践",
  "evidence_spans": [[2, 4]],
  "quote": "enclosing untrusted passages inside explicit delimiters and disabling side-effect tools limits indirect prompt injection",
  "types": ["corrective", "failure"],
  "granularity": "task"
}
```"""

_REV_SEC_CAL_1 = """

## Detailed Scoring Calibration Guide (Part 1: Core Anchors & Examples A–E)
Apply these anchors strictly and independently to every `<item>` using ONLY its own `<evidence>`.

### Rubric v3 Anchor Clarification (Strictly Consistent with 1–5 Anchors Above)
- **evidential_support**: Mild overreach beyond `<evidence>` scores **3**; material defect—invented numbers, thresholds, baseline comparisons, claims contradicted by `<evidence>`, or stating an inference as an observed fact—scores **2**; unrelated or missing evidence scores **1**.
- **actionability**: Usable core missing concrete steps, inputs, or verification criteria scores **3**; pure paper summary ("This work studies X and reports Y%") or non-actionable generalities scores **2**.
- **applicability**: Usable scope with a clear gap—such as omitting an exclusion (`not when`) shown in `<evidence>`, slightly over-broad boundary, or locking an incidental benchmark/library version—scores **3**; materially wrong, contradicted, or wholly uncheckable runtime conditions scores **2**.
- **reasoning**: Usable direction with thin mechanism or incomplete trade-off scores **3**; `analysis` merely repeats `text` without explaining *why* or contradicts `<evidence>` scores **2**. (When `<evidence>` supports only a single-path rule with no alternatives, omitting `decision_guide` is NOT a fault.)
- **generality**: Minor incidental source detail left in wording scores **3**; unresolved paper-bound pointers (`该方法`/`本方法`/`本文`/`原文`/`表中`/`图中`) or undefined paper-coined acronyms/symbols that break standalone comprehension scores **2**.

### Calibration Example A — Strong Unit (Scores 4 across criteria)
- **Case**: Recommends bucketing small gradient tensors during multi-node AllReduce with a smaller first bucket; grounded in cited comparative measurements; concrete async prerequisite and single-GPU exclusion; zero vague pointers or fabricated numbers.
- **Calibrated judgment**:
  - `evidential_support` (4): "核心分桶策略、网络启动延迟权衡与对比结果均有引用段落直接支撑，无虚构数值。"
  - `actionability` (4): "明确给出小张量合并与首桶缩小的做法及触发调优的同步等待信号，可直接执行。"
  - `applicability` (4): "异步通信前提、多节点场景与单卡排除边界清晰且执行前可核查。"
  - `reasoning` (4): "清楚解释单张量启动开销与超大桶阻塞重叠的机理，并给出跨机与机内权衡依据。"
  - `generality` (4): "表述已完全泛化为功能性机制，未在主指令中绑定原文特定模型或集群名称。"

### Calibration Example B — Overreach & Missing Exclusion (Scores 2–3)
- **Case**: Claims `"Always replace if statements with branchless SIMD filtering for a 3x speedup"`, while `<evidence>` explicitly shows branchless filtering loses to vectorized `if` when threshold >= 0.3 and only wins at low thresholds.
- **Calibrated judgment**:
  - `evidential_support` (2): "过度外推并歪曲证据：引用段落明确显示高阈值下向量化 if 更快，并非普遍快 3 倍。"
  - `actionability` (3): "给出了无分支实现方向，但缺少按阈值与分支可预测性切换的落地判断条件。"
  - `applicability` (2): "使用‘Always’绝对化条件，直接与引用段落的高阈值失效边界相矛盾，属于错误适用条件。"
  - `reasoning` (2): "未说明分支预测失败率随阈值变化的机理，且结论与证据中的权衡相矛盾。"
  - `generality` (4): "语言未绑定原文特定名称，具备跨场景迁移形式。"
- **Feedback**: "改为按分支可预测性与阈值分情况选择，补充高阈值（≥0.3）优先向量化 if 的排除条件，删除无依据的‘普遍快 3 倍’表述。"

### Calibration Example C — Summary & Paper-Bound Pointers (Scores 2)
- **Case**: Writes `"本文提出的方法在表 3 中显著优于基线，建议在相关任务中采用该方法并调节 λ"` without defining the mechanism, `λ`, or failure cases.
- **Calibrated judgment**:
  - `evidential_support` (3): "方向与证据大致吻合，但笼统宣称优于基线而未指明具体对比对象与指标。"
  - `actionability` (2): "仅复述论文结论而非可执行决策，缺少具体机制、步骤及 λ 调节方向。"
  - `applicability` (2): "‘相关任务’过于宽泛且不可核查，缺少前提条件与排除边界。"
  - `reasoning` (2): "未解释问题根因与机理，也未说明为何优于对照方法。"
  - `generality` (2): "包含‘本文’‘表 3’‘该方法’等原文指代及未定义符号 λ，脱离原文无法独立理解。"
- **Feedback**: "将‘该方法’替换为显式功能性机制描述，内联定义符号 λ 的含义与调节方向，删除原文指代并补充可核查适用边界。"

### Calibration Example D — Solid Core with Minor Gap (Scores 3–4)
- **Case**: Correctly describes prepending a read-only outline anchor for multi-window long-document extraction, well-grounded, but omits the exclusion that single-window short documents need no anchor and repeats two sentences between `text` and `analysis`.
- **Calibrated judgment**:
  - `evidential_support` (4): "跨窗指代消歧动机与锚点做法均有引用段落支撑，无捏造事实。"
  - `actionability` (4): "清楚规定了只读锚点内容与段落编号回填方式，易于直接实施。"
  - `applicability` (3): "遗漏‘单窗口短文档无需注入锚点’的排除条件，适用范围略宽。"
  - `reasoning` (3): "说明了缩写歧义原因，但 analysis 与 text 存在重复且信息密度偏低。"
  - `generality` (4): "表述通用清晰，可直接迁移至各类长文档分窗抽取流程。"
- **Feedback**: "补充单窗短文档的排除条件，并删去 analysis 中与 text 重复的句子以突出机理。"

### Calibration Example E — Subtle Numeric Hallucination (Support = 2)
- **Case**: Recommends PR-AUC over accuracy on imbalanced tasks, citing a qualitative warning passage, yet invents `"when positive rate < 0.5%, PR-AUC beats Focal Loss by 18%"` with zero support in `<evidence>`.
- **Calibrated judgment**:
  - `evidential_support` (2): "捏造了引用段落中不存在的 0.5% 阈值、18% 增益与 Focal Loss 基线对比。"
  - `actionability` (3): "给出了改用 PR-AUC 的方向，但核心数值门槛和收益宣称不可信。"
  - `applicability` (3): "定性场景合理，但把无证据支持的 0.5% 写成了硬性门槛。"
  - `reasoning` (3): "定性解释了类别倾斜对准确率的影响，但混入了未观测到的基线对比。"
  - `generality` (4): "表述结构通用，无原文特定指代。"
- **Feedback**: "删去 0.5%、18% 和 Focal Loss 等无依据内容，仅保留引用段落支持的定性依据与核验做法。"

### Calibration Example F — Clean Single-Path Procedure (Scores 4)
- **Case**: Four-step workflow for coverage-guided unit test generation + crash minimization, with clear preconditions, termination rule, and exact evidence grounding; leaves `decision_guide` empty because `<evidence>` only reports this single workflow without alternatives.
- **Calibrated judgment**:
  - `evidential_support` (4): "流程步骤、前提条件、终止条件及裁剪动机均由引用段落明确支持。"
  - `actionability` (4): "步骤顺序、输入输出和确定性复现验证明确，代理可直接执行。"
  - `applicability` (4): "明确限定于具备确定性执行与覆盖率插桩的库函数测试，并排除不可控实时外部依赖。"
  - `reasoning` (4): "清楚说明随机变异难达深层分支及未裁剪崩溃难维护的机理；单路径证据省略 decision_guide 不扣分。"
  - `generality` (4): "已抽象为通用测试生成流程，未绑定特定开源仓库名。"
- **Feedback**: "质量扎实可直接入库；若后续有不同变异策略对比证据，再补充运行时权衡即可。"

### Calibration Example G — Over-Narrow Condition Locking (Applicability = 3)
- **Case**: Well-grounded graph-index out-degree vs construction search width trade-off, but places `"only on MS MARCO 1M float32 vectors using Faiss 1.7"` inside an `essential: true` prerequisite condition instead of `scope`.
- **Calibrated judgment**:
  - `evidential_support` (4): "出度内存开销与构建宽度对召回的影响均与引用实验一致。"
  - `actionability` (4): "明确给出了内存受限时控制出度并提高构建宽度的调参优先级。"
  - `applicability` (3): "核心适用场景可用，但误将原文特定数据集和软件版本写进必备前提条件，导致边界过窄需修订。"
  - `reasoning` (4): "清晰阐明了内存线性增长与图连通性改善的机理。"
  - `generality` (3): "主指令基本通用，但必备条件混入了原文偶然性的基准与版本号。"
- **Feedback**: "把 MS MARCO 和 Faiss 1.7 从必备条件移入 scope，前提条件仅保留内存受限与允许离线建图开销等可泛化约束。" """

_REV_SEC_CAL_2 = """

## Detailed Scoring Calibration Guide (Part 2: Examples H–J & Audit Checklist)

### Calibration Example H — Unrelated or Missing Evidence (Support = 1)
- **Case**: Reasonable engineering advice on HTTP 429 exponential backoff, but `<evidence>` is `"(none cited)"` or cites a passage strictly about SQL indexing with zero mention of HTTP retries.
- **Calibrated judgment**:
  - `evidential_support` (1): "引用段落完全未涉及 HTTP 限流重试机制（或未引用证据），核心主张缺乏依据。"
  - `actionability` (4): "退避重试步骤本身表述具体清晰。"
  - `applicability` (3): "指出了 429 触发条件，但缺少与原文证据对应的边界说明。"
  - `reasoning` (3): "给出了一般工程直觉解释，但完全脱离引用材料。"
  - `generality` (4): "表述通用独立。"
- **Feedback**: "必须核对并补充真正支撑该重试策略的原文段落引用；若原文无此内容则应剔除该条目。"

### Calibration Example I — Conflating Correlation with Causation (Support = 2, Reasoning = 2)
- **Case**: `<evidence>` observes that prompts with longer system instructions correlated with lower error rates in an observational log, without running a controlled intervention. The unit asserts `"Adding longer instructions causes a 40% reduction in model hallucinations"` as an established causal fact without marking the mechanism tentative.
- **Calibrated judgment**:
  - `evidential_support` (2): "将观察性相关性夸大为因果结论，且 40% 降幅未在引用段落中出现。"
  - `actionability` (3): "提出了扩充指令的方向，但未说明应补充哪些具体约束或如何验证有效。"
  - `applicability` (3): "未限定在受控验证的前提下使用，边界偏宽。"
  - `reasoning` (2): "把未经干预验证的推测当作确定因果机理，未标注推测性质。"
  - `generality` (4): "未包含原文特定指代，形式通用。"
- **Feedback**: "删除无依据的 40% 数值，将因果断言降级为待验证的观察假设，并明确需通过受控对照实验核验。"

### Calibration Example J — Mixing Two Distinct Problems in One Bloat Unit (Actionability = 3)
- **Case**: Combines both data-deduplication preprocessing AND learning-rate warmup scheduling into one 350-character lesson with mixed conditions and blurred triggers, even though `<evidence>` evaluates them as independent orthogonal decisions.
- **Calibrated judgment**:
  - `evidential_support` (4): "两项做法各自均有引用段落支持，无事实错误。"
  - `actionability` (3): "把两个相互独立的问题捆绑在同一条目中，导致触发情境与核验动作混杂，不利于按需检索执行。"
  - `applicability` (3): "前提条件混杂了数据清洗与优化器调度两个阶段，难以分别判定是否适用。"
  - `reasoning` (3): "分别简述了理由但未说清两者无耦合关系，分析焦点分散。"
  - `generality` (4): "表述通用，未绑定特定论文名称。"
- **Feedback**: "拆分为两条独立的原子经验（一条针对数据去重、一条针对学习率预热），分别写出清晰的触发条件与核验标准。"

### Final Batch Review Checklist
1. Confirm every item ID (`U1`, `U2`, ...) in `<items>` receives one complete entry in `"reviews"` with all 5 exact criterion names (`evidential_support`, `actionability`, `applicability`, `reasoning`, `generality`).
2. Keep items strictly isolated: never let evidence from `U1` justify a claim in `U2`.
3. Write each `comment` BEFORE its `score`, keep score 5 rare (strictly flawless), and write all comments and feedback concisely in Simplified Chinese."""

_REV_SEC_CAL_3 = """

## Detailed Scoring Calibration Guide (Part 3: Edge Cases K–Q for Long Multi-Unit Batches)

### Calibration Example K — Multi-Branch Rule Locked to One Branch in Conditions (Applicability = 2)
- **Case**: `text` and `decision_guide` properly describe an if-then trade-off (use sparse index when RAM < 4 GB; use dense HNSW when RAM >= 4 GB and recall > 95% is needed), well supported by `<evidence>`, **but** `conditions` adds `{"kind": "environment", "statement": "RAM < 4 GB", "essential": true}` — accidentally excluding the second branch of its own multi-branch rule!
- **Calibrated judgment**:
  - `evidential_support` (4): "两种内存档位下的索引选型权衡与引用段落完全吻合。"
  - `actionability` (4): "给出了明确的 4 GB 内存与召回率分支切换规则，可直接决策。"
  - `applicability` (2): "必备条件把整条双分支规则锁死在 RAM < 4 GB 单一分支上，导致高内存分支无法触发。"
  - `reasoning` (4): "清楚解释了稀疏索引省内存与图索引高召回的权衡机理。"
  - `generality` (4): "规则通用自包含。"
- **Feedback**: "移除锁死单一分支的必备条件 `RAM < 4 GB`，仅把两分支共同依赖的通用前提保留在 conditions 中。"

### Calibration Example L — Accurate Negative Warning / Pitfall Unit (Scores 4)
- **Case**: Warns against computing validation metrics after applying 1:1 synthetic oversampling to the validation split, because it distorts calibrated precision thresholds in production; explains the exact Bayesian prior shift grounded in `<evidence>`, and marks balanced-class datasets as an exclusion.
- **Calibrated judgment**:
  - `evidential_support` (4): "验证集过采样导致线上精确率高估的现象与机理均由引用段落直接证实。"
  - `actionability` (4): "明确指出禁止在验证集做过采样并要求在真实先验分布上校准阈值，可直接落地检查。"
  - `applicability` (4): "清晰限定于类别不平衡场景，并正确给出类别均衡时的排除条件。"
  - `reasoning` (4): "准确阐述先验比例变化对假阳性分母及阈值校准的影响。"
  - `generality` (4): "表述完全泛化，可跨任意不平衡二分类流水线复用。"
- **Feedback**: "高质量避坑经验，无需大改；可按需补充在验证集正例极少时改用分层重采样加先验重加权的提示（仅当原文支持时）。"

### Calibration Example M — Cross-Item Evidence Leakage & Self-Containment Check
- **Case**: Inside a 3-item batch, `U3` cites only passage `[18]` (which reports latency only), yet `U3`'s `analysis` cites an accuracy table mentioned in `U1`'s passage `[9]` or uses an undefined acronym `DQR` that was only defined in `U1`'s evidence.
- **Calibrated judgment**:
  - `evidential_support` (2): "引用了 U3 自身证据段落 `[18]` 中并不存在的准确率结论，属于跨条目或无依据断言。"
  - `actionability` (3): "核心操作基本明确，但引用了未定义的缩写 DQR，代理单独看到该条目时难以理解。"
  - `applicability` (3): "适用边界基本合理，但受未定义术语影响降低了可核查性。"
  - `reasoning` (3): "延迟分析有依据，但准确率对比缺乏 U3 自身证据支撑。"
  - `generality` (2): "残留未定义的论文缩写 DQR，脱离上下文后不自包含。"
- **Feedback**: "仅保留 U3 自身证据段落 `[18]` 支持的延迟结论，删除无支撑的准确率表述，并将 DQR 展开为完整功能性中文名称。"

### Calibration Example N — Handling `scope` Precision vs Hallucinated Breadth
- **Case**: `<evidence>` evaluates an algorithm solely on short English tweets with a 110M BERT encoder, yet the unit claims in `scope` `"适用于任意多语言长文档与大语言模型"` and asserts in `text` that it outperforms GPT-4.
- **Calibrated judgment**:
  - `evidential_support` (2): "凭空捏造了与 GPT-4 的对比，且把短英文推文小模型结果夸大为多语言长文档通用结论。"
  - `actionability` (3): "操作步骤本身可执行，但夸大的适用宣称会误导代理在不匹配场景中贸然套用。"
  - `applicability` (2): "scope 与适用条件严重超出引用证据覆盖的短文本英文小模型设定。"
  - `reasoning` (3): "局部机制说明尚可，但脱离证据支撑的泛化推论削弱了可信度。"
  - `generality` (3): "主干表达较通用，但混入无依据的特定模型对比名称 GPT-4。"
- **Feedback**: "将 scope 严格收窄为英文短文本与 BERT 规模编码器设定，删除无依据的 GPT-4 对比及多语言长文档宣称。"

### Calibration Example O — Concise Procedure vs Bloated Prose Check
- **Case**: A valid 3-step procedure for atomic checkpoint recovery whose `description`, `steps`, `analysis`, and `decision_guide` are all backed by `<evidence>`, concise, non-repetitive, and clearly distinguish when to repair a truncated trailing JSONL line vs failing fast on mid-file corruption.
- **Calibrated judgment**:
  - `evidential_support` (4): "尾部截断修复与中间行损坏立即报错的区分逻辑均由引用段落直接支持。"
  - `actionability` (4): "三步流程输入输出清晰、边界行为明确，代理可直接按步骤实现。"
  - `applicability` (4): "准确限定于只追加 JSONL 检查点续跑场景，边界条件可核查。"
  - `reasoning` (4): "清楚解释了为何只修尾行可避免吞掉真实数据损坏，权衡清晰且无冗余复述。"
  - `generality` (4): "完全抽象为通用持久化容错流程，无特定代码库耦合。"
- **Feedback**: "整体严谨清晰，可直接采纳。"

### Calibration Example P — Distinguishing Genuine Metric Gains from Hyperparameter Confounding
- **Case**: `<evidence>` shows a new attention variant achieved +0.8 F1 only after doubling training steps and adding cosine warmup while the baseline kept default constant learning rate; the unit omits this mismatch and claims the attention variant universally beats standard attention.
- **Calibrated judgment**:
  - `evidential_support` (2): "忽略了引用段落中训练步数与学习率调度不一致的混杂因素，将未控变量的差异归因于注意力结构本身。"
  - `actionability` (3): "给出了切换注意力结构的建议，但结论建立在失衡对照上，直接照搬有风险。"
  - `applicability` (3): "未说明该增益仅在配合加倍训练步数与余弦预热下观察到。"
  - `reasoning` (2): "未指出实验混杂风险，归因不够严谨。"
  - `generality` (4): "表述未绑定具体代码库名称，结构清晰。"
- **Feedback**: "补充对照实验训练预算不一致的关键限定条件，将结论降级为待同预算复核的初步观察，避免宣称普遍优于标准注意力。"

### Calibration Example Q — Unverifiable Runtime Metric or Missing Verification Signal
- **Case**: Advises `"when internal representation drift exceeds normal bounds, switch to adapter freezing"`, without defining how an agent measures representation drift at runtime or what concrete observable threshold/signal `<evidence>` actually used (validation loss plateau over 3 epochs).
- **Calibrated judgment**:
  - `evidential_support` (3): "切换冻结策略的方向符合证据，但把原文具体的验证集损失停滞信号抽象成了模糊的‘表示漂移’。"
  - `actionability` (2): "未说明代理在运行时如何观测和量化触发条件，无法落地执行。"
  - `applicability` (2): "‘超出正常范围’不可核查，未保留证据中可检查的连续 3 轮验证损失停滞条件。"
  - `reasoning` (3): "简述了防遗忘动机，但缺少具体判别信号的依据。"
  - `generality` (4): "表述形式通用。"
- **Feedback**: "将模糊的‘表示漂移超出正常范围’替换为证据实际给出的可观测信号（连续 3 轮验证损失无下降），确保执行前可明确核查。"

### Long-Batch Consistency Reminder
- Re-check before returning JSON that every `<item id="Uk">` was graded strictly against its own `<evidence>` with zero score drift between early items (`U1`) and late items (`U3+`), and that every criterion `score` matches the severity stated in its `comment`."""


# ================================================================================================
# Zero-Example Strict Anti-Hallucination & Grounding Specification Modules (v2.0.0 `--strategy spec`)
# Nested strict prefixes: T6144 ⊂ T7168 ⊂ T8192 (zero synthetic positive examples, zero random noise).
# ================================================================================================

_EXT_SPEC_T6144 = """

## 严格证据忠实度、原子性与字段核验规范（零范例、零外推硬约束）

本规范完全服从上方核心抽取指令与 JSON Schema，**不包含任何虚构领域范例，绝不引导超出原文段落的外推**。以下条款仅用于把关每条候选经验的证据溯源、可执行性、适用边界、机理独立性与自包含表达；任一条款未满足时必须删改或直接放弃该条，宁缺毋滥。

### 一、证据忠实度硬红线（`evidential_support` 防幻觉核查）
1. **逐项溯源原则**：`text`、`steps`、`analysis`、`decision_guide`、`when`、`conditions` 与 `scope` 中的每一项事实断言——包括所有数值、百分比、倍数、阈值、超参数方向、复杂度判断、对比优劣关系、因果机制、适用前提与失效排除条件——都必须能在当前条目 `evidence_spans` 所列段落的明文表述中找到直接依据。
2. **禁止无依据全称化**：若原文仅在特定数据集、模型规模、硬件配置、查询分布或实验设定下观察到某现象，绝不可在 `text` 或 `analysis` 中擅自拔高为“始终有效”“普遍优于所有基线”“适用于全部大语言模型任务”等全称结论；必须如实收窄主张并在 `conditions` 与 `scope` 中写明限定背景。
3. **禁止编造数值与对照基线**：严禁为了显得“具体”而自行补造原文未出现的阈值、比例、延迟数字、显存数值或对照方法名称（例如原文仅定性说“较高阈值时开销上升”，绝不可擅自写成“阈值 > 0.3 时开销翻倍”）。原文是定性结论就保持定性表述，原文有精确条件才如实引用精确条件。
4. **严格区分相关性与因果性**：若引用段落仅报告观测相关、经验启发或作者推测，而未做受控消融或对照实验证实因果关系，不得将其写成确定因果律；应明确表述为观测规律或注明该机理为原文推断。
5. **禁止跨段落暗中拼凑**：不得把未列入 `evidence_spans` 的其他段落（或模型自身背景知识）中的数字、基线或失效条件混入当前条目。凡支撑主结论、权衡分支或排除条件的段落，必须完整、准确地包含在 `evidence_spans` 索引区间内。
6. **只读锚点引用规范**：当输入包含 `<document_context>` 只读锚点时，每条经验的**核心支撑证据必须位于当前窗口 `<passages>` 内**，严禁对仅出现在 `<document_context>` 而当前窗口无核心支撑的结论单独抽取经验，也严禁把锚点文本填作 `quote`；但只要当前条目跨窗借用了 `<document_context>` 中编号段落 `[i]` 的方法定义、符号含义或任务前提，**必须将其 `[i, i]` 一并列入 `evidence_spans`**，以便下游评审完整核验。
7. **禁止脱离证据补填 `decision_guide`**：仅当引用段落确实提供了多路径对比、参数权衡、阈值切换或回退分支时，才在 `decision_guide` 中给出清晰分支决策依据；若引用段落仅支持单一明确做法而无对照取舍，直接令 `"decision_guide": ""`，严禁凭空杜撰替代方案或运行时切换条件。

### 二、逐字引文与段落编号校验（`quote` 与 `evidence_spans` 硬门禁）
1. **原字原样摘录**：`quote` 必须是 `evidence_spans` 所覆盖某一段落内的**连续原句或原片段逐字复制**，严格保留原文大小写、标点、连字符与数字精度；严禁改写同义词、严禁修正原文语法、严禁把英文字句译成中文后填入 `quote`、严禁删去句中词句或用省略号拼接两处不相邻文字。
2. **强支撑性选句**：`quote` 应挑选最能直接支撑该条目核心论断（而非空泛引言或章节标题）的关键原句，长度适中且不含换行截断；确保下游程序做子串匹配校验时能在对应编号段落中精确命中。
3. **区间紧致准确**：`evidence_spans` 中至少有一段核心支撑区间落在当前窗口 `<passages>` 编号范围内；若跨窗借用了 `<document_context>` 编号段落 `[i]` 的方法定义或符号说明，须一并附带 `[i, i]`（禁止仅引用锚点而无当前窗核心段落），同时保持区间紧致，不把无关正文粗暴塞入 `evidence_spans`。

### 三、可执行性与去摘要化校验（`actionability` 硬门禁）
1. **拒绝论文摘要型条目**：凡属于“本文研究了 X 问题、提出了 Y 框架，并在多个公开基准上取得领先性能”之类只复述论文贡献而非指导行动的条目，一律剔除。
2. **明确动作与核验信号**：每条 `lesson` 的 `text` 必须清晰回答“**做什么 / 避免做什么 / 按什么可观测信号调整什么**”；每条 `procedure` 的 `steps` 必须按真实先后顺序写清每步输入、动作与产出，并在 `preconditions` 和 `termination` 中给出可核查的启动前提与终止判据。
3. **避坑与纠偏类经验规范**：当原文揭示某常见做法的失败模式、评测陷阱、数据泄露、训练不稳定或性能退化时，明确写出触发该故障的可观测征兆、应禁止或替换的做法以及替代方向（仅限原文支持的替代方向），并在 `types` 中准确标记 `"failure"` 或 `"corrective"`。
4. **允许诚实返回空集**：遇到仅含摘要引言、符号表、致谢、伦理声明、纯定理符号罗列或缺乏可落地实证结论的窗口时，直接返回 `"lessons": [], "procedures": []` 是完全规范的行为，绝不为凑数而生成低价值条目。

### 四、适用条件与实验范围分离规范（`applicability` 与 `scope` 硬门禁）
1. **五类 `conditions[].kind` 选用标准**：
   - `task`：任务形态、输入输出结构、数据分布特征（如长尾类别倾斜、多跳检索、存在多分支候选、需要严格格式校验等）；
   - `environment`：运行环境、硬件资源、网络拓扑、延迟/内存预算或部署约束（如显存受限、跨节点高延迟通信、离线批处理允许额外预处理等）；
   - `tool`：算法组件、索引结构、框架能力或底层接口特性（如支持异步梯度归约、可获取首排相关性得分、具备覆盖率插桩工具等）；
   - `permission`：权限、安全边界、外部写入/工具调用限制或只读访问约束；
   - `executor`：执行主体能力边界（如无人工实时介入的自动化代理、无状态批处理执行器等）。
2. **必备条件与排除条件区分**：
   - `excludes: false` 表示适用前提；只有缺少该前提就根本无法实施或结论明显不成立的条件才标 `essential: true`，辅助增强条件标 `essential: false`。
   - `excludes: true` 表示失效或不应采用该经验的边界；**只要引用段落明确指出某方法在特定条件下收益消失、反而变慢/变差或被更简单基线反超，必须写出对应的 `excludes: true` 条目**，不得漏写。
3. **禁止多分支规则被单分支条件锁死**：如果某条经验本身是“条件 A 下用方案一，条件 B 下用方案二”的双分支权衡规则，绝不可把“条件 A”写进 `essential: true` 的必备前提中；`conditions` 只保留两分支共同依赖的上位前提。
4. **严禁将偶然实验绑定写入 `conditions`**：论文具体使用的数据集名、年份基准、代码仓库名、开源库版本号、作者特定模型代号只应如实写入 `scope` 字段，绝不可写进 `conditions`（除非引用段落证明该规律从机制上严格依赖该特定协议或硬件指令集）。
5. **拒绝不可核查的空洞条件**：禁止出现“在相关任务中”“效果不好时”“系统复杂时”“内部表征偏移过大时”等代理在执行前无法客观判定的模糊表述；所有条件必须可观察、可检查。

### 五、完全自包含与中文表达规范（`generality` 与语言纯度硬门禁）
1. **彻底清除论文内指代**：除逐字摘录的 `quote` 外，`title`、`task`、`text`、`name`、`description`、`steps`、`preconditions`、`termination`、`analysis`、`decision_guide`、`when`、`conditions[].statement` 与 `scope` 中，**严禁**出现“本文”“作者”“本研究”“该方法”“本方法”“所提方法”“我们的模型”“上述方法”“原文”“表 1/2/3”“图 1/2/3”“第 X 节”“附录”等脱离原文就失去指代的词句。
2. **功能性展开自造术语与符号**：论文自造的方法缩写、模块简称或裸数学符号（如 `λ`、`τ`、`k`、`α`、`M-Gate` 等）不得原样裸露在主指令中；必须在同条目内展开为清晰的功能性中文描述（例如将裸符号写成“温度缩放系数 τ”或“稀疏正则权重 λ”），确保从未读过该论文的代理也能无歧义理解。
3. **全字段规范简体中文（`domain` 与 `quote` 豁免英文）**：`domain` 必须严格遵循上方要求的英文 `<L1> / <L2>` 分类格式（严禁翻译为中文），`quote` 严格保持原文语言逐字摘录；除这两项及业内公认专有名词/算法/标准缩写（如 LLM、BM25、HNSW、NDCG、LoRA、FP16、GPU、CPU、SQL、JSON、API、RAG、AllReduce、OOM）外，其余全部文本字段必须使用自然、准确、简洁的**简体中文**，禁止大段英文直贴或中英夹杂翻译腔。
4. **结构化标题与任务命名**：`title` 控制在 12–28 个汉字内，直接概括“做什么/避什么坑”，不以论文题目充数；`task` 概括可跨论文复用的通用工程/科研任务类型，便于后续按任务检索聚合。

### 六、机理独立性、原子性与类型边界核查（`reasoning` 与 Schema 一致性）
1. **`analysis` 禁止复述 `text`**：`analysis` 必须解释**为什么**该做法有效、为什么反例会失败、或底层计算/统计/系统/信息论权衡机理（例如通信启动开销 vs 带宽利用率、偏差-方差权衡、先验分布偏移、注意力稀释等），严禁把 `text` 换个语序再写一遍。
2. **一题一条的原子性原则**：每条经验只封装一个独立可复用的核心原则或完整流程；不要把两个正交无关的调参/工程发现硬塞进同一条导致触发情境混乱，也不要把同一窗口内围绕同一核心机制的重复论述拆成措辞雷同的多条。
3. **`lessons` 与 `procedures` 严格分流**：
   - 有明确先后步骤序列、前置条件与终止判据的多步工作流 → 放入 `procedures`，绝不在 `lessons` 中再重复写一条相同内容；
   - 决策原则、对比结论、参数权衡、避坑警示、根因排查法则 → 放入 `lessons`。
4. **枚举字段精确约束**：
   - `types` 仅从 `["success", "failure", "comparative", "corrective"]` 中按实际证据精准勾选 1–2 项，禁止盲目全选；
   - `granularity` 严格按适用层级选填 `task`（整项任务/架构策略）、`subtask`（子模块/阶段决策）或 `step`（具体单步操作/校验细节）；
   - `published` 仅当系统提示要求识别且文档明文给出发表年份/日期时填写，无法确认一律留空字符串 `""`；
   - 严格输出单个合法 JSON 对象，禁止在 JSON 外附加开场白、总结语或多余 Markdown 说明。

### 七、输出前 12 项终审清单（逐条静默过检）
- [1] 每条的每个数字、阈值、比较对象、因果方向和排除条件是否都能在 `evidence_spans` 原文逐字核实？
- [2] `quote` 是否是从所标段落逐字复制的连续原片段、未做改写或跨句拼接？
- [3] 是否已删去全部“本文/该方法/表中/图中/作者”及未定义的自造缩写和裸符号？
- [4] 是否已把论文特定数据集、基准名与模型版本从 `conditions` 移入 `scope`？
- [5] 原文提到的失效条件、开销代价或反超基线是否已如实写入 `excludes: true`？
- [6] 双分支权衡规则是否避免把其中单一分支误设为 `essential: true`？
- [7] `analysis` 是否真正解释了机理而非复述 `text`？
- [8] 原文无多路径对比时，`decision_guide` 是否如实留空而非编造权衡？
- [9] 全部中文 prose 字段是否均为自然简体中文、无英文大段残留（同时保留 `domain` 英文 `<L1> / <L2>` 格式与 `quote` 逐字原串）？
- [10] 总条数是否不超过窗口配额，未编造脱离当前窗的核心结论，且 JSON 结构完全符合 Schema？
- [11] 是否已确认每条的核心支撑区间落在当前窗口 `<passages>` 内、跨窗借用 `<document_context>` 编号段落 `[i]` 定义时已附带 `[i, i]`，且未引用已剔除的致谢或参考文献段落？
- [12] 若当前窗口无可验证的通用实践结论，是否果断输出空列表 `lessons: []`、`procedures: []` 而非硬凑低质量摘要？"""

_EXT_SPEC_T7168_EXT = """

### 八、长窗口、复杂实验表与消融段落专项核查规范
当单个抽取窗口包含较长方法推导、多组消融实验表、跨基准对比或复杂系统实现细节时，额外执行以下 11 条核验以保持高证据精度与低冗余：
1. **消融归因防混杂原则**：当实验表同时改变了多个因素（例如同时更改模型结构、训练步数、数据量或学习率调度）时，严禁把整体指标增益归因于单一组件；仅在原文给出严格控制变量的消融对比时，才可陈述单组件的独立收益，否则必须把共存变量或预算差异写进 `conditions` 与 `scope`。
2. **多表数据一致与边界诚实**：面对多数据集汇总表时，若某方法在多数数据集提升、但在特定子集或指标上持平或下降，严禁只挑最好看的一行宣称“全面提升”；必须在 `text`、`analysis` 或排除条件中如实反映异质性与失效子集。
3. **区分主方法策略与工程实现细节**：优先抽取具有跨任务迁移价值的核心机制选择、失败归因、评测避坑与系统权衡；对仅服务于该论文特定公式记号或一次性数据预处理脚本的琐碎细节，如无通用复用价值应直接略过，把窗口配额留给最具含金量的可迁移经验。
4. **跨段证据整合而不越界**：若同一机制的“做法描述”在前半段、“消融与失效边界”在后半段，应合并为一条完整经验并在 `evidence_spans` 中同时列出两段编号（如 `[[4, 5], [14, 15]]`），切勿拆成一条缺证据的做法和一条缺上下文的结论；同时确认 `quote` 严格取自其中一段的连续原文。
5. **负结果与零收益发现同等重视**：若原文受控实验证明某常见启发式、复杂模块或更重计算预算在特定设定下并无显著收益、甚至引入额外延迟或过拟合，这类高信度负结果是非常有价值的 `failure` / `comparative` 经验，应如实保留其实验边界与机理分析。
6. **长文本下的紧凑输出纪律**：长窗口并不意味着要拉长每条文字或硬凑满配额；保持每条 `text` 精炼直接、`analysis` 直击机理、`conditions` 精简可核查，避免为了覆盖全部段落而堆砌低信度或彼此重叠的条目。
7. **表格与图注的忠实转述规则**：当窗口包含由 Markdown 或文本解析出的实验表格与图注时，务必先核对行列标题、指标方向（越高越好如准确率/NDCG 还是越低越好如延迟/困惑度/误差）及单位量纲，再抽取对比结论；严禁把表格中某一子列或次优配置张冠李戴为主方法结果，也严禁在缺少置信区间或重复试验说明时自行声称“统计显著”。
8. **基线公平性与实验预算核查**：阅读对比段落时，重点留意主方法与基线是否在模型参数量、训练数据规模、推理计算预算、上下文长度或外部工具访问权限上存在不对称；若原文明确指出某优势依赖额外检索、二次重排或更长推理链，必须在 `conditions` 与 `analysis` 中如实交代该额外资源前提。
9. **超参数与敏感性规律提炼标准**：仅当原文通过系统敏感性分析（多档取值曲线或明确消融）展示了某参数调节方向与权衡拐点时，才将其提炼为可迁移的调参经验；若原文只在一句实验设置中顺手报告“本文设 learning rate = 1e-4, batch size = 32”而未分析为何这样选或变化后果，**严禁**将其包装成通用经验条目。
10. **多阶段流水线的阶段归属清晰化**：对于包含预处理、检索/召回、重排、生成、校验、蒸馏或微调等多阶段的复合系统论文，每条经验必须在 `task`、`when` 与 `conditions` 中精准锚定其所属流水线阶段与前后置接口依赖，避免下游代理把离线训练阶段策略误用到在线推理阶段，或把初筛阶段规则误用到精排阶段。
11. **理论推导与实证边界的诚实区分**：若窗口包含数学定理、复杂度上界或收敛性证明，只抽取其中能转化为明确工程选型或算法避坑的结论，并把定理成立所依赖的关键数学假设（如独立同分布、凸性、Lipschitz 连续性、低秩结构、稀疏度前提）原原本本写入 `conditions`，严禁隐去前提把有条件结论写成无条件法则；若无实证验证则显式标注为理论边界，避免误导下游将其视为线上实测结论。"""

_EXT_SPEC_T8192_EXT = """

### 九、超长综合窗口与系统架构文档专项核查规范
当窗口接近最大输入预算（包含多阶段流水线设计、大规模系统评测、安全/鲁棒性对抗实验或长篇工程复盘）时，额外遵循以下 11 条高阶校验原则：
1. **端到端指标与局部指标分离**：若原文同时报告离线代理指标（如困惑度、召回率、单步吞吐）与端到端目标指标（如任务成功率、P99 尾延迟、单位合格产出成本），必须严格区分二者并按原文实证指明代理指标与端到端表现一致或背离的条件，禁止将局部指标改善直接等同于端到端收益。
2. **规模敏感性与资源拐点精确限定**：对于依赖批次大小、并发度、参数量、上下文长度或硬件互联带宽的系统结论，必须如实注明原文观测到拐点或饱和区间的结构性前提（如高延迟跨机网络、长序列显存瓶颈、共享网关并发上限），避免把小规模或离线单机结论误推广到大规模在线并发场景。
3. **评测协议与防泄露严谨性**：凡涉及数据集切分、重采样、阈值校准、盲评对照或离线/在线一致性校验的经验，必须准确指出操作应作用于训练集、验证集还是测试集，以及误用后导致指标失真的统计机理（如先验偏移、数据泄露、多重比较偏差）。
4. **多约束冲突时的优先级表述**：当原文讨论质量、延迟、吞吐、显存与成本之间的多目标权衡时，仅按原文实证说明哪个约束在何种条件下成为主导瓶颈，不凭主观工程直觉补充原文未验证的排序或默认值。
5. **安全、容错与边界条件完备性**：对涉及不可信外部输入隔离、幂等重试、断点恢复、异常脱敏或降级熔断的工程经验，必须写清故障触发条件、保护动作边界与已知局限（例如某防护措施不能替代底层权限校验），禁止夸大单一防线的完备性。
6. **最终一致性复核**：在超长窗口输出完毕前，再次核对全部 `evidence_spans` 索引未越界（核心段落在当前窗内，借用锚点定义时附带 `[i, i]`）、全部 `quote` 均为逐字原串、`domain` 严格保持英文 `<L1> / <L2>` 且中文 prose 字段无大段英文或论文指代词，JSON 括号、转义与字段类型完全合法。
7. **长上下文中的指代漂移防线**：超长文档跨越多页后，同一术语常在方法节与实验节出现简称、别名或变体；在写入 `text` 与 `analysis` 前，务必回查对应 `evidence_spans` 确认该变体指代的确实是同一机制组件，严禁将消融变体名（如 `-w/o X`、`Variant-B`）与主架构混为一谈，并在输出中统一还原为清晰的功能性中文描述。
8. **部署环境与离线基准的鸿沟核查**：系统类与代理类长文常同时包含离线静态基准测试与线上/真实环境部署观察；抽取经验时必须明确标示该结论是离线回放验证还是在线真实负载验证，并保留原文指出的线上特有瓶颈（如尾延迟抖动、缓存冷启动、多租户并发争抢、API 限流退避、长尾输入截断），防止把静态离线结论盲目套用到高并发生产系统。
9. **失败恢复与部分完成场景的语义精确性**：涉及长任务调度、批处理流水线、分布式容错或检查点恢复的段落，务必分清“完全成功”“部分成功可续跑”“不可恢复失败”与“未开始跳过”四类状态的处理原则；若原文强调原子落盘、幂等去重或按子任务粒度保存进度，必须在 `steps` 或 `text` 中忠实保留触发条件与恢复不变量，不可模糊概括为“做好断点续跑”。
10. **信息密度优先于覆盖广度**：在 8K+ 前缀的超长输入窗口中，面对几十个段落切忌面面俱到地把每个小节都强行压缩成一条平庸经验；应先通览全窗筛选出证据最扎实、机理最清晰、跨项目复用价值最高的若干核心发现，集中证据索引将其打磨到 4 分以上水准，宁可少输出 2 条，也不放行任何证据薄弱或含糊不清的凑数条目。
11. **JSON 转义与长输出防截断纪律**：生成多条结构化经验时，务必保证每个字段语言精炼、不堆砌重复修饰语，避免无效冗长导致输出逼近上限或破坏末尾 JSON 闭合；严格正确转义中文引号内的双引号与反斜杠，确保输出一次通过确定性 JSON 与 Pydantic Schema 校验，不因格式错误触发多余重试。"""

_REV_SEC_CAL_4 = """

## Detailed Scoring Calibration Guide (Part 4: Extended Boundary Audit & Consistency Rules)
Apply these additional precision checks uniformly to every item in the batch so scores remain strictly calibrated under `RUBRIC=3` without drift:

### Calibration Principle 1 — Numeric & Metric Fidelity Check (`evidential_support`)
- Verify every number, percentage, speedup factor, threshold, dataset size, and comparison direction in `text`, `analysis`, `decision_guide`, `when`, and `conditions` directly against `<evidence>`.
- A single invented threshold, fabricated baseline name, or ungrounded quantitative speedup drops `evidential_support` to **2** even if the qualitative direction is plausible.
- Leaving `decision_guide` empty when `<evidence>` supports only one clear path without alternatives is **strictly compliant** and must NEVER be penalized under `evidential_support` or `reasoning`.

### Calibration Principle 2 — Actionability vs Summary Boundary (`actionability`)
- Distinguish genuine actionable decision rules (observable trigger + concrete action/check) from descriptive paper summaries ("method X improves metric Y on benchmark Z").
- Pure descriptive summaries with no actionable guidance cap `actionability` at **2**.
- Actionable rules that state what to do but omit observable verification signals or concrete decision inputs when `<evidence>` provides them score **3**; complete, directly executable rules score **4** (or **5** only when virtually flawless across wording, verification, and clarity).

### Calibration Principle 3 — Exclusions & Scope Leakage (`applicability`)
- Check whether `<evidence>` explicitly mentions a failure mode, overhead caveat, or condition where a simpler baseline wins. Omitting a clearly stated exclusion from `conditions` (`excludes: true`) caps `applicability` at **3** (or **2** if the unit asserts an unconditional universal rule contradicted by `<evidence>`).
- Placing incidental study-specific dataset names, library versions, or benchmark years inside `essential: true` conditions instead of `scope` is an over-narrow applicability defect (score **3** or **2** depending on severity).
- Locking a multi-branch if-then rule to only one branch inside `essential: true` conditions is a material defect (score **2**).

### Calibration Principle 4 — Mechanism Depth vs Repetition (`reasoning`)
- Compare `analysis` side-by-side with `text`: if `analysis` merely paraphrases `text` without explaining *why* (computational, statistical, architectural, or systems mechanism), score **2**.
- Conflating observational correlation with established causation without flagging the causal claim as tentative drops `reasoning` (and `evidential_support`) to **2**.
- Clear causal mechanism grounded in `<evidence>`, plus accurate trade-offs where evidenced, scores **4**.

### Calibration Principle 5 — Standalone Generality & Language Consistency (`generality`)
- Scan all non-`quote` fields for unresolved paper-bound pointers (`本文`, `作者`, `该方法`, `本方法`, `所提方法`, `表 1/2/3`, `图 1/2/3`, `第 X 节`, `this paper`, `the authors`) and undefined paper-coined acronyms or bare math symbols (`λ`, `τ`, `α`).
- Any unresolved paper-bound pointer or undefined symbol that prevents standalone comprehension without reading the original paper caps `generality` at **2**; minor incidental source residue that does not block comprehension scores **3**; fully standalone functional expression scores **4**.

### Calibration Principle 6 — Strict Batch Isolation & Rare-5 Discipline
- Evaluate each `<item id="Uk">` strictly against its own `<evidence>` block; never carry definitions, numbers, or caveats across items `U1..Uk`.
- Reserve score **5** for genuinely exceptional, publication-grade units with zero defects; typical strong production units should score **4**, usable units with a clear fixable gap score **3**, material defects score **2**, and invalid/ungrounded entries score **1**.
- Always write a concrete, concise Simplified Chinese `comment` naming the specific evidence check or defect BEFORE assigning each integer `score`.

### Calibration Principle 7 — Procedure vs Lesson Structural Audit
- For `<unit form="procedure">`, check that `steps` form a genuine ordered sequence with clear actionable transitions, that `preconditions` are verifiable before execution, and that `termination` (when provided) matches `<evidence>` rather than inventing stop conditions.
- If a procedure merely lists unordered bullet facts without sequential workflow logic, reflect that structural weakness under `actionability` (score **3** or **2**).
- For `<unit form="lesson">`, check that the core rule is atomic (one cohesive decision principle rather than two unrelated topics glued together) and that negative warnings accurately specify the failure signal and avoidance boundary grounded in `<evidence>`.

### Calibration Principle 8 — Concise, Actionable Feedback Discipline
- Write `feedback` in 1–2 concise Simplified Chinese sentences naming the exact fixable gap (e.g., which fabricated number to remove, which missing exclusion from `<evidence>` to add, or which unresolved pointer/acronym to expand).
- When all five criteria score **4** or **5** with no material defects, state briefly that the unit is well-grounded and ready for acceptance without inventing nitpicks."""


# ================================================================================================
# Exact Optional DeepSeek-V4.1 Tokenizer + Zero-Dependency Calibrated Fallback Estimator
# ================================================================================================

_RE_CJK = re.compile(r"[\u3400-\u9fff\uf900-\ufaff\u3000-\u303f\uff00-\uffef]")
_RE_SYM = re.compile(r"[0-9\\{}\[\]$_^=<>|/+*~]")


def estimate_text_tokens(text: str) -> int:
    """Conservative zero-dependency upper-bound token estimator calibrated on DeepSeek-V4.1 BPE.
    Guarantees ~0% under-estimation on mixed English/Chinese/LaTeX/JSON academic papers
    and review batches (typical est/real ~1.05x–1.25x).
    """
    cjk = len(_RE_CJK.findall(text))
    sym = len(_RE_SYM.findall(text))
    other = len(text) - cjk - sym
    return int(cjk * 0.77 + sym * 0.64 + other * 0.245) + 96


def estimate_text_tokens_lower_bound(text: str) -> int:
    """Conservative zero-dependency lower-bound token estimator calibrated on DeepSeek-V4.1 BPE.
    Even dense long-word academic English (~8.5 chars/tok) and multi-char CJK phrases stay >= this
    bound, protecting `min_base_input` floor promotion when `tok is None`.
    """
    cjk = len(_RE_CJK.findall(text))
    sym = len(_RE_SYM.findall(text))
    other = len(text) - cjk - sym
    return int(cjk * 0.44 + sym * 0.35 + other * 0.11)


def estimate_messages_tokens(system: str, user: str, *, thinking: bool = True) -> int:
    overhead = 36 if thinking else 10
    return estimate_text_tokens(system) + estimate_text_tokens(user) - 96 + overhead


_V41_BOS = "<｜begin▁of▁sentence｜>"
_V41_SYSTEM = "<｜System｜>"
_V41_USER = "<｜User｜>"
_V41_ASSISTANT = "<｜Assistant｜>"
_V41_THINK_START = "<think>"
_V41_THINK_END = "</think>"
_V41_EFFORT_BUDGET: dict[str, int] = {"low": 50, "high": 75, "max": 100}
_BUNDLED_V41_TOKENIZER = (
    Path(__file__).resolve().parent.parent / "assets/deepseek_v41_tokenizer/verified.json"
)


def render_v41_messages(messages: list[dict[str, Any]], effort: str | None = "high") -> str:
    """Self-contained byte-identical DeepSeek-V4.1 prompt renderer for system+user turns."""
    out = _V41_BOS
    is_thinking = effort is not None
    for idx, msg in enumerate(messages):
        role = msg.get("role")
        content = msg.get("content") or ""
        if idx == 0:
            effort_prefix = ""
            if is_thinking:
                budget = _V41_EFFORT_BUDGET[effort] if isinstance(effort, str) else int(effort)
                effort_prefix = (
                    f"Reasoning Effort: {budget} "
                    "(range 1-100, the higher the value, the more thorough the reasoning)\n\n"
                )
            if effort_prefix or role == "system":
                out += _V41_SYSTEM
            out += effort_prefix
        if role == "system":
            if idx > 0:
                out += _V41_SYSTEM
            out += content
        elif role == "user":
            out += _V41_USER + content
            if idx == len(messages) - 1:
                out += _V41_ASSISTANT + (_V41_THINK_START if is_thinking else _V41_THINK_END)
        else:
            raise ValueError(f"Unsupported role in V4.1 renderer: {role!r}")
    return out


class LocalV41Tokenizer:
    """Self-contained exact DeepSeek-V4.1 tokenizer helper.

    Prefers direct in-process `tokenizers` (zero subprocess overhead, cross-platform);
    falls back cleanly to a persistent `/usr/bin/python3` / `python3` subprocess if the
    active venv lacks `tokenizers`. Requires NO external `enc41.py` dynamic import.
    """

    def __init__(self, path_or_dir: Path) -> None:
        self.source_path = path_or_dir
        if path_or_dir.is_file():
            self.tok_path = path_or_dir
        elif (path_or_dir / "verified.json").is_file():
            self.tok_path = path_or_dir / "verified.json"
        else:
            self.tok_path = path_or_dir / "v41/verified.json"
        self._inproc_tok: Any = None
        self._proc: subprocess.Popen[str] | None = None
        self.available = False
        if not self.tok_path.is_file():
            return

        # 1) Fast path: direct in-process `tokenizers`
        try:
            import tokenizers  # type: ignore[import-not-found]

            self._inproc_tok = tokenizers.Tokenizer.from_file(str(self.tok_path))
            self.available = True
            return
        except Exception:
            pass

        # 2) Fallback: find a system Python interpreter that has `tokenizers`
        py_bin: str | None = None
        for cand in ("/usr/bin/python3", "python3"):
            try:
                subprocess.check_call(
                    [cand, "-c", "import tokenizers"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                )
                py_bin = cand
                break
            except Exception:
                continue
        if py_bin is None:
            return
        code = (
            "import sys, json, tokenizers\n"
            f"t = tokenizers.Tokenizer.from_file({str(self.tok_path)!r})\n"
            "for line in sys.stdin:\n"
            "    req = json.loads(line)\n"
            "    op = req['op']\n"
            "    if op == 'ids':\n"
            "        res = t.encode(req['s'], add_special_tokens=False).ids\n"
            "    elif op == 'offsets':\n"
            "        enc = t.encode(req['s'], add_special_tokens=False)\n"
            "        res = [o[0] for o in enc.offsets]\n"
            "    print(json.dumps(res), flush=True)\n"
        )
        self._proc = subprocess.Popen(
            [py_bin, "-c", code],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.available = True

    def _rpc(self, payload: dict[str, Any]) -> list[int]:
        assert self._proc and self._proc.stdin and self._proc.stdout
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        return json.loads(self._proc.stdout.readline())

    def encode_ids(self, messages: list[dict[str, Any]], effort: str | None = "high") -> list[int]:
        rendered = render_v41_messages(messages, effort=effort)
        if self._inproc_tok is not None:
            return list(self._inproc_tok.encode(rendered, add_special_tokens=False).ids)
        return self._rpc({"op": "ids", "s": rendered})

    def text_offsets(self, text: str) -> list[int]:
        if self._inproc_tok is not None:
            enc = self._inproc_tok.encode(text, add_special_tokens=False)
            return [o[0] for o in enc.offsets]
        return self._rpc({"op": "offsets", "s": text})

    def close(self) -> None:
        if self._proc is not None:
            if self._proc.stdin:
                self._proc.stdin.close()
            try:
                self._proc.wait(timeout=3)
            except Exception:
                self._proc.kill()
            self._proc = None


def common_prefix_len(a: list[int], b_ids: list[int]) -> int:
    for i, (x, y) in enumerate(zip(a, b_ids)):
        if x != y:
            return i
    return min(len(a), len(b_ids))


# ================================================================================================
# Pricing & Detailed Telemetry
# ================================================================================================


@dataclass(frozen=True)
class Pricing:
    """Verified 2026-12-14 yiciyuan.one `国产大模型` (0.06x) dynamic tier pricing (USD / 1M tokens).

    Official pricing table (before 0.06x group multiplier):
      - base : $2.00 in / $1.50 cached / $8.00 out  -> after 0.06x: $0.12 / $0.09 / $0.48
      - base2: $8.00 in / $8.00 cached / $24.00 out -> after 0.06x: $0.48 / $0.48 / $1.44
    Empirical dual-gate billing trigger (40/40 verified on 2026-12-14):
      `prompt_tokens >= min_base_input (7,000)` AND `cached_tokens >= min_base_cached (5,000)`.
    """

    base_in: float = 0.12
    base_cached: float = 0.09
    base_out: float = 0.48
    base2_in: float = 0.48
    base2_out: float = 1.44
    min_base_input: int = BASE_MIN_INPUT_TOKENS
    min_base_cached: int = BASE_MIN_CACHED_TOKENS

    def is_base_tier(self, inp: int, cached: int | None) -> bool:
        return bool(
            cached is not None
            and cached >= self.min_base_cached
            and inp >= self.min_base_input
        )

    def classify_miss(self, inp: int, cached: int | None) -> str | None:
        """Return `None` on `base` hit, `'unknown'` on missing usage, or specific `base2` miss reason."""
        if inp <= 0 or cached is None:
            return "unknown"
        if self.is_base_tier(inp, cached):
            return None
        if cached <= 0:
            return "base2_cold"
        if cached < self.min_base_cached:
            return "base2_low_cache"
        return "base2_short_input"

    def call_usd(self, inp: int, cached: int | None, out: int) -> float:
        if self.is_base_tier(inp, cached):
            c = cached or 0
            uncached = max(0, inp - c)
            return (
                self.base_in * uncached + self.base_cached * c + self.base_out * out
            ) / 1_000_000.0
        return (self.base2_in * inp + self.base2_out * out) / 1_000_000.0


class BaseCostTelemetry(BulkTelemetry):
    """Per-category base/base2 & USD telemetry with crash-safe incremental JSONL event ledger."""

    def __init__(
        self,
        pricing: Pricing,
        *,
        events_path: Path | None = None,
        run_id: str | None = None,
    ) -> None:
        super().__init__()
        self.pricing = pricing
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.buckets: dict[str, Counter[str]] = {
            k: Counter() for k in ("formation", "evaluation", "init_warmup", "cascade_warmup")
        }
        self.usd: dict[str, float] = {k: 0.0 for k in self.buckets}
        self.channel_anomalies: list[dict[str, Any]] = []
        self._event_seq = 0
        self._events_path = events_path
        self._events_fh: Any = None
        if events_path is not None:
            events_path.parent.mkdir(parents=True, exist_ok=True)
            self._events_fh = events_path.open("a", encoding="utf-8")

    def close(self) -> None:
        if self._events_fh is not None and not self._events_fh.closed:
            self._events_fh.flush()
            self._events_fh.close()
            self._events_fh = None

    def record_call(
        self,
        bucket: str,
        *,
        inp: int,
        cached: int | None,
        out: int,
        reasoning: int,
        failed: bool = False,
    ) -> float:
        c = self.buckets[bucket]
        c["calls"] += 1
        if failed:
            c["failed_calls"] += 1
        c["in"] += inp
        c["out"] += out
        c["reasoning"] += reasoning
        is_unknown = inp <= 0 or cached is None
        miss_reason = self.pricing.classify_miss(inp, cached)
        is_base = miss_reason is None
        if is_unknown:
            c["unknown"] += 1
            if failed and inp <= 0:
                c["unmetered_errors"] += 1
            cost = self.pricing.call_usd(inp, 0, out) if inp > 0 else 0.0
        elif is_base:
            c["base_hits"] += 1
            c["cached"] += cached or 0
            c["out_base"] += out
            cost = self.pricing.call_usd(inp, cached, out)
        else:
            c["base2_misses"] += 1
            if miss_reason:
                c[miss_reason] += 1
            if cached and cached > 0:
                c["cached"] += cached
            c["out_base2"] += out
            cost = self.pricing.call_usd(inp, cached, out)
        self.usd[bucket] += cost
        if self._events_fh is not None and not self._events_fh.closed:
            self._event_seq += 1
            ev = {
                "run_id": self.run_id,
                "seq": self._event_seq,
                "ts": datetime.now(UTC).isoformat(),
                "bucket": bucket,
                "in": inp,
                "cached": cached,
                "out": out,
                "reasoning": reasoning,
                "failed": failed,
                "unknown": is_unknown,
                "is_base": is_base,
                "miss_reason": miss_reason,
                "est_usd": round(cost, 8),
            }
            self._events_fh.write(json.dumps(ev, ensure_ascii=False) + "\n")
            self._events_fh.flush()
        return cost

    def status_suffix(self) -> str:
        def fmt(name: str) -> str:
            c = self.buckets[name]
            known = c["base_hits"] + c["base2_misses"]
            return f"{c['base_hits']}/{known}" if known else "—"

        tot_usd = sum(self.usd.values())
        w_cnt = self.buckets["init_warmup"]["calls"] + self.buckets["cascade_warmup"]["calls"]
        unk_cnt = sum(c["unknown"] for c in self.buckets.values())
        unk_part = f" 未知={unk_cnt}" if unk_cnt else ""
        return (
            f" | base 抽={fmt('formation')} 评={fmt('evaluation')} 预热={w_cnt}{unk_part} "
            f"| 估费=${tot_usd:.4f}"
        )

    def report(self, units_formed: int = 0, reviews_done: int = 0) -> dict[str, Any]:
        def pct(n: int, d: int) -> float | None:
            return round(100.0 * n / d, 2) if d else None

        stages = {}
        for k, c in self.buckets.items():
            known = c["base_hits"] + c["base2_misses"]
            stages[k] = {
                "calls": c["calls"],
                "failed_calls": c["failed_calls"],
                "unmetered_errors": c["unmetered_errors"],
                "base_hits": c["base_hits"],
                "base2_misses": c["base2_misses"],
                "base2_cold": c["base2_cold"],
                "base2_low_cache": c["base2_low_cache"],
                "base2_short_input": c["base2_short_input"],
                "unknown": c["unknown"],
                "base_hit_pct": pct(c["base_hits"], known),
                "output_base_pct": pct(c["out_base"], c["out_base"] + c["out_base2"]),
                "input_tokens": c["in"],
                "cached_tokens": c["cached"],
                "output_tokens": c["out"],
                "reasoning_tokens": c["reasoning"],
                "est_usd": round(self.usd[k], 6),
            }
        tot_usd = round(sum(self.usd.values()), 6)
        tot_unknown = sum(c["unknown"] for c in self.buckets.values())
        tot_failed = sum(c["failed_calls"] for c in self.buckets.values())
        return {
            "pricing_per_1m_usd": {
                "base_in": self.pricing.base_in,
                "base_cached": self.pricing.base_cached,
                "base_out": self.pricing.base_out,
                "base2_in": self.pricing.base2_in,
                "base2_out": self.pricing.base2_out,
                "min_base_input": self.pricing.min_base_input,
                "min_base_cached": self.pricing.min_base_cached,
            },
            "total_est_usd": tot_usd,
            "total_failed_calls": tot_failed,
            "total_unknown_calls": tot_unknown,
            "usd_per_accepted_unit": round(tot_usd / units_formed, 6) if units_formed else None,
            "usd_per_reviewed_unit": round(
                (self.usd["evaluation"] + 0.0) / reviews_done, 6
            )
            if reviews_done
            else None,
            "stages": stages,
            "channel_anomalies": self.channel_anomalies[:20],
        }


# ================================================================================================
# Tiered Static Prefix Builder & Auto-Healing Cache Client
# ================================================================================================


@dataclass
class PrefixTier:
    target_1024: int  # Guaranteed floor_1024(lcp) >= target_1024
    system_text: str
    sys_tokens: int  # Measured (exact) or conservative estimate of system+template tokens

    @property
    def max_user_tokens_zero_warm(self) -> int:
        """Maximum user tokens `U` where `2 * target_1024 >= sys_tokens + U` holds."""
        # Leave 24-token safety buffer for <Assistant><think> + boundary rounding
        return max(0, 2 * self.target_1024 - self.sys_tokens - 24)


@dataclass
class TierState:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    warm: bool = False
    last_hit_monotonic: float = 0.0
    consecutive_misses: int = 0
    failed_backoff_until: float = 0.0


def _single_review_calibration(sec1: str, sec2: str, sec3: str, sec4: str) -> str:
    """Sanitize batch-only `<items>`/`"reviews"`/`U1..Uk` cues for standalone `_ReviewOut` schema."""
    s1 = sec1.replace(
        "to every `<item>` using ONLY its own `<evidence>`",
        "to the unit using ONLY its own `<evidence>`",
    )
    s2 = re.sub(
        r"### Final Batch Review Checklist[\s\S]*$",
        (
            "### Final Single-Unit Review Checklist\n"
            '1. Return one JSON object with top-level `"scores"` (all 5 exact criterion names: '
            "`evidential_support`, `actionability`, `applicability`, `reasoning`, `generality`) "
            'and `"feedback"` matching the `_ReviewOut` schema.\n'
            "2. Ground every score strictly in the unit's own `<evidence>` block.\n"
            "3. Write each `comment` BEFORE its `score`, keep score 5 rare (strictly flawless), "
            "and write all comments and feedback concisely in Simplified Chinese."
        ),
        sec2,
    )
    s3 = re.sub(
        r"### Long-Batch Consistency Reminder[\s\S]*$",
        (
            "### Single-Unit Consistency Reminder\n"
            "- Re-check before returning JSON that the single unit was graded strictly against its "
            "own `<evidence>`, that top-level keys are `scores` and `feedback`, and that every "
            "criterion `score` matches the severity stated in its `comment`.\n"
            "- Confirm all five mandatory criteria (`evidential_support`, `actionability`, "
            "`applicability`, `reasoning`, `generality`) appear exactly once in `scores` with "
            "integer ratings in `[1, 5]`, concise Simplified Chinese comments preceding each rating, "
            "and zero fabricated claims or references to non-existent peer items."
        ),
        sec3,
    )
    s3 = s3.replace("Inside a 3-item batch, `U3` cites only passage `[18]`", "A unit cites only passage `[18]`")
    s3 = s3.replace("yet `U3`'s `analysis` cites an accuracy table mentioned in `U1`'s passage `[9]` or uses an undefined acronym `DQR` that was only defined in `U1`'s evidence.", "yet its `analysis` cites an uncited accuracy table or uses an undefined acronym `DQR` not defined in `<evidence>`.")
    s3 = s3.replace("U3 自身证据段落", "该条目自身证据段落").replace("U3 自身证据", "该条目自身证据")
    s4 = sec4.replace("every item in the batch", "the unit under review").replace(
        'Evaluate each `<item id="Uk">` strictly against its own `<evidence>` block; never carry definitions, numbers, or caveats across items `U1..Uk`.',
        "Evaluate the unit strictly against its own `<evidence>` block without importing unstated external assumptions.",
    )
    return s1 + s2 + s3 + s4


_VERIFIED_SYS_TOKENS: dict[str, tuple[int, int]] = {
    "106a329c237b9108": (2574, 2578),  # ext_orig
    "082e4fb6f923e28f": (3170, 3174),  # ext_3k
    "b782acbf89f4b6e4": (5378, 5382),  # ext_5k
    "974d59cfbabe215f": (7519, 7523),  # ext_7k
    "696d7186f1cea090": (6367, 6371),  # ext_spec_T6144
    "8de2a8d8345fc6f1": (7398, 7402),  # ext_spec_T7168
    "51828146b0d72738": (8461, 8465),  # ext_spec_T8192
    "cf158f859e645f8f": (1118, 1122),  # rb_orig
    "9cbc9bbb89f75982": (3352, 3356),  # rb_3k
    "aa2b7067cd541b84": (4229, 4233),  # rb_4k
    "a0ffeb9e1450147f": (6257, 6261),  # rb_6k / rb_spec_T6144
    "9fe0201e001896c4": (7387, 7391),  # rb_spec_T7168
    "b091230f73acd05e": (941, 945),  # rs_orig
    "ba2446f26b8e13f7": (3175, 3179),  # rs_3k
    "dec6746257bffd11": (7209, 7213),  # rs_spec_T7168
}


def unify_formation_system(system: str) -> str:
    """Normalize extraction system prompt so papers with and without known `published`
    date share one identical static prefix. `bulk.py` ignores `out.published` whenever
    `ps.published` is already known, so semantics remain 100% unchanged.
    """
    if _PUBLISHED_HELP in system:
        return system
    anchor = _DOMAIN_HELP
    if anchor in system:
        return system.replace(anchor, anchor + _PUBLISHED_HELP, 1)
    return system


def _classify_yiciyuan_exception(
    exc: Exception, openai_mod: Any, httpx_mod: Any
) -> tuple[str, bool, bool]:
    """Extend `_classify_exception` for yiciyuan HTTP-200 SSE concurrency & truncation errors."""
    kind, retryable, hard = _classify_exception(exc, openai_mod, httpx_mod)
    if kind == "stream_api_err":
        body_text = f"{getattr(exc, 'body', '')} {exc}".lower()
        if any(
            kw in body_text
            for kw in (
                "gateway_concurrency_limit",
                "concurrency limit",
                "rate_limit",
                "too many requests",
                "overloaded",
            )
        ):
            return "429", True, True
        if "upstream_stream_truncated" in body_text or "ended before completion" in body_text:
            return "stream_truncated", True, True
    return kind, retryable, hard


class YiciyuanAdaptiveGate(AdaptiveConcurrencyGate):
    """Decentralized multi-student AIMD concurrency gate calibrated for yiciyuan.one's
    ~103–122 shared-account concurrency wall (where overflow triggers `gateway_concurrency_limit`
    zero-output `base2` input charges) with slow-regime stability (no minute-to-minute thrashing).

    Key properties for K uncoordinated students sharing one account:
    - Gentle slow-start (`start=6`, `min=2`, `max=170`): 10+ simultaneous launches start softly
      without cold-start collisions; a lone runner smoothly expands up to 170 during uncongested stretches.
    - Bounded small additive steps (`+2` steady / `+5` sustained green / `+1` yellow) prevent
      multi-client synchronized overshoots while guaranteeing Chiu-Jain fair `1/K` convergence.
    - Regime-aware 429 backoff: on `gateway_concurrency_limit` (`429`), drops immediately
      (`x0.62`), pauses briefly (`4–8s` jittered), and holds growth for ~35s (~2 eval cycles)
      so clients settle calmly without thrashing AND without asymmetric peer starvation; once
      latency clears, smoothly recovers all the way back to 170.
    """

    def __init__(
        self,
        *,
        start_limit: int = 6,
        min_limit: int = 2,
        max_limit: int = 170,
        adaptive: bool = True,
        eval_interval: float = 18.0,
        decrease_cooldown: float = 25.0,
        hold_after_429_s: float = 35.0,
        warn_ttfb_s: float = 12.0,
        crit_ttfb_s: float = 20.0,
        p90_warn_ttfb_s: float = 16.0,
        p90_crit_ttfb_s: float = 25.0,
        clock: Any = time.monotonic,
        rng: random.Random | None = None,
    ) -> None:
        super().__init__(
            start_limit=start_limit,
            min_limit=min_limit,
            max_limit=max_limit,
            adaptive=adaptive,
            eval_interval=eval_interval,
            decrease_cooldown=decrease_cooldown,
            warn_ttfb_s=warn_ttfb_s,
            crit_ttfb_s=crit_ttfb_s,
            p90_warn_ttfb_s=p90_warn_ttfb_s,
            p90_crit_ttfb_s=p90_crit_ttfb_s,
            clock=clock,
            rng=rng,
        )
        self.hold_after_429_s = max(0.0, hold_after_429_s)
        self._hold_growth_until: float = 0.0

    def _apply_decrease(self, now: float, *, severe: bool, reason_429: bool = False) -> bool:
        if not self.adaptive:
            return False
        changed = super()._apply_decrease(now, severe=severe, reason_429=reason_429)
        if reason_429:
            # Brief jittered dispatch pause lets the shared gateway queue drain;
            # then hold upward probing for ~90s so busy stretches don't cause oscillation.
            pause_s = self._rng.uniform(4.0, 8.0)
            self._paused_until = max(self._paused_until, now + pause_s)
            if self.hold_after_429_s > 0:
                self._hold_growth_until = max(
                    self._hold_growth_until,
                    now + self._jittered(self.hold_after_429_s, spread=0.15),
                )
        return changed

    def _evaluate_locked(self, now: float, *, active_slots: int, has_demand: bool) -> None:
        if not self.adaptive or now < self._next_eval_at:
            return
        self._next_eval_at = now + self._jittered(self.eval_interval, spread=0.18)

        zone = self._classify_zone(only_post_decrease=True)
        self.last_zone = zone

        if zone == "red":
            self._apply_decrease(now, severe=False)
            return

        if now < self._hold_growth_until:
            # Calm post-429 hold window: cruise stably at reduced concurrency without thrashing
            return

        if not has_demand or active_slots < max(1, int(self.limit * 0.70)):
            return

        if len(self._outcomes) < 4 or self._ok_since_change < 2:
            return

        if zone == "yellow":
            self._consec_green_ticks = 0
            self._yellow_ticks += 1
            hard_rate, _, _ = self._recent_hard_err_stats(only_post_decrease=True)
            if hard_rate < 0.02 and self.limit < self.max_limit:
                self._ok_since_change = 0
                self.limit = min(self.max_limit, self.limit + 1)
                self.peak_limit = max(self.peak_limit, self.limit)
                self.aimd_increases += 1
                self._cond.notify_all()
            return

        # Green zone: strictly small constant additive step (independent of current limit)
        # so K uncoordinated students converge smoothly to fair 1/K shares without overshoot.
        self._yellow_ticks = 0
        self._consec_green_ticks += 1
        if self.limit >= self.max_limit:
            return

        p50, _ = self.current_ttfb_quantiles()
        ratio = p50 / self.base_ttfb if (self.base_ttfb and p50 > 0) else 1.0
        very_green = p50 > 0 and p50 < self.warn_ttfb_s * 0.80 and ratio < 1.25

        if self.aimd_decreases == 0 and self.limit < self.ssthresh:
            inc = min(10, max(2, int(self.limit * 0.20)))
        elif very_green and self._consec_green_ticks >= 4:
            inc = 5
        else:
            inc = 2
        self._ok_since_change = 0
        self.limit = min(self.max_limit, self.limit + inc)
        self.peak_limit = max(self.peak_limit, self.limit)
        self.aimd_increases += 1
        self._cond.notify_all()


_INHERIT = object()


class ChannelIntegrityError(RuntimeError):
    """Raised when `--strict-channel-guard` detects a broken upstream channel."""


def _parse_usage_fields(usage: Any) -> tuple[int, int | None, int, int]:
    """Return `(prompt_tokens, cached_opt, completion_tokens, reasoning_tokens)`.

    `cached_opt` is `None` when the response omitted cache fields altogether (distinct from `0`).
    """
    det = _extract_usage_details(usage)
    inp = int(usage.prompt_tokens or 0)
    out = int(usage.completion_tokens or 0)
    cached = det["cached_input_tokens"]
    raw_det = getattr(usage, "prompt_tokens_details", None)
    has_cache_field = (
        (isinstance(raw_det, dict) and "cached_tokens" in raw_det)
        or (raw_det is not None and getattr(raw_det, "cached_tokens", None) is not None)
        or getattr(usage, "prompt_cache_hit_tokens", None) is not None
    )
    cached_opt: int | None = cached if has_cache_field else None
    return inp, cached_opt, out, det["reasoning_tokens"]


class YiciyuanBaseClient(AsyncOpenAICompatClient):
    """Cost-minimizing async client implementing tiered static prefixes, lazy auto-healing
    tier warmups, cascaded `base`-on-`base` outlier warmups, independent review reasoning
    effort, and blocking channel integrity protection.
    """

    def __init__(
        self,
        *,
        strategy: Strategy = "spec",
        review_reasoning_effort: str | None | object = _INHERIT,
        warmup_delay_s: float = 2.0,
        idle_rewarm_s: float = 180.0,
        warm_fail_backoff_s: float = 20.0,
        init_warmup_pings: int | None = None,
        tokenizer: LocalV41Tokenizer | None = None,
        cost_telemetry: BaseCostTelemetry,
        unify_published_prompt: bool = True,
        strict_channel_guard: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.strategy: Strategy = strategy
        self.review_reasoning_effort: str | None = (
            self.reasoning_effort
            if review_reasoning_effort is _INHERIT
            else review_reasoning_effort  # type: ignore[assignment]
        )
        self.warmup_delay_s = max(0.0, warmup_delay_s)
        self.idle_rewarm_s = max(30.0, idle_rewarm_s)
        self.warm_fail_backoff_s = max(0.0, warm_fail_backoff_s)
        # Multi-pool startup warmup: `spec` sends 4 staggered max_tokens=1 pings once per tier
        # to heat all disjoint upstream KV-cache pools before formal long-output calls begin.
        self.init_warmup_pings = (
            max(1, init_warmup_pings)
            if init_warmup_pings is not None
            else (4 if strategy == "spec" else 1)
        )
        self.tok = tokenizer if (tokenizer and tokenizer.available) else None
        self.cost_tel = cost_telemetry
        self.unify_published_prompt = unify_published_prompt
        self.strict_channel_guard = strict_channel_guard

        self._tier_cache: dict[tuple[str, str, str], list[PrefixTier]] = {}
        self._tier_states: dict[str, TierState] = {}
        self._blocked_tiers: set[str] = set()
        self._channel_aborted_reason: str | None = None
        self._consec_zero_reasoning: int = 0
        self.used_prompt_hashes: dict[str, str] = {}
        self._online_ratio_scale: float = 1.0  # Self-calibrates if no exact tokenizer

    @property
    def abort_reason(self) -> str | None:
        return self._channel_aborted_reason

    def _effort_for_stage(self, stage: str) -> str | None:
        return self.review_reasoning_effort if stage == "evaluation" else self.reasoning_effort

    def _measure_sys_tokens(self, sys_text: str, effort: str | None) -> tuple[int, int]:
        """Return `(sys_prefix_lcp, sys_plus_overhead_tokens)`."""
        if self.tok is not None:
            a = self.tok.encode_ids(
                [{"role": "system", "content": sys_text}, {"role": "user", "content": "alpha_1"}],
                effort=effort,
            )
            b_ids = self.tok.encode_ids(
                [{"role": "system", "content": sys_text}, {"role": "user", "content": "beta_2"}],
                effort=effort,
            )
            lcp_val = common_prefix_len(a, b_ids)
            return lcp_val, lcp_val + 4
        # Exact verified lookup for built-in AgentExp Chinese tiers (zero external deps!)
        h = hashlib.sha256(sys_text.encode()).hexdigest()[:16]
        if h in _VERIFIED_SYS_TOKENS:
            lcp_v, sys_t = _VERIFIED_SYS_TOKENS[h]
            if not effort:
                return max(0, lcp_v - 25), max(0, sys_t - 25)
            return lcp_v, sys_t
        est_upper = estimate_text_tokens(sys_text) + (36 if effort else 10)
        return max(0, int(est_upper * 0.84)), est_upper

    def _measure_full_tokens(self, sys_text: str, user_text: str, effort: str | None) -> int:
        if self.tok is not None:
            return len(
                self.tok.encode_ids(
                    [{"role": "system", "content": sys_text}, {"role": "user", "content": user_text}],
                    effort=effort,
                )
            )
        h = hashlib.sha256(sys_text.encode()).hexdigest()[:16]
        if h in _VERIFIED_SYS_TOKENS:
            _, sys_t = _VERIFIED_SYS_TOKENS[h]
            if not effort:
                sys_t = max(0, sys_t - 25)
            return sys_t + int(estimate_text_tokens(user_text) * self._online_ratio_scale)
        raw_est = estimate_messages_tokens(sys_text, user_text, thinking=bool(effort))
        return int(raw_est * self._online_ratio_scale)

    def _measure_full_tokens_lower_bound(
        self, sys_text: str, user_text: str, effort: str | None
    ) -> int:
        """Conservative lower-bound token count for `min_base_input` floor safety.

        With exact V4.1 tokenizer returns exact token count. Under zero-dep fallback (`tok is None`),
        `estimate_text_tokens` intentionally overestimates (~1.05x–2.2x on long-word academic English),
        so we use script-aware `estimate_text_tokens_lower_bound` (without `+96` or upward
        `_online_ratio_scale`) so short prompts safely promote to `T7168` rather than dipping below
        `7,000` into `base2_short_input`.
        """
        if self.tok is not None:
            return self._measure_full_tokens(sys_text, user_text, effort)
        h = hashlib.sha256(sys_text.encode()).hexdigest()[:16]
        if h in _VERIFIED_SYS_TOKENS:
            sys_lb, _ = _VERIFIED_SYS_TOKENS[h]
            if not effort:
                sys_lb = max(0, sys_lb - 25)
        else:
            sys_lb = estimate_text_tokens_lower_bound(sys_text)
        return sys_lb + estimate_text_tokens_lower_bound(user_text)

    def _build_tiers(self, base_sys: str, stage: str, effort: str | None) -> list[PrefixTier]:
        digest = hashlib.sha256(base_sys.encode()).hexdigest()[:12]
        cache_key = (stage, effort or "none", digest)
        if cache_key in self._tier_cache:
            return self._tier_cache[cache_key]

        is_batch_review = stage == "evaluation" and "<items>" in base_sys
        tiers: list[PrefixTier] = []

        if self.strategy == "spec":
            # Default v2.0.0 strategy: zero-example strict anti-hallucination / RUBRIC=3 nested tiers
            # satisfying BOTH `input >= 7,000` AND `cached >= 5,000` across multi-pool load balancing.
            if stage == "formation":
                s6 = base_sys + _EXT_SEC_CHECKLIST + _EXT_SPEC_T6144
                l6, t6 = self._measure_sys_tokens(s6, effort)
                s7 = s6 + _EXT_SPEC_T7168_EXT
                l7, t7 = self._measure_sys_tokens(s7, effort)
                s8 = s7 + _EXT_SPEC_T8192_EXT
                l8, t8 = self._measure_sys_tokens(s8, effort)
                tiers = [
                    PrefixTier(target_1024=(l6 // 1024) * 1024, system_text=s6, sys_tokens=t6),
                    PrefixTier(target_1024=(l7 // 1024) * 1024, system_text=s7, sys_tokens=t7),
                    PrefixTier(target_1024=(l8 // 1024) * 1024, system_text=s8, sys_tokens=t8),
                ]
            elif is_batch_review:
                r6 = base_sys + _REV_SEC_CAL_1 + _REV_SEC_CAL_2 + _REV_SEC_CAL_3
                l6, t6 = self._measure_sys_tokens(r6, effort)
                r7 = r6 + _REV_SEC_CAL_4
                l7, t7 = self._measure_sys_tokens(r7, effort)
                tiers = [
                    PrefixTier(target_1024=(l6 // 1024) * 1024, system_text=r6, sys_tokens=t6),
                    PrefixTier(target_1024=(l7 // 1024) * 1024, system_text=r7, sys_tokens=t7),
                ]
            else:
                # Direct standalone `_ReviewOut` fallback (only used if caller bypasses batch-unified
                # single review): sanitize batch-only `<items>`/`"reviews"`/`U1..Uk` cues!
                cal_single = _single_review_calibration(
                    _REV_SEC_CAL_1, _REV_SEC_CAL_2, _REV_SEC_CAL_3, _REV_SEC_CAL_4
                )
                r7 = base_sys + cal_single
                l7, t7 = self._measure_sys_tokens(r7, effort)
                tiers = [PrefixTier(target_1024=(l7 // 1024) * 1024, system_text=r7, sys_tokens=t7)]
        elif self.strategy == "warmup":
            lcp_v, sys_t = self._measure_sys_tokens(base_sys, effort)
            tiers = [PrefixTier(target_1024=(lcp_v // 1024) * 1024, system_text=base_sys, sys_tokens=sys_t)]
        elif self.strategy == "cascade":
            if stage == "formation":
                cand = base_sys + _EXT_SEC_CHECKLIST
            else:
                cand = base_sys + _REV_SEC_CAL_1
            lcp_v, sys_t = self._measure_sys_tokens(cand, effort)
            tiers = [PrefixTier(target_1024=(lcp_v // 1024) * 1024, system_text=cand, sys_tokens=sys_t)]
        else:
            # `static` strategy: 2 permanently hot, clean complete-section tiers per stage!
            if stage == "formation":
                # Tier 5120: base + checklist + examples 1..5
                s5 = base_sys + _EXT_SEC_CHECKLIST + _EXT_SEC_EXAMPLES_A
                l5, t5 = self._measure_sys_tokens(s5, effort)
                # Tier 7168: s5 + examples 6..11
                s7 = s5 + _EXT_SEC_EXAMPLES_B
                l7, t7 = self._measure_sys_tokens(s7, effort)
                tiers = [
                    PrefixTier(target_1024=(l5 // 1024) * 1024, system_text=s5, sys_tokens=t5),
                    PrefixTier(target_1024=(l7 // 1024) * 1024, system_text=s7, sys_tokens=t7),
                ]
            elif is_batch_review:
                # Tier 4096: base + cal 1 + cal 2
                r4 = base_sys + _REV_SEC_CAL_1 + _REV_SEC_CAL_2
                l4, t4 = self._measure_sys_tokens(r4, effort)
                # Tier 6144: r4 + cal 3
                r6 = r4 + _REV_SEC_CAL_3
                l6, t6 = self._measure_sys_tokens(r6, effort)
                tiers = [
                    PrefixTier(target_1024=(l4 // 1024) * 1024, system_text=r4, sys_tokens=t4),
                    PrefixTier(target_1024=(l6 // 1024) * 1024, system_text=r6, sys_tokens=t6),
                ]
            else:
                # Single-unit review fallback: 1 tier (~3072)
                rs = base_sys + _REV_SEC_CAL_1
                lr, tr = self._measure_sys_tokens(rs, effort)
                tiers = [PrefixTier(target_1024=(lr // 1024) * 1024, system_text=rs, sys_tokens=tr)]

        # Ensure ascending order by target_1024
        tiers.sort(key=lambda t: t.target_1024)
        self._tier_cache[cache_key] = tiers
        summary = ", ".join(
            f"T{t.target_1024}(sys≈{t.sys_tokens},0warm_U<={t.max_user_tokens_zero_warm})"
            for t in tiers
        )
        note(f"[cache-plan] stage={stage} effort={effort or 'none'} strategy={self.strategy} -> {summary}")
        return tiers

    def _slice_user_for_prefix(
        self, sys_text: str, full_user: str, target_common: int, effort: str | None
    ) -> str | None:
        """Truncate only the tail of `full_user` so `L >= target_common` and `X < Y`."""
        if self.tok is not None:
            full_ids = self.tok.encode_ids(
                [{"role": "system", "content": sys_text}, {"role": "user", "content": full_user}],
                effort=effort,
            )
            if target_common >= len(full_ids) - 4:
                return None
            offsets = self.tok.text_offsets(full_user)
            if len(offsets) < 2:
                return None
            lo, hi = 1, len(offsets) - 1
            best_u: str | None = None
            while lo <= hi:
                mid = (lo + hi) // 2
                cand_u = full_user[: offsets[mid]]
                x_ids = self.tok.encode_ids(
                    [{"role": "system", "content": sys_text}, {"role": "user", "content": cand_u}],
                    effort=effort,
                )
                if common_prefix_len(x_ids, full_ids) >= target_common and len(x_ids) < len(full_ids):
                    best_u = cand_u
                    hi = mid - 1
                else:
                    lo = mid + 1
            return best_u
        # Zero-dependency fallback: use verified sys token count when known + conservative +16% margin
        h = hashlib.sha256(sys_text.encode()).hexdigest()[:16]
        if h in _VERIFIED_SYS_TOKENS:
            _, sys_est = _VERIFIED_SYS_TOKENS[h]
            if not effort:
                sys_est = max(0, sys_est - 25)
        else:
            sys_est = estimate_text_tokens(sys_text) + (36 if effort else 10)
        usr_est = max(1, int((estimate_text_tokens(full_user) - 96) * self._online_ratio_scale))
        need_usr = target_common - sys_est + 128
        if need_usr <= 0:
            return full_user[:64]
        frac = min(0.94, (need_usr / usr_est) * 1.16)
        if frac >= 0.93:
            return None
        cut = max(32, int(len(full_user) * frac))
        return full_user[:cut]

    def _extra_body_for(self, effort: str | None) -> dict[str, Any]:
        eb: dict[str, Any] = {}
        if effort:
            eb["reasoning_effort"] = effort
            if self.model.rsplit("/", 1)[-1].lower().startswith("deepseek-"):
                eb["thinking"] = {"type": "enabled"}
        return eb

    async def _send_warmup(
        self,
        sys_text: str,
        user_text: str,
        *,
        effort: str | None,
        bucket: str,
    ) -> tuple[int | None, int | None]:
        """Send a tiny `max_tokens=1` warmup request (outside formal JSON/parsing)."""
        messages = [
            {"role": "system", "content": sys_text},
            {"role": "user", "content": user_text},
        ]
        extra_body = self._extra_body_for(effort)
        for attempt in range(3):
            dispatched_at = await self.gate.acquire()
            t0 = time.perf_counter()
            usage_box: dict[str, Any] = {"usage": None}
            try:
                async def _consume() -> Any:
                    st = await self._client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                        max_tokens=1,
                        stream=True,
                        stream_options={"include_usage": True},
                        extra_body=extra_body or None,
                    )
                    async with st:
                        async for ch in st:
                            if getattr(ch, "usage", None) is not None:
                                usage_box["usage"] = ch.usage
                    return usage_box["usage"]

                usage = await asyncio.wait_for(_consume(), timeout=45.0)
            except Exception as exc:
                await self.gate.release()
                kind, retryable, hard = _classify_yiciyuan_exception(exc, self._openai, self._httpx)
                if usage_box["usage"] is not None:
                    inp, cached_opt, out, rtok = _parse_usage_fields(usage_box["usage"])
                    self.cost_tel.record_call(
                        bucket, inp=inp, cached=cached_opt, out=out, reasoning=rtok, failed=True
                    )
                else:
                    self.cost_tel.record_call(
                        bucket, inp=0, cached=None, out=0, reasoning=0, failed=True
                    )
                if retryable:
                    await self.gate.record_error(
                        dispatched_at, "429" if kind == "429" else f"warm_{kind}", hard=hard
                    )
                if not retryable or attempt == 2:
                    safe_err = _safe_exc_summary(
                        exc,
                        kind,
                        openai_mod=self._openai,
                        extra_secrets=(self._api_key_secret,),
                        max_len=100,
                    )
                    note(f"[warmup-err] bucket={bucket} {safe_err}")
                    return None, None
                await asyncio.sleep(1.0 * (attempt + 1))
                continue
            else:
                await self.gate.release()
                dt = time.perf_counter() - t0
                await self.gate.record_ok(dispatched_at, dt)

            if usage is not None:
                inp, cached_opt, out, rtok = _parse_usage_fields(usage)
                self.cost_tel.record_call(
                    bucket,
                    inp=inp,
                    cached=cached_opt,
                    out=out,
                    reasoning=rtok,
                )
                return inp, cached_opt

            # Usage missing despite HTTP 200 completion: record explicitly and do NOT silently retry unlogged
            self.cost_tel.record_call(bucket, inp=0, cached=None, out=0, reasoning=0, failed=True)
            note(f"[warmup-warn] bucket={bucket} missing usage (attempt {attempt + 1}/3)")
            if attempt == 2:
                return None, None
            await asyncio.sleep(1.0 * (attempt + 1))
        return None, None

    def _select_tier(
        self, tiers: list[PrefixTier], prompt: str, effort: str | None
    ) -> tuple[PrefixTier, int, bool]:
        """Pick the smallest tier satisfying upstream KV-cache lookup (`2 * target_1024 >= Y`)
        and, under `spec`, the dual billing threshold (`Y >= min_base_input + 64` and `target >= min_base_cached`).

        Non-top tiers reserve a `-64` token upper-bound safety margin (`yc <= 2 * target_1024 - 64`)
        so boundary prompts near `2*T` safely promote to the next tier; the top tier still allows up
        to `2 * target_1024`. Under `tok is None`, the lower bound uses `_measure_full_tokens_lower_bound`.

        Returns `(chosen_tier, y_tokens, meets_zero_warm_base)`.
        """
        min_in_safe = (
            self.cost_tel.pricing.min_base_input + 64 if self.strategy == "spec" else 0
        )
        min_cache = (
            self.cost_tel.pricing.min_base_cached if self.strategy == "spec" else 0
        )
        last_idx = len(tiers) - 1
        for idx, cand in enumerate(tiers):
            yc = self._measure_full_tokens(cand.system_text, prompt, effort)
            yc_lb = self._measure_full_tokens_lower_bound(cand.system_text, prompt, effort)
            upper_limit = (2 * cand.target_1024) if idx == last_idx else (2 * cand.target_1024 - 64)
            if cand.target_1024 >= min_cache and yc_lb >= min_in_safe and yc <= upper_limit:
                return cand, yc, True
        for idx, cand in enumerate(tiers):
            yc = self._measure_full_tokens(cand.system_text, prompt, effort)
            yc_lb = self._measure_full_tokens_lower_bound(cand.system_text, prompt, effort)
            upper_limit = (2 * cand.target_1024) if idx == last_idx else (2 * cand.target_1024 - 64)
            if yc <= upper_limit:
                return cand, yc, (cand.target_1024 >= min_cache and yc_lb >= min_in_safe)
        chosen = tiers[-1]
        return chosen, self._measure_full_tokens(chosen.system_text, prompt, effort), False

    async def _ensure_tier_warm(self, tier_key: str, tier: PrefixTier, effort: str | None) -> None:
        if tier_key in self._blocked_tiers:
            raise ChannelIntegrityError(f"Tier {tier_key} blocked due to prior channel anomaly")
        if tier.target_1024 < 1024:
            return
        miss_threshold = 3 if self.strategy == "spec" else 1
        state = self._tier_states.setdefault(tier_key, TierState())
        now = time.monotonic()
        if now < state.failed_backoff_until:
            return
        needs_warm = (
            not state.warm
            or (now - state.last_hit_monotonic) > self.idle_rewarm_s
            or state.consecutive_misses >= miss_threshold
        )
        if not needs_warm:
            return
        async with state.lock:
            if tier_key in self._blocked_tiers:
                raise ChannelIntegrityError(f"Tier {tier_key} blocked due to prior channel anomaly")
            now = time.monotonic()
            if now < state.failed_backoff_until:
                return
            needs_warm = (
                not state.warm
                or (now - state.last_hit_monotonic) > self.idle_rewarm_s
                or state.consecutive_misses >= miss_threshold
            )
            if not needs_warm:
                return
            n_pings = self.init_warmup_pings if not state.warm else min(2, self.init_warmup_pings)

            async def _ping(idx: int) -> tuple[int | None, int | None]:
                if idx > 0 and self.warmup_delay_s > 0:
                    await asyncio.sleep(min(0.25, self.warmup_delay_s) * idx)
                return await self._send_warmup(
                    tier.system_text, f"init-{idx}" if n_pings > 1 else "init", effort=effort, bucket="init_warmup"
                )

            results = await asyncio.gather(*[_ping(i) for i in range(n_pings)])
            valid_inps: list[tuple[int, int | None]] = []
            for inp, cached in results:
                if inp is None:
                    continue
                if inp < tier.sys_tokens * 0.80:
                    msg = (
                        f"[CRITICAL CHANNEL ALERT] Warmup prompt_tokens={inp} << expected "
                        f"{tier.sys_tokens} for {tier_key}! Upstream likely dropped `system` prompt!"
                    )
                    note(msg)
                    self.cost_tel.channel_anomalies.append(
                        {"kind": "system_dropped_warmup", "tier": tier_key, "got": inp, "expected": tier.sys_tokens}
                    )
                    if self.strict_channel_guard:
                        self._blocked_tiers.add(tier_key)
                        self._channel_aborted_reason = msg
                        raise ChannelIntegrityError(msg)
                    return
                valid_inps.append((inp, cached))
            if valid_inps:
                if self.warmup_delay_s > 0:
                    await asyncio.sleep(self.warmup_delay_s)
                state.warm = True
                state.last_hit_monotonic = time.monotonic()
                state.consecutive_misses = 0
                state.failed_backoff_until = 0.0
                best_inp, best_cached = max(valid_inps, key=lambda x: x[1] or 0)
                note(
                    f"[tier-warm] {tier_key} ready (pings={len(valid_inps)}/{n_pings}, "
                    f"in={best_inp}, max_cached={best_cached}, target_1024={tier.target_1024})"
                )
            else:
                # All pings failed: set cooldown backoff so queued waiters don't stampede serial rewarms
                state.consecutive_misses = 0
                if self.warm_fail_backoff_s > 0:
                    state.failed_backoff_until = time.monotonic() + self.warm_fail_backoff_s
                    note(
                        f"[tier-warm-backoff] {tier_key} all {n_pings} warmup ping(s) failed; "
                        f"skipping rewarm for {self.warm_fail_backoff_s:.0f}s"
                    )

    async def _complete_with_retries(
        self, prompt: str, system: str, *, stage: str
    ) -> tuple[str | None, Cost, str | None]:
        if self._channel_aborted_reason is not None:
            return None, Cost(), f"channel_aborted: {self._channel_aborted_reason}"

        effort = self._effort_for_stage(stage)
        eff_base_sys = (
            unify_formation_system(system)
            if (stage == "formation" and self.unify_published_prompt and self.strategy != "warmup")
            else system
        )
        tiers = self._build_tiers(eff_base_sys, stage, effort)

        # Pick smallest tier satisfying dual base gate (`Y >= 7064` & `2*L >= Y` & `L >= 5000`)
        chosen_tier, y_tokens, _ = self._select_tier(tiers, prompt, effort)

        sys_sig = hashlib.sha256(chosen_tier.system_text.encode()).hexdigest()[:12]
        tier_key = f"{stage}:{effort or 'none'}:T{chosen_tier.target_1024}:{sys_sig}"
        self.used_prompt_hashes[tier_key] = sys_sig

        # 1) Shared-tier strategies (`spec`/`static`/`cascade`): keep shared tier warm across all pools.
        #    Skip 4-ping init warmup on standalone non-batch `_ReviewOut` calls (cost > single review!).
        is_standalone_single_review = stage == "evaluation" and "<items>" not in eff_base_sys
        if (
            self.strategy in ("spec", "static", "cascade")
            and chosen_tier.target_1024 >= 1024
            and not (self.strategy == "spec" and is_standalone_single_review)
        ):
            try:
                await self._ensure_tier_warm(tier_key, chosen_tier, effort)
            except ChannelIntegrityError as exc:
                self.telemetry.hard_failed_calls += 1
                return None, Cost(), f"channel_aborted: {exc}"

        # 2) Per-window prefix warmup:
        #    - `warmup`: updated for 2026-12-14 dual gate (skip futile warmup if Y < min_base_input;
        #      floor P >= ceil_1024(min_base_cached))
        #    - `spec`/`static`/`cascade`: only ultra-rare fallback when Y exceeds `2 * chosen_tier.target_1024`
        p_min_cfg = max(1024, ((self.cost_tel.pricing.min_base_cached + 1023) // 1024) * 1024)
        if self.strategy == "warmup":
            if y_tokens >= self.cost_tel.pricing.min_base_input:
                p_target = max(p_min_cfg, 1024 * ((y_tokens + 2047) // 2048))
                if p_target < y_tokens - 4:
                    sliced_u = self._slice_user_for_prefix(
                        chosen_tier.system_text, prompt, p_target, effort
                    )
                    if sliced_u is not None:
                        await self._send_warmup(
                            chosen_tier.system_text,
                            sliced_u,
                            effort=effort,
                            bucket="cascade_warmup",
                        )
                        if self.warmup_delay_s > 0:
                            await asyncio.sleep(self.warmup_delay_s)
        elif y_tokens > 2 * chosen_tier.target_1024:
            p_target = max(p_min_cfg, 1024 * ((y_tokens + 2047) // 2048))
            if p_target >= 1024 and p_target < y_tokens - 32:
                sliced_u = self._slice_user_for_prefix(
                    chosen_tier.system_text, prompt, p_target, effort
                )
                if sliced_u is not None:
                    await self._send_warmup(
                        chosen_tier.system_text,
                        sliced_u,
                        effort=effort,
                        bucket="cascade_warmup",
                    )
                    if self.warmup_delay_s > 0:
                        await asyncio.sleep(self.warmup_delay_s)

        # 3) Execute formal request with stage-specific reasoning effort & channel guard
        messages = [
            {"role": "system", "content": chosen_tier.system_text},
            {"role": "user", "content": prompt},
        ]
        extra_body = self._extra_body_for(effort)
        acc_cost = Cost()
        last_err = ""
        tier_state = self._tier_states.setdefault(tier_key, TierState())

        for attempt in range(self.max_retries + 1):
            if self._channel_aborted_reason is not None:
                self.telemetry.hard_failed_calls += 1
                return None, acc_cost, f"channel_aborted: {self._channel_aborted_reason}"

            dispatched_at = await self.gate.acquire()
            self.telemetry.attempts_total += 1
            t0 = time.perf_counter()
            ttfb_s: float | None = None
            usage_box: dict[str, Any] = {"usage": None}
            try:
                async def _consume(start_t: float = t0) -> tuple[str, Any, float | None, str | None]:
                    stream_parts: list[str] = []
                    first_event_t: float | None = None
                    finish_r: str | None = None
                    st = await self._client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                        max_tokens=self.max_tokens,
                        stream=True,
                        stream_options={"include_usage": True},
                        extra_body=extra_body or None,
                    )
                    async with st:
                        async for ch in st:
                            if ch.choices and ch.choices[0].delta:
                                delta = ch.choices[0].delta
                                r_chunk = getattr(delta, "reasoning_content", None) or (
                                    getattr(delta, "model_extra", None) or {}
                                ).get("reasoning_content")
                                c_chunk = delta.content
                                if (r_chunk or c_chunk) and first_event_t is None:
                                    first_event_t = time.perf_counter() - start_t
                                if c_chunk:
                                    stream_parts.append(c_chunk)
                            if ch.choices and ch.choices[0].finish_reason:
                                finish_r = ch.choices[0].finish_reason
                            if getattr(ch, "usage", None) is not None:
                                usage_box["usage"] = ch.usage
                    return "".join(stream_parts), usage_box["usage"], first_event_t, finish_r

                content, usage, ttfb_s, finish_reason = await asyncio.wait_for(
                    _consume(), timeout=max(self.read_timeout + 120.0, 340.0)
                )
                dt = time.perf_counter() - t0
                if ttfb_s is None:
                    ttfb_s = dt
            except Exception as exc:
                dt = time.perf_counter() - t0
                await self.gate.release()
                kind, retryable, hard = _classify_yiciyuan_exception(exc, self._openai, self._httpx)
                prev = self.telemetry.error_kinds[kind]
                self.telemetry.error_kinds[kind] = prev + 1
                safe_err = _safe_exc_summary(
                    exc,
                    kind,
                    openai_mod=self._openai,
                    extra_secrets=(self._api_key_secret,),
                    max_len=180,
                )
                if self._log_error_samples and prev < 5:
                    note(f"[ERR SAMPLE {kind} @{dt:.1f}s] {type(exc).__name__}: {safe_err}")
                # Always log failed attempt into cost telemetry (preserving any salvaged usage)
                if usage_box["usage"] is not None:
                    inp, cached_opt, out, rtok = _parse_usage_fields(usage_box["usage"])
                    err_cost = Cost(
                        llm_calls=1,
                        input_tokens=inp,
                        cached_input_tokens=cached_opt or 0,
                        output_tokens=out,
                        reasoning_tokens=rtok,
                        llm_seconds=dt,
                        seconds=dt,
                    )
                    self.cost_tel.record_call(
                        stage, inp=inp, cached=cached_opt, out=out, reasoning=rtok, failed=True
                    )
                else:
                    err_cost = Cost(llm_calls=1, unmetered_calls=1, llm_seconds=dt, seconds=dt)
                    self.cost_tel.record_call(
                        stage, inp=0, cached=None, out=0, reasoning=0, failed=True
                    )
                acc_cost = acc_cost + err_cost
                self.telemetry.add_cost(stage, err_cost)
                self.telemetry.call_events.append(
                    (time.perf_counter() - self.telemetry.started_monotonic, stage, False, 0, dt)
                )
                last_err = safe_err
                if retryable:
                    await self.gate.record_error(dispatched_at, kind, hard=hard)
                if not retryable or attempt == self.max_retries:
                    self.telemetry.hard_failed_calls += 1
                    return None, acc_cost, last_err
                backoff = min(45.0, 1.5 * (2**attempt)) * random.uniform(0.5, 1.0)
                await asyncio.sleep(backoff)
                continue
            else:
                await self.gate.release()

            system_dropped = False
            if usage is not None:
                inp, cached_opt, out, reasoning = _parse_usage_fields(usage)
                cached = cached_opt or 0

                # Channel integrity checks against BOTH system floor AND full expected y_tokens
                sys_drop_vs_full = (
                    (y_tokens - inp > chosen_tier.sys_tokens * 0.60)
                    if self.tok is not None
                    else (inp < y_tokens * 0.62)
                )
                if inp > 0 and (inp < chosen_tier.sys_tokens * 0.85 or sys_drop_vs_full):
                    system_dropped = True
                    msg = (
                        f"[CRITICAL CHANNEL ALERT] stage={stage} prompt_tokens={inp} << expected "
                        f"full={y_tokens} (sys={chosen_tier.sys_tokens})! Upstream likely dropped `system`!"
                    )
                    note(msg)
                    self.cost_tel.channel_anomalies.append(
                        {
                            "kind": "system_dropped",
                            "stage": stage,
                            "got": inp,
                            "expected_sys": chosen_tier.sys_tokens,
                            "expected_full": y_tokens,
                        }
                    )
                    if self.strict_channel_guard:
                        self._blocked_tiers.add(tier_key)
                        self._channel_aborted_reason = msg

                if cached_opt is None and inp > 0:
                    self.cost_tel.channel_anomalies.append(
                        {"kind": "missing_cached_tokens_field", "stage": stage, "in": inp}
                    )
                if effort and out > 200 and reasoning == 0:
                    self._consec_zero_reasoning += 1
                    self.cost_tel.channel_anomalies.append(
                        {"kind": "zero_reasoning_tokens", "stage": stage, "in": inp, "out": out}
                    )
                    if self.strict_channel_guard and self._consec_zero_reasoning >= 3:
                        msg = (
                            f"[CRITICAL CHANNEL ALERT] {self._consec_zero_reasoning} consecutive calls "
                            f"with effort={effort!r} returned reasoning_tokens=0! Thinking likely stripped!"
                        )
                        note(msg)
                        self._channel_aborted_reason = msg
                elif reasoning > 0:
                    self._consec_zero_reasoning = 0

                # Update tier cache liveness state (only if channel not compromised)
                if not system_dropped:
                    if self.cost_tel.pricing.is_base_tier(inp, cached_opt) or (
                        self.strategy != "spec" and cached_opt and cached_opt > 0
                    ):
                        tier_state.warm = True
                        tier_state.last_hit_monotonic = time.monotonic()
                        tier_state.consecutive_misses = 0
                    elif (
                        cached_opt is not None
                        and (
                            cached_opt == 0
                            or (
                                self.strategy == "spec"
                                and cached_opt < self.cost_tel.pricing.min_base_cached
                            )
                        )
                    ) and y_tokens <= 2 * chosen_tier.target_1024:
                        tier_state.consecutive_misses += 1

                call_cost = Cost(
                    llm_calls=1,
                    input_tokens=inp,
                    cached_input_tokens=cached,
                    output_tokens=out,
                    reasoning_tokens=reasoning,
                    llm_seconds=dt,
                    seconds=dt,
                )
                self.cost_tel.record_call(
                    stage,
                    inp=inp,
                    cached=cached_opt,
                    out=out,
                    reasoning=reasoning,
                    failed=system_dropped,
                )
                # Gentle online calibration when no exact tokenizer is present
                if self.tok is None and inp > 0 and not system_dropped:
                    raw_est = estimate_messages_tokens(
                        chosen_tier.system_text, prompt, thinking=bool(effort)
                    )
                    if raw_est > 0:
                        obs_ratio = inp / raw_est
                        if obs_ratio * 1.06 > self._online_ratio_scale:
                            self._online_ratio_scale = min(1.35, obs_ratio * 1.06)
            else:
                call_cost = Cost(llm_calls=1, unmetered_calls=1, llm_seconds=dt, seconds=dt)
                self.cost_tel.record_call(stage, inp=0, cached=None, out=0, reasoning=0)

            acc_cost = acc_cost + call_cost
            self.telemetry.add_cost(stage, call_cost)

            if system_dropped and self.strict_channel_guard:
                self.telemetry.hard_failed_calls += 1
                return None, acc_cost, f"channel_aborted: {self._channel_aborted_reason}"

            if not content or not content.strip():
                self.telemetry.error_kinds["empty_content"] += 1
                self.telemetry.call_events.append(
                    (time.perf_counter() - self.telemetry.started_monotonic, stage, False, 0, dt)
                )
                await self.gate.record_error(dispatched_at, "empty_content", hard=False)
                last_err = f"empty_content (finish={finish_reason})"
                if attempt == self.max_retries:
                    self.telemetry.hard_failed_calls += 1
                    return None, acc_cost, last_err
                backoff = min(30.0, 1.5 * (2**attempt)) * random.uniform(0.5, 1.0)
                await asyncio.sleep(backoff)
                continue

            self.telemetry.attempts_ok += 1
            self.telemetry.ttfbs.append(ttfb_s)
            self.telemetry.call_events.append(
                (
                    time.perf_counter() - self.telemetry.started_monotonic,
                    stage,
                    True,
                    call_cost.output_tokens,
                    dt,
                )
            )
            if stage == "formation":
                self.telemetry.latencies_extract.append(dt)
            else:
                self.telemetry.latencies_review.append(dt)
            await self.gate.record_ok(dispatched_at, ttfb_s)
            return content, acc_cost, None

        return None, acc_cost, last_err


# ================================================================================================
# CLI Entrypoint
# ================================================================================================


def _load_yiciyuan_dotenv() -> None:
    """Load only `YICIYUAN_*` keys from `.env` (cwd or repo root) without overriding exported env."""
    repo_root = Path(__file__).resolve().parent.parent
    candidates = [Path.cwd() / ".env"]
    if repo_root != Path.cwd():
        candidates.append(repo_root / ".env")
    for env_path in candidates:
        if not env_path.is_file():
            continue
        for raw_line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            if k.startswith("export "):
                k = k[7:].strip()
            if not k.startswith("YICIYUAN_"):
                continue
            v = v.strip().strip('"').strip("'")
            if k and v and k not in os.environ:
                os.environ[k] = v


def _resolve_tokenizer(args: argparse.Namespace) -> LocalV41Tokenizer | None:
    tok_src = args.tokenizer_dir
    if tok_src is None:
        env_dir = os.environ.get("YICIYUAN_TOKENIZER_DIR", "").strip()
        if env_dir:
            tok_src = Path(env_dir)
        elif _BUNDLED_V41_TOKENIZER.is_file():
            tok_src = _BUNDLED_V41_TOKENIZER
    tok = LocalV41Tokenizer(tok_src) if tok_src else None
    if args.require_exact_tokenizer and not (tok and tok.available):
        raise SystemExit(
            f"已启用 --require-exact-tokenizer，但无法加载本地 DeepSeek-V4.1 分词器（source={tok_src}）。"
            "请确认已安装 `tokenizers`（如 `uv sync --extra yiciyuan` 或 `pip install tokenizers`），"
            "且存在 assets/deepseek_v41_tokenizer/verified.json（或通过 --tokenizer-dir 指定）。"
        )
    return tok


def _resolve_efforts(args: argparse.Namespace) -> tuple[str | None, str | None]:
    ext_effort = None if args.reasoning_effort == "none" else args.reasoning_effort
    if args.review_reasoning_effort is None:
        rev_effort = ext_effort
    elif args.review_reasoning_effort == "none":
        rev_effort = None
    else:
        rev_effort = args.review_reasoning_effort
    return ext_effort, rev_effort


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("source", type=Path, help="论文目录、单个文件或清单（与 bulk-read 相同）")
    p.add_argument("--out", type=Path, required=True, help="断点检查点输出目录（同一目录可续跑）")
    p.add_argument("--check", action="store_true", help="离线检查前缀分档与逐窗 Token 分布（不发网络请求）")
    p.add_argument("--url", default=os.environ.get("YICIYUAN_BASE_URL", DEFAULT_URL), help=f"OpenAI 兼容接口地址（默认 {DEFAULT_URL}）")
    p.add_argument("--model", default=os.environ.get("YICIYUAN_MODEL", DEFAULT_MODEL), help=f"模型名（默认 {DEFAULT_MODEL}）")
    p.add_argument(
        "--api-key-env",
        default="YICIYUAN_API_KEY",
        help="读取 API Key 的环境变量名（默认仅读 YICIYUAN_API_KEY，不隐式回退其他服务密钥）",
    )
    p.add_argument(
        "--strategy",
        choices=["spec", "warmup", "static", "cascade"],
        default="spec",
        help="缓存命中策略：spec=默认v2零范例反幻觉共享三档(T6144/T7168/T8192，穿透多池+满足>=7000/>=5000双门槛且0逐窗预热)，warmup=原提示逐窗预热(>=5120)，static=旧版带示例静态分档，cascade=级联预热",
    )
    p.add_argument("--reasoning-effort", choices=["high", "low", "none"], default="high", help="抽取思考强度（默认 high）")
    p.add_argument(
        "--review-reasoning-effort",
        choices=["high", "low", "none"],
        default="low",
        help="评审思考强度（默认 low：较 high 省 ~27%% 评审费且提速 1.36x、同批 MAE 0.236 零偏移；可选 high/none）",
    )
    p.add_argument("--max-tokens", type=int, default=24576, help="正式请求最大输出 Token（默认 24576，避免 16384 截断重跑）")
    p.add_argument("--warmup-delay-s", type=float, default=2.0, help="预热完成后等待秒数（默认 2.0s）")
    p.add_argument("--idle-rewarm-s", type=float, default=180.0, help="分档空闲超过该秒数自动重热（默认 180s）")
    p.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=None,
        help="可选自定义 DeepSeek-V4.1 分词器路径（缺省自动加载随包内置的 assets/deepseek_v41_tokenizer/verified.json）",
    )
    p.add_argument(
        "--require-exact-tokenizer",
        action="store_true",
        help="严格模式：若无法加载本地精确分词器则立即报错退出，禁止静默降级估算",
    )
    p.add_argument(
        "--strict-channel-guard",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="渠道异常阻断保护（默认开启）：检测到上游静默丢弃 system 或连续丢失思考时立即阻断后续发送",
    )
    p.add_argument("--ext", action="append", help="目录扩展名筛选，如 --ext .md")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--limit", type=int)
    p.add_argument("--recursive", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--start-concurrency", type=int, default=6, help="初始并发（默认 6，温和起步防止多名同学同时开跑撞墙）")
    p.add_argument("--min-concurrency", type=int, default=2, help="最小并发（默认 2，支持 20+ 名同学和平共存）")
    p.add_argument("--max-concurrency", type=int, default=170, help="最大并发（默认 170，空闲时段单人可自适应爬满至 170，拥堵时段自动降速稳跑）")
    p.add_argument("--adaptive", action=argparse.BooleanOptionalAction, default=True, help="启用去中心化多客户端自适应并发（默认开启）")
    p.add_argument("--review", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--review-batch-size", type=int, default=3)
    p.add_argument("--anchor-context", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--keep-backmatter", action="store_true")
    p.add_argument("--window-chars", type=int, default=25000)
    p.add_argument("--max-windows", type=int, default=20)
    p.add_argument("--max-units", type=int, default=12)
    p.add_argument("--language", default="zh")
    p.add_argument("--focus", default="")
    p.add_argument("--family")
    p.add_argument("--project")
    # Pricing parameters (USD per 1M tokens, 2026-12-14 国产大模型 0.06x)
    p.add_argument("--base-in", type=float, default=0.12)
    p.add_argument("--base-cached", type=float, default=0.09)
    p.add_argument("--base-out", type=float, default=0.48)
    p.add_argument("--base2-in", type=float, default=0.48)
    p.add_argument("--base2-out", type=float, default=1.44)
    p.add_argument("--min-base-input", type=int, default=BASE_MIN_INPUT_TOKENS)
    p.add_argument("--min-base-cached", type=int, default=BASE_MIN_CACHED_TOKENS)
    args = p.parse_args(argv)
    if not 1 <= args.min_concurrency <= args.start_concurrency <= args.max_concurrency:
        p.error("并发参数须满足 1 <= min <= start <= max")
    return args


def _load_prior_cost_runs(out_dir: Path) -> list[dict[str, Any]]:
    log_path = out_dir / "cost-runs.jsonl"
    if not log_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for ln in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.strip():
            try:
                rows.append(json.loads(ln))
            except json.JSONDecodeError:
                continue
    return rows


async def execute(items: list[Any], args: argparse.Namespace, api_key: str) -> dict[str, Any]:
    from agentexp.evaluation.review import RUBRIC

    ext_effort, rev_effort = _resolve_efforts(args)
    prior_runs = _load_prior_cost_runs(args.out)
    if prior_runs:
        prev = prior_runs[-1]
        diffs = []
        for field_name, cur_val in (
            ("strategy", args.strategy),
            ("model", args.model),
            ("ext_reasoning_effort", ext_effort),
            ("review_reasoning_effort", rev_effort),
            ("rubric_version", RUBRIC),
        ):
            if prev.get(field_name) != cur_val:
                diffs.append(f"{field_name}: prev={prev.get(field_name)!r} -> cur={cur_val!r}")
        if diffs:
            note(
                "[WARN RESUME CONFIG DIFF] 当前续跑配置与该输出目录上一轮不同（已提取/已评审结果不会被重算）："
                + "; ".join(diffs)
            )

    cfg = BulkConfig(
        start_concurrency=args.start_concurrency,
        min_concurrency=args.min_concurrency,
        max_concurrency=args.max_concurrency,
        adaptive=args.adaptive,
        review=args.review,
        review_batch_size=args.review_batch_size,
        single_review_via_batch=(args.strategy in ("spec", "static")),
        anchor_context=args.anchor_context,
        strip_backmatter=not args.keep_backmatter,
        language=args.language,
        reasoning_effort=ext_effort,
        max_units=args.max_units,
        max_windows=args.max_windows,
        window_chars=args.window_chars,
        focus=args.focus,
        task_family=args.family,
        project=args.project,
        eval_interval=18.0,
        decrease_cooldown=25.0,
        warn_ttfb_s=12.0,
        crit_ttfb_s=20.0,
        p90_warn_ttfb_s=16.0,
        p90_crit_ttfb_s=25.0,
        install_signal_handlers=True,
    )
    gate = YiciyuanAdaptiveGate(
        start_limit=cfg.start_concurrency,
        min_limit=cfg.min_concurrency,
        max_limit=cfg.max_concurrency,
        adaptive=cfg.adaptive,
        eval_interval=cfg.eval_interval,
        decrease_cooldown=cfg.decrease_cooldown,
        warn_ttfb_s=cfg.warn_ttfb_s,
        crit_ttfb_s=cfg.crit_ttfb_s,
        p90_warn_ttfb_s=cfg.p90_warn_ttfb_s,
        p90_crit_ttfb_s=cfg.p90_crit_ttfb_s,
    )
    pricing = Pricing(
        base_in=args.base_in,
        base_cached=args.base_cached,
        base_out=args.base_out,
        base2_in=args.base2_in,
        base2_out=args.base2_out,
        min_base_input=args.min_base_input,
        min_base_cached=args.min_base_cached,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex[:12]
    events_path = args.out / "cost-events.jsonl"
    tel = BaseCostTelemetry(pricing, events_path=events_path, run_id=run_id)
    tok = _resolve_tokenizer(args)
    tok_mode = "exact_v41" if (tok and tok.available) else "zero_dep_est"
    note(
        f"[init] kit_version={KIT_VERSION} run_id={run_id} strategy={args.strategy} ext_effort={ext_effort} "
        f"rev_effort={rev_effort} max_tokens={args.max_tokens} tokenizer={tok_mode} strict_guard={args.strict_channel_guard}"
    )
    client = YiciyuanBaseClient(
        model=args.model,
        name=f"deepseek:{args.model}",
        base_url=args.url,
        api_key=api_key,
        telemetry=tel,
        cost_telemetry=tel,
        gate=gate,
        max_tokens=args.max_tokens,
        reasoning_effort=ext_effort,
        review_reasoning_effort=rev_effort,
        language=cfg.language,
        stream=True,
        log_error_samples=True,
        strategy=args.strategy,
        warmup_delay_s=args.warmup_delay_s,
        idle_rewarm_s=args.idle_rewarm_s,
        tokenizer=tok,
        strict_channel_guard=args.strict_channel_guard,
    )
    try:
        result = await run_bulk_read(
            items,
            args.out,
            config=cfg,
            llm_client=client,
            gate=gate,
            telemetry=tel,
            on_progress=lambda s: note(s + tel.status_suffix() if s.startswith("[T+") else s),
        )
    finally:
        await client.close()
        tel.close()
        if tok is not None:
            tok.close()

    run_rep = tel.report(
        units_formed=result["outcomes"]["units_formed"],
        reviews_done=result["outcomes"]["reviews_done"],
    )
    safe_abort_reason = (
        redact_secrets(client._channel_aborted_reason, (api_key,))
        if client._channel_aborted_reason
        else None
    )
    run_entry = {
        "kit_version": KIT_VERSION,
        "run_id": run_id,
        "run_utc": result["ts"],
        "url": args.url,
        "model": args.model,
        "strategy": args.strategy,
        "rubric_version": RUBRIC,
        "tokenizer_mode": tok_mode,
        "strict_channel_guard": args.strict_channel_guard,
        "channel_aborted_reason": safe_abort_reason,
        "ext_reasoning_effort": ext_effort,
        "review_reasoning_effort": rev_effort,
        "max_tokens": args.max_tokens,
        "prompt_hashes": client.used_prompt_hashes,
        "units_formed": result["outcomes"]["units_formed"],
        "reviews_done": result["outcomes"]["reviews_done"],
        **run_rep,
    }

    # Persist multi-run append log and deduplicated crash-safe cumulative totals from cost-events.jsonl
    runs_log_path = args.out / "cost-runs.jsonl"
    with runs_log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(run_entry, ensure_ascii=False) + "\n")
    all_runs = prior_runs + [run_entry]

    # Deduplicate per-call events by (run_id, seq) so SIGKILLed runs are preserved and empty resumes add $0
    seen_ev_keys: set[tuple[str, int]] = set()
    event_run_ids: set[str] = set()
    ev_usd = 0.0
    ev_calls = 0
    ev_failed = 0
    ev_unknown = 0
    for ev in _iter_valid_jsonl(events_path, repair_tail=True):
        rid = str(ev.get("run_id") or "")
        seq = int(ev.get("seq") or 0)
        if not rid or seq <= 0 or (rid, seq) in seen_ev_keys:
            continue
        seen_ev_keys.add((rid, seq))
        event_run_ids.add(rid)
        ev_calls += 1
        ev_usd += float(ev.get("est_usd", 0.0))
        if ev.get("failed"):
            ev_failed += 1
        if ev.get("unknown"):
            ev_unknown += 1

    # Include any legacy cost-runs.jsonl records that predate cost-events.jsonl (no run_id in events)
    legacy_usd = 0.0
    legacy_failed = 0
    legacy_unknown = 0
    legacy_run_cnt = 0
    for r in prior_runs:
        rid = str(r.get("run_id") or "")
        if not rid or rid not in event_run_ids:
            legacy_usd += float(r.get("total_est_usd", 0.0))
            legacy_failed += int(r.get("total_failed_calls", 0))
            legacy_unknown += int(r.get("total_unknown_calls", 0))
            legacy_run_cnt += 1

    # Also compute true total units/reviews on disk (survives SIGKILLed runs!)
    disk_units = sum(
        len(row.get("units", []))
        for row in _iter_valid_jsonl(args.out / "papers_done.jsonl", repair_tail=False)
    )
    disk_reviews = len(_iter_valid_jsonl(args.out / "reviews_done.jsonl", repair_tail=False))
    cum_usd = round(ev_usd + legacy_usd, 6)
    cum_units = max(disk_units, sum(int(r.get("units_formed", 0)) for r in all_runs))
    cum_reviews = max(disk_reviews, sum(int(r.get("reviews_done", 0)) for r in all_runs))
    cum_failed = ev_failed + legacy_failed
    cum_unknown = ev_unknown + legacy_unknown
    cum_runs = len(event_run_ids) + legacy_run_cnt
    if run_id not in event_run_ids and ev_calls == 0 and legacy_run_cnt == 0:
        cum_runs = len(all_runs)

    cost_report = {
        **run_entry,
        "cumulative": {
            "runs": max(cum_runs, len(all_runs)),
            "event_runs": len(event_run_ids),
            "event_calls": ev_calls,
            "total_est_usd": cum_usd,
            "units_formed": cum_units,
            "reviews_done": cum_reviews,
            "usd_per_accepted_unit": round(cum_usd / cum_units, 6) if cum_units else None,
            "total_failed_calls": cum_failed,
            "total_unknown_calls": cum_unknown,
        },
    }
    report_path = args.out / ("cost-report-" + result["ts"][:26].replace(":", "-") + ".json")
    report_path.write_text(
        json.dumps(cost_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    note(
        f"[done] 成本与缓存报告已写入 {report_path}（累计事件 {ev_calls} 次，估费=${cum_usd:.4f}）"
    )
    return {**result, "cost_report": cost_report}


def _run_offline_check(items: list[Any], args: argparse.Namespace) -> None:
    """Inspect tier token boundaries AND actual corpus window Y distribution offline.

    Reuses the exact same document preparation & `--max-windows` limit checks as `run_bulk_read`.
    Exits non-zero if zero runnable documents remain.
    """
    from agentexp.bulk import _DOC_USER_PROMPT, _build_doc_system, _build_review_systems
    from agentexp.evaluation.review import _BatchReviewOut, _ReviewOut
    from agentexp.formation.document import DocumentFormer, _ReadOut, _render, build_anchor_context
    from agentexp.io.documents import ReadLimitError, read_file, to_trajectory
    from agentexp.llm.base import ScriptedLLM

    ext_effort, rev_effort = _resolve_efforts(args)
    tok = _resolve_tokenizer(args)
    tok_mode = "exact_v41" if (tok and tok.available) else "zero_dep_est"
    note(
        f"[check] kit_version={KIT_VERSION} tokenizer={tok_mode} strategy={args.strategy} "
        f"ext_effort={ext_effort} rev_effort={rev_effort} max_windows={args.max_windows} "
        f"base_gate=(in>={args.min_base_input},cache>={args.min_base_cached})"
    )

    gate = AdaptiveConcurrencyGate(start_limit=1, min_limit=1, max_limit=1)
    tel = BaseCostTelemetry(
        Pricing(
            base_in=args.base_in,
            base_cached=args.base_cached,
            base_out=args.base_out,
            base2_in=args.base2_in,
            base2_out=args.base2_out,
            min_base_input=args.min_base_input,
            min_base_cached=args.min_base_cached,
        )
    )
    dummy = YiciyuanBaseClient(
        model=args.model,
        base_url=args.url,
        api_key="dummy",
        gate=gate,
        telemetry=tel,
        cost_telemetry=tel,
        reasoning_effort=ext_effort,
        review_reasoning_effort=rev_effort,
        strategy=args.strategy,
        tokenizer=tok,
    )
    doc_sys = _build_doc_system(ask_published=True, ask_domain=True, language=args.language)
    doc_sys += "\n\nRespond with only a JSON object that matches this JSON schema:\n" + json.dumps(
        _ReadOut.model_json_schema(), separators=(",", ":")
    )
    rs, rb = _build_review_systems(args.language)
    rs += "\n\nRespond with only a JSON object that matches this JSON schema:\n" + json.dumps(
        _ReviewOut.model_json_schema(), separators=(",", ":")
    )
    rb += "\n\nRespond with only a JSON object that matches this JSON schema:\n" + json.dumps(
        _BatchReviewOut.model_json_schema(), separators=(",", ":")
    )
    ext_tiers = dummy._build_tiers(doc_sys, "formation", dummy._effort_for_stage("formation"))
    dummy._build_tiers(rb, "evaluation", dummy._effort_for_stage("evaluation"))
    dummy._build_tiers(rs, "evaluation", dummy._effort_for_stage("evaluation"))

    # Inspect actual document windows using identical preparation & max_windows limit checks
    former = DocumentFormer(
        ScriptedLLM([]),
        focus=args.focus,
        language=args.language,
        max_units=args.max_units,
        window_chars=args.window_chars,
        anchor_context=args.anchor_context,
        section_aware=True,
    )
    tier_counts: Counter[str] = Counter()
    y_vals: list[int] = []
    papers_ok = 0
    papers_over_limit = 0
    papers_err = 0
    focus_line = f"Focus: {args.focus}\n" if args.focus else ""
    try:
        for item in items:
            try:
                doc = read_file(item.path, title=item.title, published=item.published)
                traj = to_trajectory(
                    doc,
                    task_family=args.family,
                    project=args.project,
                    strip_backmatter=not args.keep_backmatter,
                    strip_boilerplate=True,
                )
                wins = former.windows(traj)
                if len(wins) > args.max_windows:
                    raise ReadLimitError(len(wins), args.max_windows)
                anchor = ""
                if args.anchor_context and len(wins) > 1:
                    ab = build_anchor_context(traj, max_chars=former.anchor_chars)
                    if ab:
                        anchor = f"<document_context>\n{ab}\n</document_context>\n\n"
                quota = DocumentFormer.quota(args.max_units, len(wins))
                for start, end in wins:
                    prompt = _DOC_USER_PROMPT.format(
                        title=doc.title,
                        focus=focus_line,
                        anchor=anchor,
                        domain_line="",
                        first=start,
                        last=end,
                        total=len(traj.steps),
                        passages=_render(traj, start, end),
                        n=quota,
                    )
                    chosen, y_tok, meets_zero_warm = dummy._select_tier(ext_tiers, prompt, ext_effort)
                    hit_label = f"T{chosen.target_1024}" if meets_zero_warm else "cascade_fallback"
                    tier_counts[hit_label] += 1
                    y_vals.append(y_tok)
                papers_ok += 1
            except ReadLimitError as exc:
                papers_over_limit += 1
                if papers_over_limit <= 5:
                    note(f"[check-over-limit] {item.path.name}: {exc}")
            except Exception as exc:
                papers_err += 1
                if papers_err <= 5:
                    note(f"[check-read-err] {item.path.name}: {exc}")

        if y_vals:
            ys = sorted(y_vals)
            n_w = len(ys)
            zero_warm = n_w - tier_counts.get("cascade_fallback", 0)
            note(
                f"[check-corpus] runnable={papers_ok}, over_limit={papers_over_limit} "
                f"(max_windows={args.max_windows}), read_err={papers_err}, windows={n_w} "
                f"(avg={n_w / max(1, papers_ok):.2f} win/paper), "
                f"Y min/p50/p90/max={ys[0]}/{ys[n_w // 2]}/{ys[int(round((n_w - 1) * 0.9))]}/{ys[-1]}, "
                f"zero_warm={zero_warm}/{n_w} ({100.0 * zero_warm / n_w:.1f}%), "
                f"tiers={dict(tier_counts)}"
            )
        else:
            note(
                f"[check-corpus] runnable=0, over_limit={papers_over_limit} "
                f"(max_windows={args.max_windows}), read_err={papers_err}, windows=0"
            )
    finally:
        asyncio.run(dummy.close())
        if tok is not None:
            tok.close()

    if papers_ok == 0:
        raise SystemExit(
            f"离线预检未发现可运行文档（runnable=0, over_limit={papers_over_limit}, read_err={papers_err}）。"
        )


def main(argv: list[str] | None = None) -> None:
    _load_yiciyuan_dotenv()
    args = parse_args(argv)
    filters: dict[str, Any] = {}
    if args.ext:
        filters["extensions"] = tuple("." + e.lower().lstrip(".") for e in args.ext)
    items = discover_bulk_inputs(
        args.source,
        offset=args.offset,
        limit=args.limit,
        recursive=args.recursive,
        **filters,
    )
    note(f"{len(items)} 个输入文件（续跑去重前），模型 {args.model}，策略 {args.strategy}")
    if args.check:
        _run_offline_check(items, args)
        return

    key = os.environ.get(args.api_key_env, "").strip()
    if not key:
        if not sys.stdin.isatty():
            raise SystemExit(
                f"请设置 {args.api_key_env} 环境变量（为防密钥误发至不同服务，脚本不再隐式读取 DEEPSEEK_API_KEY；"
                "如需复用请显式传 --api-key-env DEEPSEEK_API_KEY）。"
            )
        key = getpass.getpass(f"输入 {args.api_key_env}（不回显）: ").strip()
    if not key:
        raise SystemExit("未提供 API Key。")
    result = asyncio.run(execute(items, args, key))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["outcomes"].get("aborted") or result["cost_report"].get("channel_aborted_reason"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
