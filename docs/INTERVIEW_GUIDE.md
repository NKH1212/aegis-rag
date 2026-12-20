# 简历写法与面试高频拷打指南 (AegisRAG)

> 本文档帮你把 `AegisRAG` 优雅地写进简历，并在技术面被深挖时从容对答。

---

## 一、简历项目描述参考（可直接套用并按个人情况微调）

**AegisRAG — 企业级 Agentic RAG 知识库与工具协同引擎** | Python / FastAPI / asyncio / Pydantic / pytest
- **项目定位**：面向企业知识库问答与 SRE 运维场景，从零实现支持多租户隔离、混合检索重排、自适应路由、工具调用与幻觉护栏的 Agentic RAG 引擎，并构建自动化离线评测门禁。
- **核心架构与技术亮点**：
  1. **混合召回与两阶段重排**：实现标题层级感知（Heading-Aware）切块与 SHA-256 幂等去重；手写中英双语分词 + Okapi BM25 稀疏检索与稠密向量索引，通过加权 **RRF（Reciprocal Rank Fusion）** 融合召回 Top-12 后经二阶段 Reranker 精选 Top-5，保留全链路 `BM25 -> Dense -> RRF -> Rerank` 排名血缘以便排障。
  2. **自适应路由与安全工具调用**：设计四路自适应查询路由器（Direct / Single-Hop RAG / Multi-Hop 拆解并行检索 / Tool Call）；基于 Pydantic 强类型校验实现工具注册表，对高风险写操作（如跨区故障演练）引入 **Human-in-the-Loop (HITL)** 人工审批门禁。
  3. **CRAG 自纠闭环与幻觉护栏**：在生成前加入相关性评分器（Retrieval Grader），低质量召回触发受限次数（`max_retries=2`）的 Query 重写与缩写扩展，仍无依据时执行**可控拒答（Calibrated Abstention）**；生成后校验 `[chunk_id]` 引用合法性与句级忠实度（Faithfulness），未达标自动触发严格模式自修正。
  4. **工程化与评测门禁**：基于 FastAPI 提供异步推理与 **SSE 流式 Trace 推送**，支持按 `tenant_id` 在检索层硬隔离多租户数据；内置 20 条覆盖单跳/多跳/工具/不可答问题的黄金评测集与四路消融框架（BM25 / Dense / Hybrid / Hybrid+Rerank），接入 GitHub Actions CI 回归门禁。

---

## 二、面试官高频 10 连拷打 & 核心答法

### Q1：为什么不用纯向量检索，非要上 BM25 + 向量混合检索 + RRF？
- **答法**：企业文档里大量存在专有名词、错误码、协议编号（如 `HTTP 429`、`AES-256-GCM`、`INC-2026-1042`、`RPO/RTO`），纯 Dense Embedding 对这类精确字面符号经常召回漂移；而纯 BM25 对语义改写/近义词泛化弱。
- **为什么用 RRF 而不是分数加权**：BM25 分数无上界，余弦相似度在 `[-1, 1]`，直接线性加权对分布极其敏感；RRF（`w / (k + rank)`，`k=60`）只依赖排名位次，免调参、对异常分值鲁棒。

### Q2：两阶段重排（Rerank）解决了什么问题？为什么不直接对全库做 Cross-Encoder？
- **答法**：双塔（Bi-Encoder）可以离线预计算文档向量，在线检索复杂度低但 Query 与 Doc 无 token 级交互；Cross-Encoder 将 Query 和 Doc 拼接计算全注意力交互，精度高但计算开销大（无法离线缓存）。因此工业界标准范式是 **一阶段粗召回 Top-K（如 Top-12/20）保 Recall，二阶段 Rerank 精排 Top-N（如 Top-5）保 Precision 并压缩 LLM 上下文噪声**。

### Q3：你们怎么做幻觉抑制？可控拒答（Abstention）怎么触发的？
- **答法**：分**前、中、后三道防线**：
  1. **生成前（CRAG Grader）**：逐块评估检索结果与 Query 的相关性，过滤噪声块；若无块过阈值，触发最多 2 次 Query Rewrite；重试后仍无证据则**直接拒答**，不调用生成模型瞎编。
  2. **生成中**：强制 Prompt 约束仅基于给定 Evidence 回答，并在句尾输出 `[chunk_id]` 引用。
  3. **生成后（HallucinationGuardrail）**：正则抽取全部 `[chunk_id]`，拦截伪造引用；逐句计算声明与对应引用块的词项/证据支撑度（Faithfulness）；未通过则触发 1 次严格模式重写，并剥离非法引用。

### Q4：为什么多跳问题要拆解？拆解后怎么合并结果？
- **答法**：像“对比 Free Tier 和 Enterprise Tier 的限流配额”或“对比 RPO 和 P0 响应 SLA”，单一 Query 向量容易偏向其中一个实体，导致另一半文档漏召回。Router 识别比较/复合意图后拆分成独立子查询，通过 `asyncio.gather` 并行检索，按 `chunk_id` 去重并取最高分合并，显著提升多文档 Recall@K。

### Q5：Agent 调工具怎么防误操作和参数幻觉？
- **答法**：两点：① 所有工具入参绑定 Pydantic v2 Schema（含正则、范围约束），模型输出畸形参数会在执行前被结构化拦截；② 按风险分级，读工具（查工单、算 SLA）自动放行，高风险写工具（触发故障演练）标记 `requires_approval=True`，未经显式审批直接阻断并返回 `pending_human_approval`。

### Q6：多租户隔离放在哪一层？如果放晚了会有什么安全隐患？
- **答法**：必须下沉到**检索索引层（BM25 / Vector Search Filter）**做前置过滤（Pre-filtering），而不是召回 Top-K 后再过滤或让 LLM 过滤。后者既会导致某个租户的有效 Top-K 被其他租户占满（Recall 暴跌），更存在跨租户敏感数据泄露进 Prompt 的严重安全风险。

### Q7：你们的离线评测怎么做的？如果线上改了分块大小或 RRF 权重怎么验证没退化？
- **答法**：维护版本化黄金数据集（覆盖单跳、多跳、工具、直接对话和不可答拒答题），把检索指标（Hit@5、Recall@5、MRR、nDCG@5）和生成/安全指标（Route Acc、Citation Validity、Faithfulness、Abstention Acc、P95 延迟）全写入 `pytest` 质量门禁并在 GitHub Actions 中自动运行，任何退化都会阻断 PR 合并。
