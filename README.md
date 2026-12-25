# StudyLoop

[![CI](https://github.com/tx3457/study-loop/actions/workflows/ci.yml/badge.svg)](https://github.com/tx3457/study-loop/actions/workflows/ci.yml)

**拥有长期学习记忆的私人 AI 家教**

StudyLoop 根据你的学习材料、偏好和已批改的练习安排复习。你可以在对话中逐步推导，把值得回看的讲解存入笔记，再用新情境题检查自己能否独立作答。

## 产品演示

<p align="center">
  <a href="docs/assets/autonomous-grounded.webp">
    <img src="docs/assets/autonomous-grounded.webp" width="100%" alt="StudyLoop 自主学习 Agent 展示检索引用、最终回答和工具执行过程">
  </a>
</p>

<p align="center"><sub>选择学习材料后，Agent 调用受限业务工具，并把本轮检索证据与执行过程返回到界面。</sub></p>

<p align="center">
  <a href="docs/assets/hitl-resume.webp"><img src="docs/assets/hitl-resume.webp" width="49%" alt="StudyLoop 展示 Agent 中断、用户补充和恢复后的带引用回答"></a>
  <a href="docs/assets/learning-loop.webp"><img src="docs/assets/learning-loop.webp" width="49%" alt="StudyLoop 根据学习进度展示分阶段学习路径和解锁状态"></a>
</p>

<p align="center"><sub>左：HITL 中断、补充与恢复的完整流程；右：学习路径按完成状态依次解锁。截图使用仓库内的反向传播示例材料展示同一条学习流程。</sub></p>

## 在 Web 端开始一次学习

1. 在「今日」设置学习目标、每天可用时间、目标日期和验收标准。已有复习记录时，可以直接重练到期原题。如果当天时间有限，点「只有 5 分钟」缩短安排。
2. 上传笔记或教材，在「我的课程」按课程整理。点「陪伴阅读」进入绑定这份材料的会话。也可以直接打开「AI 导师」开始不绑定材料的对话。
3. 根据需要切换引导、直接讲解、费曼学习、测验、面试、陪读和错因诊断。导师按所选方式生成回复。想保存的讲解可以手动存入「学习笔记」，按材料检索、导出 Markdown 或转为自测草稿。
4. 在「AI 导师」点「带我练」，确认材料、目标和练习方式后，进入普通客观题或自适应辅导。答题后点「返回 AI 导师」继续原对话。只想核对出处时，点「查资料」检索所选材料或知识库。这个入口不会联网或写入成绩。
5. 在「学习报告 → 学习知识模型」选择材料，查看已批改题目的知识点、日期和提示记录。把目标关联到已核验的知识点，再从「今日」或「跟导师练」发起普通客观题，就可以累计该范围的验证进度。对归因有疑问时，展开「查看依据」提出争议或撤回。原始答案和成绩保留。

**做完题后怎么继续？** 在开启「参考学习记忆」的情况下，从已批改的导师客观题返回，或在新对话中选择有学习记录的材料。导师会根据可核验的知识点给出一条建议。答错时可以分析卡住的步骤，提示后答对时可以换题，今天刚独立答对时可以先复述。卡片会标明可用的日期、题次和提示情况。点建议会预填追问或追加到已有草稿，点「换一道新题」只打开练习预览。你也可以跳过建议。

**想看自己学得怎么样？** 选好材料，开启「参考学习记忆」，点「学习进度」「错题复盘」或「作答对比」把问题填入草稿，确认后再发送。导师会标明本轮查阅了哪些记录。「记录不足」表示没有足够的可核验记录，「暂不可用」表示这次没能完成核对。作答对比会选同一知识点在不同练习中的两次记录。错题复盘只统计能和当前版本材料逐题核对的错题及复习项，不覆盖全部历史和自适应辅导记录。这些查询不会改动成绩。

**卡在一道题上怎么办？** 导师客观题最多提供三层提示，从回忆定义、梳理条件到检查推理，刷新后可以接着看。提示后答对仍计分，不能作为独立通过的依据。返回导师后，如果当前已完成的题目有可核验的知识点，可以点「同知识点变式复测」。核对目标并确认后才会出题。无法核对出处、与原题过于相似或查到同版本材料中已见的题目时，系统会停止出题。也可以手动改选普通练习。

导师历史支持按材料名搜索。只做过练习或查过资料的会话也能找回。知识库查询在单独的会话里继续，原材料会话的草稿留在原处。严格测验和模拟面试期间隐藏复盘建议。

设置目标后，每日时长、目标日期、验收标准和完成状态会随目标一起保存在服务端。目标过期后可以调整日期，标记完成后也可以重新开启。更换目标会清空旧日期和标准。旧版浏览器中没有明确关联目标的日期和标准需要重新填写。未设目标时，时长仅保存在本浏览器。

课程分组和确认过的笔记默认保存在本机。在「学习笔记 → 备份与恢复」中可以导出或合并 JSON 文件，也可以主动上传一份服务器备份。合并时保留本机同 ID 的条目。服务器仅保留最新版本，单份上限为 3.5 MiB，不包含材料文件、成绩或完整聊天记录。**同一单用户实例的访问者共享这份备份**，请只在可信实例中上传。

导师对话和本轮参考片段保存在服务端。关闭「参考学习记忆」后仍会使用当前会话的上下文。长对话会尝试生成滚动摘要，原始问答仍可查看。通过课程或笔记进入导师只会预填输入框，确认发送后才提交给模型。回复中断时可以在原标签页刷新，核对已保存的回答或手动重试。浏览器禁用会话存储时，刷新会丢失待恢复请求。

关闭「参考学习记忆」后，明确确认的正式练习仍会记录成绩。「今日」可以找回同一学习者在导师中启动、仍然有效的任务。换浏览器时只恢复服务端已保存的进度，尚未提交的输入留在原标签页。遇到「待核对」时先核对已有任务。「收起任务」只从列表移除卡片。

## 核心亮点

- **手机上的碎片练习**：每份材料按顺序预先生成题卡，今日页打开就能做 3–10 题，取题和判对错都不调用模型；每张题卡按 SM-2 单独排期，答错的明天再来。有两种用法：不依赖任何服务器的安卓 app（导入材料、出题、排期都在手机里完成，手机直接调用模型接口，数据存在本机），或者用手机浏览器连接自己部署的完整版（可添加到主屏幕，作答在断网时先存本地、联网后幂等重发）。见[手机使用说明](docs/MOBILE.md)。
- **可选领域知识库**：LightRAG 将多份材料组织为同一知识图谱，支持知识库隔离、图谱纠错、跨文档引用，以及可选联网搜索和主动收录网页。独立服务部署，默认关闭；见[启用与验证说明](docs/LIGHTRAG.md)。
- **文档驱动学习**：解析 PDF、DOCX、Markdown、文本和图片，Chroma 与 BM25 混合检索并用 RRF 融合。引用校验基于每轮独立的证据登记表：模型引用本轮未检索到的片段会被判定无效，开启 grounding 后没有有效引用则安全弃答。PDF 片段的引用会标出所在的物理页码；文本型 PDF 入库前会去掉带页码的页眉页脚和点线目录条目。此前已上传的 PDF 需删除后重新上传才有页码和清理效果。
- **有界工具 Agent**：模型只能从注册表白名单选择业务工具，越界调用被拦截并回灌错误 observation；工具参数由服务端权威绑定，模型无法伪造上游工具的产出；并行工具批次拒绝「副作用写入 + 结束」的混合调用。执行上限 8 轮，超限强制收尾并标记 `max_rounds_truncated`。
- **可续跑的 HITL**：Agent 需要补充信息时暂停并持久化快照，由独立端点续跑。会话认领使用 CAS 与 fencing token；恢复时比对工具契约指纹，工具定义变更后不允许旧会话续跑。
- **自适应学习闭环**：学习路径、Quiz、AI 批改、错题与学习画像共同决定下一阶段或下一轮辅导动作。
- **可恢复的 Web 工作流**：Learning Path、Quiz、Adaptive 和 Autonomous 使用幂等请求、服务端会话与持久化快照处理刷新、断网、响应丢失和后端重启。
- **工程化交付**：提供 Docker Compose、PostgreSQL/SQLite 状态存储、Pytest、Playwright E2E、前端构建检查和容器 smoke test。

## 系统架构

<p align="center">
  <a href="docs/assets/architecture.svg">
    <img src="docs/assets/architecture.svg" width="100%" alt="StudyLoop 系统架构：React Web、FastAPI、文档流水线、有界工具 Agent、自适应学习闭环、检索数据面与持久化状态">
  </a>
</p>

主学习流程是：

1. 上传材料并完成解析、切分和检索建库。
2. 从材料生成学习路径或 Quiz，完成作答与 AI 批改。
3. 将掌握度、薄弱点和学习事件写入学习画像。
4. Adaptive workflow 或 Autonomous Agent 根据当前状态选择下一步；需要更多信息时通过 HITL 暂停。

Autonomous 是模型选择工具的有界 Agent；Adaptive 是模型选择结构化教学动作、由应用执行固定分支的 agentic workflow。详细执行边界见 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)。

## Quick Start

推荐使用 Docker Compose 启动完整本地环境：

```bash
cp .env.example .env
# 只需填写 .env 顶部"最小配置"块里的 5 项：
#   LLM_API_KEY、LLM_BASE_URL、LLM_MODEL、LLM_EMBEDDING_MODEL、POSTGRES_PASSWORD
docker compose up --build -d --wait
```

启动后访问：

- Web：<http://localhost:4001>
- API 文档：<http://localhost:8001/docs>

第一次打开时，文档页会核对模型配置，若还有没改的占位值，会直接指出是 `.env` 里的哪一行；手头没有材料可以点"先用示例试试"，载入仓库内的示例材料（[`examples/sample_document.md`](examples/sample_document.md)），接着就能出题、答题和查看报告。

默认拓扑只绑定本机回环地址，不发布 PostgreSQL 端口，并固定使用一个 backend worker。Provider 配置、健康检查、模型用量和可选能力见 [`docs/CONFIGURATION.md`](docs/CONFIGURATION.md)；本地开发与测试命令见 [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md)。

## 技术栈

| Layer | Technologies |
| --- | --- |
| Web | React 19, React Router, Vite |
| Android app | Capacitor 8, IndexedDB, pdf.js |
| API | FastAPI, Pydantic, Uvicorn |
| Agent and workflows | LangGraph, LangChain |
| Retrieval | Chroma, BM25, optional query rewriting / HyDE / reranking |
| State | PostgreSQL, SQLite, learner-memory snapshots |
| Delivery and quality | Docker Compose, GitHub Actions, Pytest, Playwright |

## 产品边界

Web 端的课程分组用于整理材料、笔记和导师会话。每个导师会话可绑定一份材料，变更材料需要新建对话。跨文档检索由单独启用的领域知识库提供。

导师对话会计入最近学习日期。对话中的测验、口头自评和目标完成状态都不计入正式成绩。材料的「近期测验表现」是历次成绩的平滑值。知识点档案单独显示跨日通过、跨日变式通过等证据，最近一次失败会显示「需巩固」。

目标验证按绑定时的材料和范围版本计算。当前规则要求每个知识点在不同日期的两次独立练习中通过已核验的新题，最近一次有效失败后重新累计。只有能追踪展示和提示过程的导师客观题才参与这项验证。提示后答对、重复原题、缺少提示记录、自适应收课均不会单独证明掌握。系统只能判断本应用记录到的提示。修改范围会开启新版本，旧记录仍可追溯。

同一知识点在两次独立练习中出错后，可能出现待核对的教学判断。你可以确认、否认或要求复测。已确认的先修关系可以触发可跳过的微测，综合题答错不会自动给先修知识点记错。跨材料关联可撤回，两边成绩和复习安排各自保留。

普通测验和变式题会核对材料出处、题干、正确答案和解析的文字关联。这些检查仍可能误判题意。答对变式会暂缓对应的旧错题推荐，原题保留在错题本。跨日指作答日期晚于该知识点首次有记录的日期，不能单凭一次答对推断长期掌握。

如需评估第 7 至 9 天的无提示新题表现，可用 `python scripts/evaluate_retention.py attempts.json --cutoff 2026-12-25` 在本地汇总去标识化的作答记录。[统计口径与输入格式](docs/ARCHITECTURE.md#delayed-retest-evaluation)说明了覆盖率和正确率的分母。

碎片练习有自己的题卡排期和今日统计，并把错题写进错题本，但不写掌握度、薄弱点和会话历史；这些仍然只来自答题练习和自适应辅导。题卡的答案和解析随题卡下发到浏览器，用于自测而不是考核。

安卓 app 只包含碎片练习这条线，和服务端不共享数据：材料、题卡、进度和模型的 API Key 都只在那台手机上，备份靠 app 里的导出和导入。它的出题、选题和排期规则是服务端同一套规则的 JavaScript 移植（`frontend/src/standalone/engine/`），各有自己的测试。

另有若干默认注册、在认证门内但没有 Web 界面的端点，可以直接调用；它们的执行风格与停止条件见[架构与执行边界](docs/ARCHITECTURE.md)。

引用校验保证片段 ID 来自本轮、指定文档范围内的检索结果，但不等同于对回答中每一项事实完成语义核验。文档删除是“仅删除材料”，不会级联清除已经形成的学习历史和会话工件。完整边界见架构与安全文档。

## 文档

- [架构与执行边界](docs/ARCHITECTURE.md)
- [配置、Provider 与运行说明](docs/CONFIGURATION.md)
- [本地开发与验证](docs/DEVELOPMENT.md)
- [在手机上使用](docs/MOBILE.md)
- [运行测试与合成样例](docs/TESTING.md)
- [A/B 评测与 LLM-as-Judge](docs/EVALUATION.md)
- [安全与数据处理](SECURITY.md)
- [产品与界面设计](DESIGN.md)

## License

Copyright 2026 tx3457. Licensed under the [Apache License, Version 2.0](LICENSE); see [NOTICE](NOTICE).
