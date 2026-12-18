# StudyLoop Web 与学习记忆可靠性改进计划

> 执行基线为 `63500551460e28ebd291eb4dca494748511552c0`，日期 2026-12-18。按任务逐项执行，Antigravity CLI 负责实现，Codex 独立验收和集成。

**目标**　恢复 Web CI，保证跨文档、跨标签页和失败重试时学习者看到的状态与实际保存的数据一致。

**设计**　沿用 FastAPI、Pydantic、SQLite、PostgreSQL、单进程本地快照、React 和 Playwright。通过明确的标识、版本与分步完成记录修复现有接口。继续使用现有存储与模型调用入口，保持原始历史可回放。

**依据**　[上轮约束](2026-12-18-memory-v2-remediation.md) 及 [CI #111](https://github.com/tx3457/study-loop/actions/runs/50256496582)。基线浏览器测试 148 通过、2 失败，后端 1912 通过、17 跳过。下列用例来自本轮独立复现及架构核查。

## 执行约束

- 排除独立版、Android 及其测试和 CI 接入。不得更换依赖、改锁文件、禁用检查、放宽覆盖率下限或删除旧断言。保护历史收据、文档权限、原始回答和学习进度。仅修改任务涉及的源码、回归测试与文档。
- 在隔离副本中工作。禁用 dotenv、外部模型和真实用户存储。验证串行、单核、低优先级。每项先用基线或回归证明失败，再实施最小修复，执行相同回归和相邻测试。保留修改清单，按文件核对后合入工作区，不自动提交或发布。
- 失败恢复以已保存的操作为准。相同键且相同意图可重放，意图不同应拒绝。不得因重试覆盖新状态。数据库与本地模式分别验收。正式环境的故障演练需独立环境。

## 重点复核

1. 两份文档有同名弱点、确认过的别名或 200 字相同前缀时，操作目标始终唯一。
2. 旧标签页、首次清除与中断重试使用不同的版本判断时机。新偏好必须存活。
3. 并发快照、磁盘故障、关闭超时三种情况须分别验证。任何成功确认都要能重载。
4. 昨日答错、今日答对、错题服务短暂失败、之后又产生新错题，旧重试只能修复原事件。
5. 长会话摘要成功、主调用成功但租约临近过期时，仍应只保存一次有效回答。

## R1　修复 Web CI 和 Agent 演示

- [x] 在 `frontend/e2e/study-loop.spec.js` 的学习路径预设、恢复冲突用例中严格检查 `difficulty_explicit: false` 和 `type_explicit: false`。保留原请求体比较。结合 `remediation-r3.spec.js` 验证点击默认中等难度和选择题后两者为 true，刷新后请求和键相同。
- [x] 同步 `scripts/demo_react_tutor_agent.py` 与 `tests/test_react_tutor_agent_demo.py` 的模拟调用和处理器签名，传入与可信上下文一致的 user_id。要求四个业务工具顺序、状态、有效观察以及最终回答均正确。缺失、报错、被阻止或未完成时退出非零，禁止硬编码成功输出。
- [x] 运行 `python scripts/demo_react_tutor_agent.py`、`python -m pytest -q tests/test_react_tutor_agent_demo.py`，并在 frontend 执行 `npm run test:e2e -- --workers=1 --grep "learning path stage opens|quiz requires an explicit choice|Quiz distinguishes"`。演示失败注入也应得到可断言的失败。

- [x] 普通 Web 生产构建通过后，在 `.github/workflows/ci.yml` 运行 `npm run check:sw` 核对浏览器缓存清单和实际资源。仅检查 Web 的 `dist/`。

## R2　保留文档归属、弱点操作标识与统计

- [x] 在 `tests/test_memory_controls.py`、`tests/test_remediation_r6_concepts.py` 及 `frontend/e2e/learner-memory.spec.js` 覆盖 A、B 两份同名弱点、长名称、全局忽略后恢复和别名一致性。A 的操作不能改变 B 的出题、到期复习和计划。
- [x] 在 `services/memory.py` 的 `get_scoped_weak_point_entries` 保留 document_id、出现次数和最近时间。已确认别名按文档归并。概览用 `services/srs.py` 的有效排期及相同概念映射统计错题，原始事件不变。两条 DP 错误应显示动态规划 2 次且日期与 SRS 一致。
- [x] 在 `services/learner_preferences.py`、`routers/user.py` 和 `frontend/src/pages/Dashboard.jsx` 分离展示文本与操作依据。返回完整、可回传的精确标识，展示仍限长。区分来源文档和实际忽略作用域，恢复全局规则时保留空文档标识。界面显示作用域，操作后刷新今日复习与下一步。到期复测启动失败后的重试沿用原文档及 target_id。
- [x] 弱点、错题、会话计数、复习计划或偏好读取故障时给出受控错误或显式不可用状态。页面不得把故障当成真实空态，依赖故障数据的操作应暂时禁用。运行上述测试并验证恢复加载。

## R3　保护偏好修改和中断重试

- [x] 用 `tests/test_memory_r1_reliability.py` 与 Web 测试复现旧页看到偏好版本 1、控制版本 0，另一页更新为 2/0，旧页清除应返回 409 且不推进任何版本。
- [x] 清除请求增加 `expected_preference_revision`，与 `expected_revision` 分别校验偏好和控制版本。首次执行在锁内校验，已存在的同键操作按原目标版本补齐或重放。保护旧收据。跨存储清除要求可恢复的幂等键，缺键的 HTTP 清除请求在任何修改前拒绝。同步 `routers/user.py`、`services/learner_preferences.py`、`frontend/src/api/client.js`、Dashboard 和接口说明。
- [x] Web 按操作和作用域保存未确认请求的键与内容。网络错误和 5xx 使用原键重试；成功、明确冲突、换意图时区分处理。只发送新增、改变和明确移除的字段。仅改难度时，原学习目标的 expires_at 不变。覆盖保存、清除、暂停和忽略。
- [x] 故障注入确认磁盘恢复后同键完成，版本只加一次。无键清除、旧页、重试前新写入与新旧收据均需验证。

## R4　协调本地快照并提高落盘可靠性

- [x] 在 `tests/test_memory_r1_reliability.py`、`tests/test_memory_snapshot_integrity.py` 以事件固定两个提交的交错，另测 2、3、4 个同时提交。全部成功后重新读盘，逐项比对会话、掌握度、排期，不能写入半成品。
- [x] 修改 `services/memory.py` 和 `services/memory_persist.py`。区分因其他变更未完成而暂缓的快照与真实 I/O 失败。在线保存可有界等待后重新取完整快照，等待时释放存储锁，禁止忙等。关闭超时仍保留旧快照和 pending，PG 保持原语义。真实磁盘错误不得假成功。
- [x] 快照与 pending 文件共用原子写入逻辑。先写同目录临时文件并 flush、fsync，再替换并在支持的平台同步目录。失败清理临时文件，测试同步顺序、错误传播、重启与取消。保留原有快照格式。

## R5　修复碎片练习的错题同步

- [x] 在 `tests/test_practice.py` 重现首日答错、次日答对时 resolve_error 失败。相同 review_id 重发应完成原错题的解决，日统计和 SM-2 只更新一次。
- [x] 在 `services/practice.py` 将待解决的错误 ID、卡片及原操作关联信息随排期一起保存。重发补做未完成操作，按原错误 ID 条件清理指针。失败后返回可重试错误，不得关闭后来产生的错题，旧状态保持可读。
- [x] 运行 `python -m pytest -q tests/test_practice.py tests/test_practice_http.py`，覆盖错题新增失败、解决失败、重复发送、迟到和轮内 retry。

## R6　保证聊天结果完整和租约有效

- [x] `tests/test_chat_history_bounds.py` 覆盖 off、shadow、enforce 下空值、空白、长度截断、拒答及正常重放。无效回答不写入 turn 或成功收据，修复后原键可成功。
- [x] 在 `services/llm.py` 复用非空与截断校验，在 `routers/chat.py` 提交前再次检查文本。保持有效原文和原有错误码。流式多行正文按 SSE 行编码，避免第二行丢失。
- [x] 用 `services/chat_history.py` 现有锁内校验的 `renew_turn` 覆盖摘要、生成等慢阶段。续租失败停止旧请求的提交，正常、异常和取消均回收任务。保留过期及接管保护。模拟 59.5 秒摘要、1.5 秒存储、59.5 秒回答，验证一次生成、一个持久轮次、同键重放。
- [x] 运行 `python -m pytest -q tests/test_chat_history_bounds.py tests/test_chat_stream_bounds.py tests/test_chat_history_store.py tests/test_remediation_r4.py`。

## R7　统一测验意图与收据

- [x] `tests/test_learning_quiz_boundaries.py` 验证未传难度题型与显式 medium/choice 在有 hard/short_answer 偏好时意图不同。同键重用应返回 409，换键分别生成预期题型。
- [x] 在 `models/session.py`、`routers/session.py` 和 `services/session.py` 复用同一显式选择规则。指纹与出题用同一份归一化结果，避免依赖填充默认值后的字段集合。兼容已有 Web 显式标记与旧收据，并明确旧摘要不能反推出历史意图的边界。
- [x] 运行 `python -m pytest -q tests/test_learning_quiz_boundaries.py tests/test_learning_path_quiz_progress.py tests/test_remediation_r3.py`。

## R8　验证数据库可用性

- [x] 梳理 `main.py`、`services/storage_readiness.py` 及各 Store 的 schema 初始化。PG 模式启动阶段初始化关键业务表，健康检查只验证所需表和列可读。无 DDL 权限或缺表不能误报 ready，保持 liveness 与 readiness 分离，失败信息不暴露连接串。
- [x] 覆盖会话、学习路径、幂等与聊天表，保留探针超时及并发上限。运行 `tests/test_storage_readiness.py`、`tests/test_app_lifecycle.py`，有独立临时 PG 时验证冷启动及缺表。补充 `docs/CONFIGURATION.md`。

## R9　收敛记忆模块职责与长期成本

- [x] 先保留公开导入和行为测试，再将本轮共用的弱点归并、快照或提交协调逻辑抽到单一职责模块。避免一次性替换整个 memory.py 或重写历史账本。原模块继续提供兼容入口。
- [x] 在 `tests/test_memory_read_cost.py` 以合成历史检查读取次数、序列化字节与快照次数。消除本轮可见的重复全量读写，保留所有去重和来源证据。记录全量快照和账本增长仍需承担的成本，不以删除旧事件优化。
- [x] 在 `services/compression.py` 对 off 和 shadow 直接格式化完整连续增量。用 `tests/test_compression.py` 验证 100 轮只格式化一次，enforce 仍选择满足预算的完整前缀。
- [x] 在 `docs/ARCHITECTURE.md` 说明边界。后续按迁移、提交、归档逐个拆分，逐项以存量 API 兼容及历史重放等价为前提。

## 集成验收与回退

- [x] 按批次对照原始基线复现，执行定向和完整后端测试、Ruff、Web ESLint、生产构建及普通 Web E2E。对本地缺失服务、浏览器版本和未执行场景如实登记。禁止用跳过失败项完成验收。
- [x] 按修改文件校验差异。回退时成对恢复请求和响应协议，保留新写入的待办和原始学习记录，确认未完成操作已补齐。禁止以清空存储或强制覆盖工作树回退。

## 本地验收记录

2026-12-18。五个 Antigravity CLI 任务分别处理 R1/R7、R2/R3、R4/R5、R6、R8。R2/R3 和 R4/R5 的命令在 24 分钟时限结束时已写入实现与测试。Codex 逐项核对并完成集成、复测和 R9，补充错题解决未确认的重试保护、PG 连接选项、Web 请求恢复模块及普通 Web 构建检查。本轮未发布到远端。

| 范围 | 基线与验收结果 |
|---|---|
| Web 测验与演示 | 基线两处浏览器断言失败，新增刷新重放用例与原失败项一起通过。演示四次工具调用及最终回答均成功，11 项回归通过，故障注入时进程非零退出。 |
| 作用域与偏好 | 同名知识点在全局面板保持两行，忽略 B 后 A 仍可推荐。201 字名称使用精确标识忽略。旧页清除由 200 变为 409，新设置与版本保持不变。只改难度后目标过期时间不变。 |
| 记忆与错题 | 2、3、4 个并发提交均成功并可重载。150 条合成记录、四个同时保存请求从四次各 39795 字节的替换变为一次，迟到写入单独落盘。错题解决失败重发后当日只计一次，未解决数由 1 变为 0。 |
| 聊天 | 空值、空白、截断全部返回 503，新提交轮次均为 0。模拟总计 120.5 秒的慢请求及重放，两次均为 200，主模型只调用一次。off 和 shadow 下 100 轮摘要格式化次数从 100 次降到 1 次。 |
| 数据库 | 本地临时 PostgreSQL 14.25 仅开放 Unix 套接字。冷启动生成 11 张业务表，在临时库移走并恢复聊天表，就绪检查依次为 200、503、200，期间存活检查为 200。另测缺列、受限角色、超时与只读探针。 |
| 后端 | Python 3.11，`python -m pytest -q --cov --cov-config=pyproject.toml --cov-report=term:skip-covered`，1972 项通过，17 项跳过，613 个子测试通过，含分支的总覆盖率 84.55%。Ruff 通过。最后补入普通 Web 缓存检查后重跑 8 项 CI 策略测试，全部通过。 |
| 前端 | Playwright 1.61.1，单 worker，本地缓存的 Chromium headless shell 1217。分批跑 135 项普通 Web 流程和 19 项面板、恢复相关流程，均通过。重试逻辑提取后重跑后一组通过。Web ESLint、生产构建以及 5 个预缓存资源检查通过。 |

### 范围与兼容边界

- 17 项跳过属于隔离运行的 graph_service 或 LightRAG 契约，当前验证环境未安装其独立依赖或设置专用数据库。发生一条 Starlette 关于 AnyIO 的弃用警告。未访问真实用户库、真实模型、远端流水线和独立版或 Android 测试。
- 本地 Chromium 构建号与 Playwright 默认的 1228 不同，数据库版本与 CI 的 PostgreSQL 15 不同。未做真实掉电、生产大规模并发、容器重建或长期压力测量。上述结果不能替代远端 CI。
- 清除请求需要同时持有两种版本和幂等键，旧 API 客户端须适配。旧版未带标记的测验收据只能按原摘要重放。部署前应确认 PG 角色具备初始化权限。详见 [配置说明](../../CONFIGURATION.md)。
- 本轮拆分弱点归并、快照协调、Web 待确认操作，保留 `services.memory` 公共入口。历史账本仍会增长，单次本地快照仍按完整存储规模写入。迁移和归档可在独立改动中继续拆分。详见 [架构说明](../../ARCHITECTURE.md)。
