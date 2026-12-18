# StudyLoop 记忆 v2 修复任务书

版本 2026-12-18，起点 `fdd5163f539d2ca10ef1cf40192dab1064155c9e`。执行对象为 Antigravity CLI，交付物包含修复代码、针对缺陷的回归测试、必要的行为说明与验证结果。下方保留原始审查证据和探针，编号 1–14 沿用审查报告。原复现结果均指修改前。

## 2026-12-18 实施与复核记录

Antigravity CLI 在基线提交的隔离副本上分批编辑，R6 分为概念归一化与策略回放两次执行。Codex 负责合并、校正调用链、补充跨批次测试和验收。下方原始审查与探针保留用于理解缺陷，里面显示的错误数字是修复前的结果。不要把探针直接当作新版本的通过条件，修复后某些原来成功返回的路径应当抛出受控错误。

| 批次 | 修改后可观察的行为 | 重点回归文件 |
|---|---|---|
| R1 | 持久化失败不能返回成功，清除偏好中断后可按原版本修复。单题重放校验会话、批改调用和原始观察时间。停机先停止接收新提交并等待已有任务，超时保留上份快照并记录可恢复的学习和批改操作。 | `tests/test_memory_r1_reliability.py` |
| R2 | 独立迁移完成标记消除首次访问顺序差异。来源写入前标记摘要失效，更新失败或重放后按来源代次校验重建。 | `tests/test_remediation_r2.py` |
| R3 | Adaptive 读取、续轮和恢复都检查控制状态。决策与控制版本绑定，未改变的决策可重用。网页将未触碰的默认值和主动选择分开记录，文档切换时阻止迟到响应覆盖当前表单。 | `tests/test_remediation_r3.py`、`frontend/e2e/remediation-r3.spec.js` |
| R4 | 画像计量包含白名单偏好和暂停状态。安全缩减空间不足时拒绝再次发送不完整结果。过期聊天持有者不能提交，续租需通过一致性检查。 | `tests/test_remediation_r4.py`、`tests/test_context_overflow.py` |
| R5 | 今日复习可通过服务端目标创建重练，已解决的题目仍可复测。连续答对的间隔由 1 天推进到 6 天。查询已确认的别名来源时，允许找到排在 200 条之外的旧错题。 | `tests/test_remediation_r5.py`、`tests/test_wrong_questions_http.py` |
| R6 | 同一文档内确认的别名在召回、复习、忽略、恢复和策略回放中生效。提供本人别名查询、登记、撤销接口及下一步建议面板。跳过建议不等于完成复习。 | `tests/test_remediation_r6_concepts.py`、`tests/test_remediation_r6_strategy.py`、`frontend/e2e/study-loop.spec.js` |
| R7 | 新聊天在同一事务保存轮次和前缀校验值。20 轮合成历史中检查点覆盖 17 轮时，模型视图只读 3 行未覆盖正文。工具事件修复向存储层传入 pending 过滤条件。 | `tests/test_remediation_r7.py` |

### 继续维护时的边界

- 配置和恢复说明位于 `docs/CONFIGURATION.md`。新产生的默认快照恢复文件与临时文件已从 Git 和 Docker 打包范围排除。自定义路径也应按学习数据保护。
- 旧聊天记录无前缀校验值、检查点损坏或需要重建时仍可能读取全部原始记录。本地保存快照仍遍历整个 Store，查询 pending 的测试计量的是修复逻辑收到的行数，不代表底层物理扫描量。掌握度、偏好和来源账本仍随使用增长。
- 原始题目已丢失的旧记录不能凭空复测。没有可核实题目概念时，推荐命中率保持未知。回放只描述已有记录之间的关系。
- 只使用合成数据、临时 SQLite、内存 Store 和模拟模型验证。没有迁移实际数据或启动部署，未连接真实 PostgreSQL。浏览器测试使用本机已有 Chromium 1217、模拟 API 和单 worker，范围为记忆、Dashboard、错题复测与相关答题恢复。

### 复核数据与代码范围

- 在 Git 归档的隔离副本中执行，校验了 588 个原有文件和 10 个新增源码或测试文件。44 个文件有实现、测试、配置说明或忽略规则改动，另有本任务书。旧方案、未跟踪的 uv.lock、真实数据和 Git 暂存区未修改。
- 后端使用现有虚拟环境，命令为 `python -B -m pytest -q --tb=short -p no:cacheprovider --cov --cov-config=pyproject.toml --cov-report=term:skip-covered`。最终 1851 通过、75 跳过、547 个子测试通过、2 条警告，总覆盖率 84.60%。另有 Ruff、语法和 diff 空白检查通过。跳过项包括未配置的 PostgreSQL、LightRAG 数据库和未安装的可选依赖。
- 第一次全套验证使用长暂停限速，两个毫秒级断言失败。缩短暂停周期后，两项单独验证和全套复跑均通过，没有放宽原始超时断言。Starlette 有一条弃用警告，另有一次 asyncio 资源清理告警。使用 `-W error::pytest.PytestUnraisableExceptionWarning` 重跑 `tests/test_learner_preferences.py` 的 5 项测试全部通过，第二条警告在该次未出现，根因尚未确认。
- 前端 `npm run lint` 和 `npm run build` 通过。使用单 worker、关闭失败重试，选择 `e2e/remediation-r3.spec.js`、`e2e/learner-memory.spec.js` 与 `e2e/study-loop.spec.js` 中记忆、错题、控制和答题恢复相关场景，共 21 项通过。浏览器来自本机已有的 1217 版本，未下载其他版本。
- 原合成场景复测中，暂停后的 Adaptive 决策参数为 mastery=None、weak_points=[]。偏好及控制连续两次写盘失败均返回错误，每项尝试保存两次。摘要故障后原件、全局和文档计数均为 2，均分为 0.5。旧画像两种读取顺序都得到 1 次学习和 0.7 掌握度。画像加入偏好后长文本样例由原来的 8256 字节变为 7618 字节，超窗保护样例保留完整评分。同事件异来源被拒绝，假时钟下过期提交返回 lease_expired。
- 此结果针对本地工作树。尚未提交、推送、全量浏览器验证、真实模型效果或真实数据库多进程验证。

## 实施顺序与验收

| 批次 | 编号 | 工作和完成标准 |
|---|---|---|
| R1 写入可靠性 | 2、12、5 | 先修偏好、控制的确认和重放，再校验单题事件来源，最后加入关闭屏障。快照持续失败时每次都报失败，恢复后同键恢复原结果且版本只增一次。关闭时不得把后台半成品当最终快照。 |
| R2 摘要与迁移 | 4、3 | 先迁移旧数据再读写摘要。热缓存、冷缓存、中断、迟到及重放后，原始回放和用户统计完全一致。 |
| R3 控制和偏好 | 1、7、8 | Adaptive 开始、续轮和重放遵守记忆控制。普通 Quiz、Agent、前端及恢复记录保持本次选择的优先级一致。切换文档不误写。 |
| R4 模型与聊天边界 | 10、11、13 | 最终工具字符串计量，必要工具结果不可被错误裁剪。普通聊天采用严格租约，过期或旧持有者不能提交。 |
| R5 复测 | 6 | 已解决的原错题可按到期项再次复测。以真实服务端来源推进间隔，禁止仅凭提示或前端自报过关。 |
| R6 概念与策略 | 9 | 把已确认别名接到实际召回、控制和排期，把真实决策与后续作答整理为回放输入。Dashboard 展示可跳过的下一步，策略观察不改变当前教学。 |
| R7 成本 | 14 | 优先消除每轮完整聊天读取、每次写入全历史工具事件扫描，测量热路径读取行数和字节。现有本地完整快照保留兼容，记录仍存的成本。 |

### 设计约束

1. 复用现有 Store、锁、认证、幂等、会话持有者验证和版本化兼容机制。新增数据应可从既有来源重建。禁止重置学习历史、删除材料、重算旧用户成绩并覆盖原件。禁止读取本地开发库、密钥和真实用户记录。
2. 用失败用例约束实现。不能通过删除断言、跳过已有用例、关闭故障检查、缩窄授权范围之外的功能来规避失败。每批新增可单独运行的小测试，固定时间和数据，覆盖服务端实际入口。回归优先包含原先能通过单模块测试的跨模块反例。
3. 改动文件按下方问题定位。可以补充同一调用链上的模型、路由、存储、UI、文档和测试。不要改依赖、锁文件、独立 Android 逻辑、部署配置或用户授权体系。禁止 commit、push、迁移真实数据、调用外部服务。执行者只改分派批次，其他改动保留。
4. 业务约定方面，未触碰的 Web 默认值允许使用偏好和掌握度；本次显式选择优先，其次文档声明、全局声明、原有自适应策略。旧客户端显式传值的兼容性保留。暂停个性化时不拿历史状态或旧推荐驱动新动作，原始历史仍可查看。恢复个性化不抹除先前的忽略记录。
5. 跨文档授权必须来自服务端。概念归并只使用用户确认的同文档关系，保留原件和拆分能力。无映射时准确保留旧语义。复测条目不依赖前端传入正确答案或未经核对的原错误 ID。摘要、画像投影和策略回放都不授予新的访问权。
6. 写入确认以落盘或后端完成为准；跨库未完成事项必须可重试，不能在重试中清掉更新的声明。超时关闭如果无法确认完成，显式报错并保留上次可靠快照。PG 的本地快照 no-op 继续有效。过期聊天租约使用锁内时钟判定，慢请求须有明确的续租或拒绝语义，已完成的请求仍可重放。
7. 最终验证由主执行人单独调度，使用隔离副本、临时数据目录、禁用 dotenv、串行单核低优先级运行。禁止自行启动全量测试、浏览器、构建、容器或多代理。记录测试命令、预期与实测、未通过项、跳过环境及交付范围，区分“已编码”和“已验证”。

### 每批交付和回退

- 首先列出当前失败用例，再说明改动点、保留行为、已测和未测场景。只允许前一批接口稳定后接入下一批，文件重叠时从最新副本继续。
- 最低验收为对应的新增回归和相关旧测试通过、无语法或静态检查错误。浏览器、真实 PG 或大规模性能基准未验证须单列，不能把模拟结果写成线上成效。
- 对新增状态保留旧读者或显式拒绝不兼容快照，禁止为兼容绕过校验。出现重大异常时停止相关写路径，保留未完成记录和证据，再修复重放。不得直接回滚到会忽略用户控制、覆盖新数据或重放写操作的路径。

---

# StudyLoop 记忆 v2 提交复核与修复验收单

审查范围为 `81e5627..fdd5163f539d2ca10ef1cf40192dab1064155c9e`，共 9 个提交、88 个文件、增加 19,960 行、删除 704 行。依据为 `docs/superpowers/plans/2026-12-13-memory-v2.md`，SHA-256 为 `d316e10f55ce2d890fbaf0cdfad47ac95ecd1df304311adc5c48a06524efd9b0`。行号均针对上述 HEAD。审核结论为需要修改。请优先处理 1–5，随后再验证默认产品路径。

以下“复现”均为隔离副本、合成记录和本地函数调用。模拟故障或拦截模型入口时特别注明。没有在线调用、生产数据、真实 PostgreSQL 或真实教学效果证据。未列出的行为没有因此获得验收。附录给出实际探针正文，便于编写正式回归用例。

## 一、建议阻断发布的问题

### 1. 暂停文档个性化后，Adaptive 仍把历史传给决策逻辑（F，复现）

- 位置在 `routers/adaptive.py:683–695,1047–1073`。两处直接读 `services/memory.py:810–818,888–905` 的原始 getter。普通 Quiz 已在 `services/session.py:124–140` 检查控制状态。
- 对同一用户、同一份 A.pdf，先写入掌握度 0 和“链式法则”，再暂停。普通 Quiz 返回 0.5 和空列表。拦截 Adaptive 开场 decide_next_step 得到 mastery=0.0、weak_points=['链式法则']。复现止于传参，未让模型生成题目。续轮与已有 pending 决策需一并核查。
- 统一给教学入口提供经过控制过滤的读取函数。保留原始记录查看。暂停或控制不可读时禁用历史推荐；忽略单点时仅移除对应点。重用旧决策前比较控制版本，避免从上轮报告、轨迹和缓存再次注入。
- 在 Adaptive start、submit、重放和旧 pending 上分别测暂停、读取失败、恢复、单点忽略。观察进入决策和实际出题函数的参数，要求受限哨兵均缺席，原始记录仍在。已有 `tests/test_memory_controls.py` 补跨入口测试。

### 2. 偏好和控制的失败重试会返回假成功，清除操作还能只完成一半（F，复现）

- 位置在 `services/learner_preferences.py:719–739,769–793,868–889,922–963`。先写状态与成功收据，后做持久化，发现同键重放便跳过保存。清除时控制库与声明库分两次更新。
- 让本地快照始终返回 False。偏好和控制均首次抛 RuntimeError，第二次同键返回 revision=1，保存总次数仍为 1。再模拟控制记录写完、删除偏好前中断，重试报告成功，英语偏好仍存在。
- 让收据携带 pending/complete 与目标版本，在同一个用户临界区按状态修复缺失步骤。重放不能再次应用已完成的业务变化，也不能跳过未确认的持久化。清除和偏好更新需核对被清除的偏好版本，旧重试不可清掉用户刚设置的新值。同键同体返回原成功结果，避免旧 revision 搭配重算的新 effective。
- 在保存失败、清除中断、响应丢失、并发更新、重启后各重试一次。持续失败不得返回成功。恢复后两个库及快照一致，业务版本只推进一次。PG 正常快照 no-op 仍合法。

### 3. 摘要失败后，原始历史与画像永久分歧的风险（H，复现）

- `services/memory.py:1138–1157` 在 brief 已存在时直接返回，`services/memory_summaries.py:416–439,461–467` 吞掉增量更新失败且没有让旧摘要失效。已有“干净”摘要被直接信任。
- 先答对一题并预热全局、文档摘要。第二题答错时仅让全局增量函数异常一次，随后正常重放第二次提交。原件为 2 次，两个计数均为 1，画像均分仍为 100%，正确结果应为 50%。这也可能影响 `services/memory.py:2342–2369` 的建议输入。
- 在保存来源前记录可恢复的无效状态或代次。重复提交遇到已有 brief 也要确认两个摘要都已应用。读取需要验证来源水位，重建冲突时重读新版本。冷缓存重建与首次追加也要覆盖。PG 不能仅依赖本地锁和先读后写模拟跨进程 CAS。
- 给 `tests/test_memory_read_cost.py` 加已预热后部分失败、重启、重复修复及冷缓存竞争。以全量回算为参考，校验计数、均分、最近窗口和题型 EMA。正常命中仍应避免扫描全部历史。

### 4. 老用户数据能否读到取决于首次访问顺序（H，复现）

- `services/memory_context.py:90–106` 可在迁移前创建空全局摘要。`services/memory.py:1360–1376` 把摘要存在视作已迁移。`routers/tutor.py:183` 是一个调用路径，Tutor 为可选功能。
- 两个等价旧账户都有一条旧会话、A 掌握度 0.7。先调 get_user_profile 得到 1 次和 0.7；先调 build_returning_context 再读画像得到 is_returning=False 和 None。原件仍在，不能称作物理数据丢失。
- 首次读摘要前执行幂等迁移，独立记录迁移进度和完成条件，不能用派生缓存代替迁移凭证。已产生的空摘要也需要可恢复。测试两种顺序、重启和半迁移，要求同一组原件得出相同结果。

### 5. 后台提交与停机快照之间没有等待关系（既有架构风险，缩短超时模拟）

- `services/memory.py:95,2174–2226` 中请求取消后最多等待 15 秒，随后提交可在后台继续。`main.py:174–187` 的关机流程没有等待这批提交。该模式已存在于父版本，新增的复习和摘要状态扩大了受影响面。
- 在语义更新前人为暂停，把取消等待缩短至 0.01 秒。此时执行相同快照保存函数，读到 error_log、session_briefs、session_sources，尚无 mastery 与 review_schedule。放行后掌握度才出现。这证明可拍到中间态，未模拟真实进程强杀或断电。
- 关机先停止接纳新提交，在最终快照前等待已开始的提交。超时要留下可恢复的 pending 信息并报告未完成，不能把文件级原子替换解释为整个学习事务完成。正式 Quiz/Adaptive 现有待写恢复能缓解部分风险，需单测其他没有持久化待办的入口。

## 二、用户能直接遇到的问题

### 6. 错题复习第二轮缺少可验证的完成入口（C，复现）

- `services/wrong_questions.py:55–62,141–148` 仅从未解决错题出题，`services/memory.py:1347` 排除已解决项。`services/srs.py:207–266` 需要可信原错题或 concept_target 才推进正确记录。当前生产代码未找到普通出题创建 concept_target 的路径。`frontend/src/pages/Dashboard.jsx:585–604` 只展示到期项。
- 首次答错，随后通过正式错题来源重练答对，错题本为 0，未来到期项仍有 1 条，streak=1、interval=1。再答对同一道普通题，排期不变。探针使用未来查询日查看排期，没有修改机器日期。
- 提供针对到期项的复测入口，持久保存服务端题号与目标映射。保留“没有证据不推进”，不能简单将 prompt 中出现的弱点全部算对。固定时钟跑错题→复测正确→再次到期→第二次正确，验证间隔变为 6 天，旁边未考点不变。独立碎片练习不受影响。

### 7. Web 默认值和掌握度会覆盖已保存偏好（F，前端静态与后端实测）

- `frontend/src/pages/Quiz.jsx:51–52,604–608,870–878` 始终携带 medium/choice 默认值。`frontend/src/state/quizRecovery.js:75–84` 重建请求未保留两个显式选择标记。客户端 `frontend/src/api/client.js:239–261` 虽支持标记，上游未提供。`services/session.py:167–207` 据此认定用户主动选择。
- 保存 hard/true_false，掌握度 0.1。按 Web 请求形状拦截 generate_question，实际传入 medium/choice 和 0.5。显式传两个 false 后虽变成 hard/true_false，数值仍为 0.25；`services/rag.py:60–62,98` 生成提示时优先采用数值。Agent 工具 `services/tools.py:653–677` 也未走完整的偏好解析。
- 从界面记录字段是否被用户主动改变，贯穿持久恢复、重放及请求比较。按本次选择、声明偏好、掌握度逐级决策，文本和数值由同一结果产生。用例覆盖默认未动、手选 medium、已保存 hard、恢复重试和 Agent 工具。

### 8. Dashboard 文档切换存在错写风险（F，静态发现）

- `frontend/src/pages/Dashboard.jsx:200–226,249–279,788–805,959–964` 未取消过期请求或检查序号，读取失败被忽略。选择 B 后，如果 A 的数据迟到，或 B 读取失败，表单可保留 A 的内容，保存却使用当前 prefDoc=B。用户级 revision 相同时不能靠 CAS 防止错写。
- 切换时禁用保存、清空旧状态，给读取和草稿请求绑定文档与序号。保存前核对响应作用域。模拟 B 先返回、A 后返回以及 B 失败，确认不能向 B 写入 A 的表单。此项未在浏览器复现。

### 9. 概念合并及教学策略回放的产品接入不完整（G/I，静态与合成复现）

- `services/concept_identity.py:173,310,417,499` 已有注册、合并、拆分与兼容读取，但生产学习调用链未使用这些函数。注册“DP→动态规划”后分别提交两条错题，弱点和到期队列都仍有两项。将身份解析接入观察、忽略、错误解决和调度读取，合并后按观察去重，撤销后可恢复。
- `services/learning_strategy.py:107` 的回放函数未找到生产调用。实际 `agents/adapt_agent.py:127,168` 决策还需与策略输入的概念、目标、后续观察对齐。`routers/user.py:204–227` 已提供下一计划和跳过 API，Web 客户端未找到消费入口。用真实业务形状的合成记录跑一条从决策到复测再到展示和跳过的集成测试，无后续记录时保留未知。

## 三、其他边界与成本

10. **A 的 8192 字节边界可突破，已复现。** `services/context_control.py:300–328` 检查完毕后，`services/tools.py:759–767` 又追加 explicit_preferences。用接口长度范围内的 167 字符文档标识与 10 条长 Unicode 弱点测得 8134 → 8256 字节。这是工具层合成边界，不代表文件系统能创建同长文件名。把新增字段纳入最终序列化计量，测真实返回值和截断标志。
11. **D 超窗重试可裁掉受保护的最新结果，已复现。** `services/context_control.py:1048,1061,1236–1247` 与 `services/llm.py:288–322`。使用与超窗处理相同的缩减目标，显式保护的 grade_answer 从含成绩的 JSON 变为只含工具名、ok 和 omitted_for_budget 的占位符。原始绑定仍在，重试模型却看不到分数或错点。aggressive 模式也保留必要结果，容纳不了则受控失败。此路径依赖 enforce，默认 off。
12. **B3 的碰撞校验不完整，存储层复现。** `services/memory.py:1874–1891,1994–2028`。复用相同 event_id 与评分正文，修改逻辑会话、grade_call_id 和观察时间，存储函数仍回放旧成功。上层通常生成独立 UUID，未证明正常客户端能制造碰撞。将不可变来源绑定到带版本的摘要，旧事件单列兼容，补同 ID 异来源回归。
13. **E 租约过期与接管语义需明确。** `services/chat_history.py:690–703` 读取了过期时间但未参与完成判断。使用临时 SQLite 假时钟，过期时间 130，在 199 且无人接管时仍可提交 revision 1。已有新持有者时有 token 检查，未发现可覆盖新持有者的证据。若承诺到期即失效，提交前用锁内当前时间验证并支持续租；若仅表示可接管，在契约和测试中写清。
14. **有界输出没有解决全部读写成本。** `services/chat_history.py:912–920` 每次按整个会话取回原文，`routers/chat.py:48–88` 维护摘要时又取全量。`services/memory.py:1566–1572,1945–1947` 仍读取带历史账本的状态、扫描所有单题事件找 pending。`services/memory_persist.py:64–124` 本地写入仍生成全量快照。先按实际字节、扫描行和历史长度测量，再考虑检查点后增量读取、独立待处理索引和精简热记录。没有测量大规模延迟，也未将这些路径归因于用户电脑风扇情况。

## 四、验证范围与结论边界

- 复用上次同一提交隔离副本的测试日志。后端 1803 passed、75 skipped、1 warning、534 subtests passed，分支覆盖配置下整体 84.53%。Ruff 通过，前端构建日志显示成功，lint 日志无报错，未另保存 lint 子命令退出码。提交范围 git diff --check 通过。
- 前端只选择了 learner-memory.spec.js 和 study-loop.spec.js。116 条均缺少 chromium_headless_shell-1228 可执行文件，浏览器未启动，不能据此判断页面通过或失败。真实 PG 未验证。
- 本轮恢复仅做低负载静态检查和三个单进程合成探针，固定在一个逻辑核、低优先级并间歇运行。未重新跑全量测试、浏览器、构建、模型或远程服务。项目工作树没有修改。未直接读取风扇转速。
- 正向结果包括数学与生物同时有记录时 A 的普通文档画像工具只返回“链式法则”，普通 Quiz 暂停时清空推荐，正规错题重练能够首次推进排期。以上三点不能代替跨入口回归。

## 附录 · 合成探针正文

这些是本次实际使用的独立 Python 片段，供转写成回归测试。每段均在不包含本机数据和 .env 的同版本 git archive 临时副本中以独立进程执行。使用已安装依赖、全新临时 HOME/TMPDIR、禁用 dotenv、不调用外部网络和真实数据库，数据库和快照全部指向临时目录。不能在包含真实学习数据的工作目录直接运行。附录没有包含外层节流器，若需在本机复核，保持单核低优先级并逐个执行。

### 探针 1

```python
import runpy,asyncio,json,sys
from unittest.mock import AsyncMock,patch
from types import SimpleNamespace
conf=runpy.run_path('tests/conftest.py')
from services import memory as m, memory_summaries as ms, learner_preferences as lp, session as quiz, tools
from routers import adaptive
from models.session import SessionStartRequest
from models.adaptive_session import AdaptiveStartRequest
t=runpy.run_path('tests/test_memory_lifecycle.py')
report,question=t['report'],t['question']
async def check():
 u,d='case1','A.pdf'
 await m.commit_learning_memory(u, report('A1',wrong=True,point='链式法则'),d,questions=[question()])
 await m.commit_learning_memory(u, report('B1',wrong=True,point='细胞膜'),'B.pdf',questions=[question()])
 print('normal scoped tool',json.loads(await tools._get_user_profile(u,d))['weak_points'])
 await lp.update_memory_controls(u,expected_revision=0,pause_document_id=d,idempotency_key='pause1234')
 print('paused quiz',await quiz.adaptive_generation_params(u,d,'medium'))
 dec=AsyncMock(side_effect=RuntimeError('intercept'))
 with patch.object(adaptive,'decide_next_step',dec):
  try: await adaptive._opening_state(AdaptiveStartRequest(user_id=u,document_id=d,goal='复习'),'adaptive_test')
  except RuntimeError: pass
  print('paused adaptive',dec.await_args.kwargs)
 for name,func,kwargs in [('preference',lp.update_declared_preferences,dict(scope='global',document_id=None,set_preferences={'language':'en'})),('controls',lp.update_memory_controls,dict(pause_document_id='A'))]:
  save=AsyncMock(return_value=False)
  with patch.object(m,'persist_memory_snapshot',save):
   for i in range(2):
    try:
     r=await func(name,expected_revision=0,idempotency_key='test-retry-1',**kwargs)
     print(name,i,'success revision',r['revision'],'flushes',save.await_count)
    except Exception as e:print(name,i,type(e).__name__,'flushes',save.await_count)
 u='pref'
 await lp.update_declared_preferences(u,scope='document',document_id=d,expected_revision=0,set_preferences={'difficulty':'hard','question_type':'true_false'})
 await m.update_mastery(u,d,0.1)
 for opts in [dict(difficulty='medium',type='choice'),dict(difficulty='medium',type='choice',difficulty_explicit=False,type_explicit=False)]:
  g=AsyncMock(side_effect=RuntimeError('capture'))
  with patch.object(quiz,'_ensure_document_available',AsyncMock()),patch.object(quiz,'generate_question',g):
   try:await quiz.prepare_session(SessionStartRequest(user_id=u,document_id=d,description='test',**opts))
   except RuntimeError:pass
  print('quiz',opts,'generation args',g.await_args.args[3:5], g.await_args.kwargs['difficulty_score'])
 u='sum'
 await m.commit_learning_memory(u,report('1'),d,questions=[question()])
 print('warmup count',await m.get_user_session_count(u),await m.get_user_session_count(u,d))
 with patch.object(ms,'_apply_brief_to_global_sync',side_effect=RuntimeError('once')):
  await m.commit_learning_memory(u,report('2',wrong=True),d,questions=[question()])
 await m.commit_learning_memory(u,report('2',wrong=True),d,questions=[question()])
 print('after fault + replay actual/global/doc/avg',len(await m.get_session_briefs(u,d)),await m.get_user_session_count(u),await m.get_user_session_count(u,d),(await m.get_user_profile(u))['average_correct_rate'])
asyncio.run(check())
```

### 探针 2

```python
import runpy,asyncio,json,sys
from unittest.mock import AsyncMock,patch
from types import SimpleNamespace
conf=runpy.run_path('tests/conftest.py')
from services import memory as m, memory_summaries as ms, learner_preferences as lp, session as quiz, tools
from routers import adaptive
from models.session import SessionStartRequest
from models.adaptive_session import AdaptiveStartRequest
t=runpy.run_path('tests/test_memory_lifecycle.py')
report,question=t['report'],t['question']
from services import context_control as cc,srs,wrong_questions as wq,concept_identity as ci
from services.chat_history import ChatHistoryStore,chat_request_digest
from datetime import date,timedelta
import tempfile,os
async def check():
 u,d='quiz2','A.pdf'
 await m.commit_learning_memory(u,report('wrong',wrong=True,point='链式法则'),d,questions=[question()])
 quiz0=await wq.prepare_repractice_session(d,u)
 prov=wq.build_repractice_provenance(quiz0)
 await m.commit_learning_memory(u,report(quiz0.session_id),d,questions=quiz0.questions,session_origin='wrong_question',question_provenance=prov)
 at=date.today()+timedelta(days=2)
 print('next due',await srs.get_due_review_items(u,d,today=at),'bank count',len((await wq.get_wrong_questions(d,u)).entries))
 await m.commit_learning_memory(u,report('standard2'),d,questions=[question()])
 print('after right standard',await srs.get_due_review_items(u,d,today=at))
 u='alias'
 await ci.register_confirmed_alias(u,document_id=d,canonical_name="动态规划",alias_text="DP")
 for k,point in enumerate(['DP','动态规划']):
  await m.commit_learning_memory(u,report('alias'+str(k),wrong=True,point=point),d,questions=[question()])
 print('after confirmed alias weak',await m.get_weak_points(u,d),'due',await srs.get_due_reviews(u,d,today=at))
 u='clear1'
 await lp.update_declared_preferences(u,scope='global',document_id=None,expected_revision=0,set_preferences={'language':'en'})
 old=m.mutate_bank_state
 async def mock_mutate(user,bank,fn):
  if bank==lp.DECLARED_PREFERENCES_BANK:raise RuntimeError("crash")
  return await old(user,bank,fn)
 param=dict(expected_revision=0,clear_explicit_preferences_scope="all",idempotency_key='clearkey01')
 with patch.object(m,'mutate_bank_state',mock_mutate):
  try:await lp.update_memory_controls(u,**param)
  except RuntimeError:pass
 r=await lp.update_memory_controls(u,**param)
 print('after interrupted clear retry',r['revision'],(await lp.resolve_effective_preferences(u))['explicit_global'].keys())
 u='size'
 pts=[str(i)+'😊'*159 for i in range(10)]
 rows=[{'point':p,'document_id':'tmp'} for p in pts]
 prefs={'language':'bilingual','example_language':'typescript','explanation_style':'step_by_step'}
 for i in range(2,230):
  d='📗'*i+'.pdf'
  for row in rows:row['document_id']=d
  view=cc.project_learner_profile({'user_id':u,'topic_mastery':{d:0.3}},user_id=u,document_id=d,scoped_weak_points=rows)
  size=len(cc.serialize_tool_json(view).encode())
  if 8130<size<=8192:
   await m.update_mastery(u,d,.3)
   await m.append_weak_points(u,pts,d)
   await lp.update_declared_preferences(u,scope='global',document_id=None,expected_revision=0,set_preferences=prefs)
   raw=await tools._get_user_profile(u,d)
   print('profile API valid document length',len(d),'bytes before',size,'after',len(raw.encode()))
   break
 policy=cc.ContextPolicy.create(capability='chat',provider_identity='local',model='test',context_window_tokens=8192,mode='enforce')
 messages=[{'role':'user','content':'review'},{'role':'assistant','content':None,'tool_calls':[{'id':'c1','type':'function','function':{'name':'grade_answer','arguments':'{}'}}]},{'role':'tool','tool_call_id':'c1','content':json.dumps({'score':0,'knowledge_gap':'chain rule','feedback':'d'*2000})}]
 args=dict(policy=policy,protected_call_ids=frozenset(['c1']))
 v1=cc.prepare_model_context(messages,**args)
 v2=cc.prepare_model_context(messages,aggressive=True,target_budget=max(1,v1.estimated_input_tokens-max(256,v1.estimated_input_tokens//4)),**args)
 print('overflow protected',v1.estimated_input_tokens,v2.estimated_input_tokens,'body',v2.messages[-1]['content'][:100])
 clock=[100.]
 store=ChatHistoryStore(sqlite_path=os.path.join(tempfile.gettempdir(),'probe.sqlite3'),lease_seconds=30.,clock=lambda:clock[0])
 digest=chat_request_digest('t','c','test')
 decision=await store.claim_turn('t','c','example1',digest)
 clock[0]=199.
 print('expired turn, no takeover: expiry / now / committed',decision.claim.expires_at,clock[0],await store.complete_turn(decision.claim,'test','ok'))
asyncio.run(check())
```

### 探针 3

```python
import asyncio,json,runpy,tempfile,os
from unittest.mock import patch,AsyncMock
conf=runpy.run_path('tests/conftest.py')
from services import memory as m,memory_context as mc, memory_persist as mp
t=runpy.run_path('tests/test_memory_lifecycle.py')
report,question=t['report'],t['question']
async def check():
 for u in ('profile_first','return_first'):
  m.store.put(('users',u,'profile'),'profile',{'topic_mastery':{'A':.7},'weak_points':['legacy-point']})
  m.store.put(('users',u,'sessions'),'legacy1',{'session_id':'legacy1','correct_rate':.7,'document_id':'A','date':'2026-12-17'})
  if u=='return_first': print('returning',await mc.build_returning_context(u,'A'))
  prof=await m.get_user_profile(u)
  print(u, prof and (prof['total_sessions'],prof['topic_mastery']))
 args=dict(user_id='user',document_id='A',score=.5,gaps=['abc'],event_id='tge_123',grade_digest='a'*64)
 for ix in (1,2):
  try: print('same event / different source',ix,await m.commit_tool_grade_event(**args,observed_at=f'2026-12-1{ix}T03:00:00',logical_session_id=f'session{ix}',grade_call_id=f'c{ix}'))
  except Exception as e: print(type(e).__name__)
 u='autoflush'
 entered=asyncio.Event(); allow=asyncio.Event()
 orig=m.update_semantic_memory
 async def slow(*args,**kwargs):
  entered.set();await allow.wait();return await orig(*args,**kwargs)
 with patch.object(m,'update_semantic_memory',slow),patch.object(m,'_MEMORY_COMMIT_CANCEL_DRAIN_TIMEOUT_SECONDS',0.01):
  task=asyncio.create_task(m.commit_learning_memory(u,report('case',wrong=True), 'A', questions=[question()]))
  await asyncio.wait_for(entered.wait(),1.)
  task.cancel()
  try: await task
  except asyncio.CancelledError: pass
  await mp.persist_snapshot()
  with open(os.environ['MEMORY_SNAPSHOT_PATH']) as snap: print('snapshot while background active',len(m._BACKGROUND_MEMORY_COMMITS),[rec['ns'][-1] for rec in json.load(snap)['items'] if u in rec['ns']])
  allow.set()
  await asyncio.gather(*m._BACKGROUND_MEMORY_COMMITS)
 print('after wait, mastery',await m.get_mastery(u,'A'))
asyncio.run(check())
```
