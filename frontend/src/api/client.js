/**
 * API Client — StudyLoop 后端请求封装
 *
 * 开发环境：VITE_API_URL 未设置 → /api，由 Vite 反代到本地后端
 * Docker 环境：VITE_API_URL=/api → 由 Nginx 反代到后端
 */

import { mergeTutorThreads } from '../state/tutorCoaching'

const BASE_URL = import.meta.env.VITE_API_URL || '/api'
const REQUEST_ID_PATTERN = /^req_[0-9a-f]{32}$/
const TRACE_ID_PATTERN = /^trc_[0-9a-f]{32}$/
const TOKEN_KEY = 'studyloop.auth.token'

// 浏览器禁止存储时（部分隐私模式、站点数据被禁用）令牌只能留在内存里：
// 本页面内照常可用，刷新或关闭后就没了。
let memoryToken = ''

function readStoredToken() {
  try {
    return globalThis.localStorage?.getItem(TOKEN_KEY) || ''
  } catch {
    return ''
  }
}

// 后端设置 STUDYLOOP_AUTH_TOKEN 后，所有业务端点都要求 Bearer 令牌。
// 没配置时后端是匿名模式，这里读不到令牌就什么都不加，行为不变。
// 先读本机存储，读不到再用内存里的那份。
export function readAuthToken() {
  return readStoredToken() || memoryToken
}

/**
 * 保存令牌（传空字符串则清除）。内存里总会留一份，本页面内的请求都能带上；
 * 返回值表示本机存储里是否真的存下了：false 意味着刷新后需要重新输入。
 */
export function writeAuthToken(token) {
  const value = (token || '').trim()
  memoryToken = value
  try {
    if (value) globalThis.localStorage?.setItem(TOKEN_KEY, value)
    else globalThis.localStorage?.removeItem(TOKEN_KEY)
  } catch {
    // 写不进去：只剩内存里那份，由下面的读回检查告诉调用方。
  }
  return readStoredToken() === value
}

function withAuth(options = {}) {
  const token = readAuthToken()
  if (!token) return options
  return {
    ...options,
    headers: { ...(options.headers || {}), Authorization: `Bearer ${token}` },
  }
}

function responseRequestId(response, body = null) {
  const headerValue = response?.headers?.get?.('X-Request-ID')
  const bodyValue = body && typeof body === 'object' ? body.request_id : null
  return [headerValue, bodyValue].find(
    value => typeof value === 'string' && REQUEST_ID_PATTERN.test(value),
  ) || null
}

// 后端回 401 时广播一次，由访问令牌界面接住并让用户填写令牌。
// 放在 apiError 里是因为所有请求路径的失败都从这里过。
export const UNAUTHORIZED_EVENT = 'studyloop:unauthorized'

function notifyUnauthorized() {
  try {
    globalThis.dispatchEvent?.(new CustomEvent(UNAUTHORIZED_EVENT))
  } catch {
    // 没有 window 的环境（单元测试、SSR）里没有界面可通知，忽略即可。
  }
}

function apiError(response, body, fallback) {
  if (response?.status === 401) notifyUnauthorized()
  const rawMessage = body?.detail || body?.error || fallback
  const message = typeof rawMessage === 'string' ? rawMessage : fallback
  const requestId = responseRequestId(response, body)
  const error = new Error(
    requestId ? `${message}（请求编号：${requestId}）` : message,
  )
  error.status = response?.status
  error.code = body?.code
  error.reason = body?.reason
  error.requestId = requestId
  return error
}

export function createIdempotencyKey() {
  const cryptoApi = globalThis.crypto
  if (typeof cryptoApi?.randomUUID === 'function') {
    return cryptoApi.randomUUID()
  }
  if (typeof cryptoApi?.getRandomValues !== 'function') {
    throw new Error('当前浏览器无法生成安全请求标识，请升级浏览器后重试')
  }

  const bytes = cryptoApi.getRandomValues(new Uint8Array(16))
  bytes[6] = (bytes[6] & 0x0f) | 0x40
  bytes[8] = (bytes[8] & 0x3f) | 0x80
  const hex = Array.from(bytes, byte => byte.toString(16).padStart(2, '0'))
  return [
    hex.slice(0, 4).join(''),
    hex.slice(4, 6).join(''),
    hex.slice(6, 8).join(''),
    hex.slice(8, 10).join(''),
    hex.slice(10, 16).join(''),
  ].join('-')
}

export function isTerminalExecutionError(error) {
  return error?.status === 410
    || error?.code === 'side_effect_ambiguous'
    || (
      error?.code === 'idempotency_conflict'
      && error.reason !== 'in_progress'
    )
}

function responseTraceId(response) {
  const headerValue = response?.headers?.get?.('X-StudyLoop-Trace-ID')
  return typeof headerValue === 'string' && TRACE_ID_PATTERN.test(headerValue)
    ? headerValue
    : null
}

/**
 * 通用请求封装，自动处理错误
 */
async function request(path, options = {}, onTraceId = null) {
  const res = await fetch(`${BASE_URL}${path}`, withAuth(options))
  onTraceId?.(responseTraceId(res))

  if (!res.ok) {
    const body = await res.json().catch(() => ({}))
    throw apiError(res, body, `请求失败 (${res.status})`)
  }

  return res.json()
}

/** 上传文档（multipart/form-data） */
export async function uploadDocument(file) {
  const formData = new FormData()
  formData.append('file', file)

  return request('/documents/upload', {
    method: 'POST',
    body: formData,
  })
}

/**
 * 模型服务配置自检：只列模型目录，不生成、不嵌入，后端缓存 30 秒。
 * 配置有问题时后端用 503 返回同样结构的结果——那是答案而不是故障，
 * 所以 200 和 503 都读正文，其余状态才按错误处理。
 */
export async function getProviderHealth() {
  const res = await fetch(`${BASE_URL}/health/providers`, withAuth())
  if (res.status !== 200 && res.status !== 503) {
    const body = await res.json().catch(() => ({}))
    throw apiError(res, body, `请求失败 (${res.status})`)
  }
  return res.json()
}

/** 内置示例材料（纯文本），由页面包装成 File 后走普通上传流程。 */
export async function getSampleDocument() {
  return request('/documents/sample')
}

/** 获取文档列表 */
export async function getDocuments({ signal } = {}) {
  return request('/documents', { signal })
}

/** 删除文档 */
export async function deleteDocument(documentId) {
  return request(`/documents/${encodeURIComponent(documentId)}`, {
    method: 'DELETE',
  })
}

/* ═══════════════════════════════════════════════════════════════════
   Learning Path
   ═══════════════════════════════════════════════════════════════════ */

/** 生成 AI 学习路径 */
export async function generateLearningPath(documentId) {
  return request(`/learning-path/${encodeURIComponent(documentId)}`, {
    method: 'POST',
  })
}

/** 创建可跨刷新恢复的学习路径资源。 */
export async function createLearningPathResource({
  document_id,
  user_id = 'default_user',
  idempotency_key,
  signal,
}) {
  return request('/learning-paths', {
    method: 'POST',
    signal,
    headers: {
      'Content-Type': 'application/json',
      ...(idempotency_key ? { 'Idempotency-Key': idempotency_key } : {}),
    },
    body: JSON.stringify({ document_id, user_id }),
  })
}

/** 读取服务端持久化的学习路径资源。 */
export async function getLearningPathResource(
  learningPathId,
  { signal } = {},
) {
  return request(`/learning-paths/${encodeURIComponent(learningPathId)}`, {
    signal,
  })
}

/** 读取默认用户最近创建的学习路径；没有记录时返回 null。 */
export async function getCurrentLearningPathResource(
  documentId = null,
  { signal } = {},
) {
  const query = documentId
    ? `?${new URLSearchParams({ document_id: documentId })}`
    : ''
  return request(`/learning-paths/current${query}`, { signal })
}

/* ═══════════════════════════════════════════════════════════════════
   Quiz Session
   ═══════════════════════════════════════════════════════════════════ */

/** 开始答题会话 */
export async function startSession({
  document_id,
  description,
  count,
  difficulty,
  type,
  difficulty_explicit,
  type_explicit,
  user_id,
  learning_path_source,
  idempotency_key,
  signal,
}) {
  return request('/session/start', {
    method: 'POST',
    signal,
    headers: {
      'Content-Type': 'application/json',
      ...(idempotency_key ? { 'Idempotency-Key': idempotency_key } : {}),
    },
    body: JSON.stringify({
      document_id,
      description,
      count,
      difficulty,
      type,
      user_id,
      ...(typeof difficulty_explicit === 'boolean' ? { difficulty_explicit } : {}),
      ...(typeof type_explicit === 'boolean' ? { type_explicit } : {}),
      ...(learning_path_source ? { learning_path_source } : {}),
    }),
  })
}

/** 获取浏览器安全的会话快照，用于刷新与跨页面恢复 */
export async function getSessionSnapshot(sessionId, { signal } = {}) {
  return request(`/session/${encodeURIComponent(sessionId)}`, { signal })
}

/** 提交单题答案 */
export async function submitAnswer(sessionId, {
  answer,
  question_index,
  idempotency_key,
  signal,
}) {
  return request(`/session/${encodeURIComponent(sessionId)}/answer`, {
    method: 'POST',
    signal,
    headers: {
      'Content-Type': 'application/json',
      ...(idempotency_key ? { 'Idempotency-Key': idempotency_key } : {}),
    },
    body: JSON.stringify({ answer, question_index }),
  })
}

/** 获取答题结果 */
export async function getSessionResult(sessionId, { signal } = {}) {
  return request(`/session/${encodeURIComponent(sessionId)}/result`, { signal })
}

/** AI 批改 */
export async function gradeSession(sessionId, { signal } = {}) {
  return request(`/session/${encodeURIComponent(sessionId)}/grade`, { method: 'POST', signal })
}

/* ═══════════════════════════════════════════════════════════════════
   碎片练习（题卡 + 间隔重复）
   ═══════════════════════════════════════════════════════════════════ */

/** 手机本地的"今天"（YYYY-MM-DD）。到期和连续天数按学习者所在地的日期算。 */
export function localDateString(now = new Date()) {
  const year = now.getFullYear()
  const month = String(now.getMonth() + 1).padStart(2, '0')
  const day = String(now.getDate()).padStart(2, '0')
  return `${year}-${month}-${day}`
}

// 不依赖服务器的独立版本把题卡和进度放在手机本地，由它提供一个本地实现来代替 HTTP。
// 没设置时下面四个函数照常请求后端。
let practiceTransport = null

/**
 * 让碎片练习的四个请求改走本地实现：transport 需要提供 getToday、buildDeck、
 * startSession、submitReview，参数和返回形状与对应的 HTTP 接口一致，出错时抛出带
 * status 和 message 的 Error。传 null 恢复为请求后端。
 */
export function setPracticeTransport(transport) {
  practiceTransport = transport || null
}

/** 今日概览：到期数、新题数、今日已答、连续天数、每份材料的题卡状态。 */
export async function getPracticeToday({ signal } = {}) {
  if (practiceTransport) return practiceTransport.getToday({ localDate: localDateString() })
  const query = new URLSearchParams({ local_date: localDateString() })
  return request(`/practice/today?${query}`, { signal })
}

/** 为一份材料生成（或继续生成）题卡。后台执行，立即返回这份材料的题卡状态。 */
export async function buildPracticeDeck(documentId, { signal } = {}) {
  if (practiceTransport) {
    return practiceTransport.buildDeck({ documentId, localDate: localDateString() })
  }
  return request('/practice/decks/build', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ document_id: documentId, local_date: localDateString() }),
    signal,
  })
}

/**
 * 取一组题卡：到期复习在前，不够再补新题。不调用模型，立即返回。
 * 返回的每张卡带 answer_index 和解析，答题时本地即可判对错。
 */
export async function startPracticeSession({
  count = 5,
  documentId = null,
  signal,
} = {}) {
  if (practiceTransport) {
    return practiceTransport.startSession({ count, documentId, localDate: localDateString() })
  }
  return request('/practice/sessions', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      count,
      document_id: documentId,
      local_date: localDateString(),
    }),
    signal,
  })
}

/**
 * 上报一次作答。reviewId 由客户端生成，同一个 reviewId 重发不会重复计分，
 * 所以断网后可以放心重试。retry=true 表示本组内答错后的再做一遍，不改变复习安排。
 */
export async function submitPracticeReview({
  reviewId,
  sessionId = null,
  cardId,
  selectedIndex,
  retry = false,
  localDate = localDateString(),
  signal,
}) {
  if (practiceTransport) {
    return practiceTransport.submitReview({
      reviewId,
      sessionId,
      cardId,
      selectedIndex,
      retry,
      localDate,
    })
  }
  return request('/practice/reviews', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      review_id: reviewId,
      session_id: sessionId,
      card_id: cardId,
      selected_index: selectedIndex,
      retry,
      local_date: localDate,
    }),
    signal,
  })
}

/* ═══════════════════════════════════════════════════════════════════
   Dashboard
   ═══════════════════════════════════════════════════════════════════ */

/** 用户画像（语义记忆：掌握度 + 薄弱知识点） */
export async function getUserProfile(userId = 'default_user') {
  return request(`/user/${encodeURIComponent(userId)}/profile`)
}

/** 学习历史（情节记忆：会话摘要列表） */
export async function getUserSessions(userId = 'default_user') {
  return request(`/user/${encodeURIComponent(userId)}/sessions`)
}

/** 模型用量：服务商返回的 token 数，按功能归类；不估算金额。 */
export async function getModelUsage() {
  return request('/usage')
}

/** 今天该复习的知识点。调度早就在跑，这里只是把它读出来给人看。 */
export async function getDueReviews(userId = 'default_user') {
  return request(`/user/${encodeURIComponent(userId)}/reviews/due`)
}

/** 读取当前生效的学习偏好、来源标签与版本号。 */
export async function getMemoryPreferences(
  userId = 'default_user',
  { documentId = null, signal } = {},
) {
  const query = documentId
    ? `?${new URLSearchParams({ document_id: documentId })}`
    : ''
  return request(`/user/${encodeURIComponent(userId)}/memory/preferences${query}`, { signal })
}

/** 从用户主动粘贴的一句话生成未保存的偏好草稿（绝不自动落盘）。 */
export async function parseMemoryPreferenceDraft(
  sentence,
  userId = 'default_user',
  { signal } = {},
) {
  return request(`/user/${encodeURIComponent(userId)}/memory/preferences/draft`, {
    method: 'POST',
    signal,
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ sentence }),
  })
}

/** 按作用域和版本 CAS 保存显式学习偏好。 */
export async function updateMemoryPreferences(
  {
    scope = 'global',
    document_id = null,
    expected_revision = 0,
    set_preferences = {},
    unset_keys = [],
    expires_at = null,
    goal_plan,
    idempotency_key,
  },
  userId = 'default_user',
) {
  return request(`/user/${encodeURIComponent(userId)}/memory/preferences`, {
    method: 'PUT',
    headers: {
      'Content-Type': 'application/json',
      ...(idempotency_key ? { 'Idempotency-Key': idempotency_key } : {}),
    },
    body: JSON.stringify({
      scope,
      document_id,
      expected_revision,
      set_preferences,
      unset_keys,
      expires_at,
      ...(goal_plan ? { goal_plan } : {}),
    }),
  })
}

/** 查看当前文档（或全局）的有界学习记忆说明与控制状态。 */
export async function getMemoryOverview(
  userId = 'default_user',
  { documentId = null, signal } = {},
) {
  const query = documentId
    ? `?${new URLSearchParams({ document_id: documentId })}`
    : ''
  return request(`/user/${encodeURIComponent(userId)}/memory${query}`, { signal })
}

/** 更新记忆控制（暂停/恢复个性化、忽略/恢复弱点、清除主动偏好），保留原始历史。 */
export async function updateMemoryControls(
  {
    expected_revision = 0,
    expected_preference_revision = undefined,
    pause_document_id = null,
    resume_document_id = null,
    ignore_weak_points = [],
    restore_weak_points = [],
    clear_explicit_preferences_scope = null,
    clear_document_id = null,
    idempotency_key,
  },
  userId = 'default_user',
) {
  const payload = {
    expected_revision,
    pause_document_id,
    resume_document_id,
    ignore_weak_points,
    restore_weak_points,
    clear_explicit_preferences_scope,
    clear_document_id,
  }
  if (
    clear_explicit_preferences_scope != null
    && expected_preference_revision != null
  ) {
    payload.expected_preference_revision = expected_preference_revision
  }
  return request(`/user/${encodeURIComponent(userId)}/memory/controls`, {
    method: 'PUT',
    headers: {
      'Content-Type': 'application/json',
      ...(idempotency_key ? { 'Idempotency-Key': idempotency_key } : {}),
    },
    body: JSON.stringify(payload),
  })
}

/** 只读观察版下一步学习计划（最多 3 项，不影响当前自动出题）。 */
export async function getNextStepPlan(
  userId = 'default_user',
  { documentId = null, signal } = {},
) {
  const query = documentId
    ? `?${new URLSearchParams({ document_id: documentId })}`
    : ''
  return request(`/user/${encodeURIComponent(userId)}/memory/next-plan${query}`, { signal })
}

/** 跳过下一步学习计划中的某一项，跳过后不自动复活。 */
export async function skipNextStepPlanItem(
  { item_id, document_id = null },
  userId = 'default_user',
) {
  return request(`/user/${encodeURIComponent(userId)}/memory/next-plan/skip`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ item_id, document_id }),
  })
}

/** 只读观察版策略回放统计与轨迹（基于用户自己的真实决策与作答）。 */
export async function getStrategyReplay(
  userId = 'default_user',
  { documentId = null, limit = 20, signal } = {},
) {
  const params = new URLSearchParams()
  if (documentId) params.set('document_id', documentId)
  if (limit) params.set('limit', String(limit))
  const query = params.toString() ? `?${params}` : ''
  return request(`/user/${encodeURIComponent(userId)}/memory/strategy-replay${query}`, { signal })
}

/** 错题本。身份由后端从 Authorization 头解析，这里不再自报 user_id。 */
export async function getWrongQuestions(documentId) {
  return request(`/wrong-questions/${encodeURIComponent(documentId)}`)
}

/** 用当前文档的持久错题创建一轮重练会话（可选指定到期复习目标） */
export async function startWrongQuestionPractice(
  documentId,
  idempotencyKey,
  { signal, dueTargetId = null, variant = false } = {},
) {
  const headers = {
    ...(idempotencyKey ? { 'Idempotency-Key': idempotencyKey } : {}),
    ...(dueTargetId ? { 'Content-Type': 'application/json' } : {}),
  }
  return request(
    `/wrong-questions/${encodeURIComponent(documentId)}/practice`,
    {
      method: 'POST',
      signal,
      headers,
      ...(dueTargetId ? { body: JSON.stringify({ due_target_id: dueTargetId, ...(variant ? { variant: true } : {}) }) } : {}),
    },
  )
}

/* ═══════════════════════════════════════════════════════════════════
   AI Grading & Report
   ═══════════════════════════════════════════════════════════════════ */

/** 学习评估报告 */
export async function generateReport(sessionId, { signal } = {}) {
  return request(`/session/${encodeURIComponent(sessionId)}/report`, { method: 'POST', signal })
}

/* ═══════════════════════════════════════════════════════════════════
   Autonomous Agent（bounded ReAct + HITL）
   ═══════════════════════════════════════════════════════════════════ */

/** 启动 autonomous agent（首次提问） */
export async function runAutonomous({
  query,
  user_id = 'default_user',
  document_id = null,
  knowledge_base_id = null,
  grounding_required = false,
  web_enabled = false,
  idempotency_key,
  signal,
  onTraceId,
}) {
  return request('/agent/autonomous', {
    method: 'POST',
    signal,
    headers: {
      'Content-Type': 'application/json',
      ...(idempotency_key ? { 'Idempotency-Key': idempotency_key } : {}),
    },
    body: JSON.stringify({
      query,
      user_id,
      document_id,
      knowledge_base_id,
      grounding_required,
      web_enabled,
    }),
  }, onTraceId)
}

/** 续跑 autonomous agent（ask_user 后用户回答） */
export async function continueAutonomous({
  conversation_id,
  user_reply,
  idempotency_key,
  signal,
  onTraceId,
}) {
  return request('/agent/autonomous/continue', {
    method: 'POST',
    signal,
    headers: {
      'Content-Type': 'application/json',
      ...(idempotency_key ? { 'Idempotency-Key': idempotency_key } : {}),
    },
    body: JSON.stringify({ conversation_id, user_reply }),
  }, onTraceId)
}

/** 放弃一个尚未续跑的 autonomous HITL 暂停会话。 */
export async function cancelAutonomous(conversationId, { signal } = {}) {
  return request(`/agent/autonomous/${encodeURIComponent(conversationId)}`, {
    method: 'DELETE',
    signal,
  })
}

/** 查询 audit trail（按 run_id） */
export async function getAudit(runId) {
  return request(`/audit/${encodeURIComponent(runId)}`)
}

/** 按需查询单次自主 Agent 执行详情（仅服务端返回 X-StudyLoop-Trace-ID 时调用） */
export async function getExecutionTrace(traceId, { signal } = {}) {
  return request(`/audit/execution/${encodeURIComponent(traceId)}`, { signal })
}

/* ═══════════════════════════════════════════════════════════════════
   Knowledge bases
   ═══════════════════════════════════════════════════════════════════ */

const jsonMutation = (method, body, idempotencyKey = null) => ({
  method,
  headers: {
    'Content-Type': 'application/json',
    ...(idempotencyKey ? { 'Idempotency-Key': idempotencyKey } : {}),
  },
  body: JSON.stringify(body),
})

export const getKnowledgeCapabilities = ({ signal } = {}) =>
  request('/knowledge-bases/capabilities', { signal })

export const getKnowledgeBases = ({ signal } = {}) =>
  request('/knowledge-bases', { signal })

export const createKnowledgeBase = (body, idempotencyKey) =>
  request('/knowledge-bases', jsonMutation('POST', body, idempotencyKey))

export const getKnowledgeBase = (knowledgeBaseId, { signal } = {}) =>
  request(`/knowledge-bases/${encodeURIComponent(knowledgeBaseId)}`, { signal })

export const updateKnowledgeBase = (knowledgeBaseId, body, idempotencyKey) =>
  request(
    `/knowledge-bases/${encodeURIComponent(knowledgeBaseId)}`,
    jsonMutation('PATCH', body, idempotencyKey),
  )

export const deleteKnowledgeBase = (knowledgeBaseId, expectedRevision, idempotencyKey) =>
  request(
    `/knowledge-bases/${encodeURIComponent(knowledgeBaseId)}`,
    jsonMutation('DELETE', { expected_revision: expectedRevision }, idempotencyKey),
  )

export const getKnowledgeDocuments = (
  knowledgeBaseId,
  { signal, limit = 50, offset = 0 } = {},
) => {
  const query = new URLSearchParams({ limit: String(limit), offset: String(offset) })
  return request(
    `/knowledge-bases/${encodeURIComponent(knowledgeBaseId)}/documents?${query}`,
    { signal },
  )
}

export async function uploadKnowledgeDocument(knowledgeBaseId, file, expectedRevision, idempotencyKey) {
  const formData = new FormData()
  formData.append('file', file)
  formData.append('expected_revision', String(expectedRevision))
  return request(`/knowledge-bases/${encodeURIComponent(knowledgeBaseId)}/documents/upload`, {
    method: 'POST',
    headers: idempotencyKey ? { 'Idempotency-Key': idempotencyKey } : {},
    body: formData,
  })
}

export async function replaceKnowledgeDocument(
  knowledgeBaseId,
  documentId,
  file,
  expectedRevision,
  idempotencyKey,
) {
  const formData = new FormData()
  formData.append('file', file)
  formData.append('expected_revision', String(expectedRevision))
  return request(
    `/knowledge-bases/${encodeURIComponent(knowledgeBaseId)}/documents/${encodeURIComponent(documentId)}`,
    {
      method: 'PUT',
      headers: idempotencyKey ? { 'Idempotency-Key': idempotencyKey } : {},
      body: formData,
    },
  )
}

export const deleteKnowledgeDocument = (knowledgeBaseId, documentId, expectedRevision, idempotencyKey) =>
  request(
    `/knowledge-bases/${encodeURIComponent(knowledgeBaseId)}/documents/${encodeURIComponent(documentId)}`,
    jsonMutation('DELETE', { expected_revision: expectedRevision }, idempotencyKey),
  )

export const importLegacyDocument = (knowledgeBaseId, legacyDocumentId, expectedRevision, idempotencyKey) =>
  request(
    `/knowledge-bases/${encodeURIComponent(knowledgeBaseId)}/documents/import-legacy`,
    jsonMutation('POST', {
      legacy_document_id: legacyDocumentId,
      expected_revision: expectedRevision,
    }, idempotencyKey),
  )

export function getKnowledgeGraph(knowledgeBaseId, { search = '', focus = '', signal } = {}) {
  const query = new URLSearchParams({ limit_nodes: '200', limit_edges: '400' })
  if (search.trim()) query.set('search', search.trim())
  if (focus.trim()) query.set('focus', focus.trim())
  return request(`/knowledge-bases/${encodeURIComponent(knowledgeBaseId)}/graph?${query}`, { signal })
}

export const getKnowledgeSource = (knowledgeBaseId, sourceVersionId, { signal } = {}) =>
  request(
    `/knowledge-bases/${encodeURIComponent(knowledgeBaseId)}/sources/${encodeURIComponent(sourceVersionId)}`,
    { signal },
  )

export const createKnowledgeCorrection = (knowledgeBaseId, body, idempotencyKey) =>
  request(
    `/knowledge-bases/${encodeURIComponent(knowledgeBaseId)}/corrections`,
    jsonMutation('POST', body, idempotencyKey),
  )

export const importWebSnapshot = (knowledgeBaseId, snapshotId, expectedRevision, idempotencyKey) =>
  request(
    `/knowledge-bases/${encodeURIComponent(knowledgeBaseId)}/web-import`,
    jsonMutation('POST', {
      snapshot_id: snapshotId,
      expected_revision: expectedRevision,
    }, idempotencyKey),
  )

export const getKnowledgeJob = (jobId, { signal } = {}) =>
  request(`/knowledge-jobs/${encodeURIComponent(jobId)}`, { signal })

export const retryKnowledgeJob = (jobId, expectedRevision, idempotencyKey) =>
  request(
    `/knowledge-jobs/${encodeURIComponent(jobId)}/retry`,
    jsonMutation('POST', { expected_revision: expectedRevision }, idempotencyKey),
  )

export const rebuildKnowledgeBase = (knowledgeBaseId, expectedRevision, idempotencyKey) =>
  request(
    `/knowledge-bases/${encodeURIComponent(knowledgeBaseId)}/rebuild`,
    jsonMutation('POST', { expected_revision: expectedRevision }, idempotencyKey),
  )

/* ═══════════════════════════════════════════════════════════════════
   Adaptive Learning Loop
   ═══════════════════════════════════════════════════════════════════ */

/** 开启自适应辅导会话（agent 决策开场 + 出第一轮题） */
export async function startAdaptive({
  user_id = 'default_user',
  document_id,
  goal,
  idempotency_key,
  signal,
}) {
  return request('/agent/adaptive/start', {
    method: 'POST',
    signal,
    headers: {
      'Content-Type': 'application/json',
      ...(idempotency_key ? { 'Idempotency-Key': idempotency_key } : {}),
    },
    body: JSON.stringify({ user_id, document_id, goal }),
  })
}

/** 读取服务端持久化的 Adaptive 安全快照。 */
export async function getAdaptiveSnapshot(
  adaptiveSessionId,
  { signal } = {},
) {
  return request(
    `/agent/adaptive/${encodeURIComponent(adaptiveSessionId)}`,
    { signal },
  )
}

/** 提交本轮作答，推进闭环（批改 → agent 决策下一步） */
export async function submitAdaptive({
  adaptive_session_id,
  answers,
  turn,
  revision,
  idempotency_key,
  signal,
}) {
  return request('/agent/adaptive/submit', {
    method: 'POST',
    signal,
    headers: {
      'Content-Type': 'application/json',
      ...(idempotency_key ? { 'Idempotency-Key': idempotency_key } : {}),
    },
    body: JSON.stringify({ adaptive_session_id, answers, turn, revision }),
  })
}

/* ═══════════════════════════════════════════════════════════════════
   SSE Streaming
   ═══════════════════════════════════════════════════════════════════ */

/**
 * 连接 Agent 流式端点，逐事件回调
 * @param {object} params - RunRequest 参数
 * @param {function} onEvent - 每个 SSE 事件的回调 ({type, node, label, result, detail})
 * @returns {Promise} resolve on done, reject on error
 */
export async function streamAgent(params, onEvent) {
  // SSE 走裸 fetch（需要 ReadableStream），不经过 request()，
  // 所以必须自己带上令牌——漏掉就会在启用认证后 401。
  const res = await fetch(`${BASE_URL}/agent/stream`, withAuth({
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  }))

  if (!res.ok) {
    const body = await res.json().catch(() => ({}))
    throw apiError(res, body, `Stream 请求失败 (${res.status})`)
  }

  const responseRequestIdValue = responseRequestId(res)
  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  while (true) {
    const { done, value } = await reader.read()
    if (done) break

    buffer += decoder.decode(value, { stream: true })
    const lines = buffer.split('\n')
    buffer = lines.pop() // 保留最后一个不完整行

    for (const line of lines) {
      if (line.startsWith('data: ')) {
        let event
        try {
          event = JSON.parse(line.slice(6))
        } catch {
          continue
        }
        onEvent(event)
        if (event.type === 'error') {
          const requestId = (
            typeof event.request_id === 'string'
            && REQUEST_ID_PATTERN.test(event.request_id)
          ) ? event.request_id : responseRequestIdValue
          const message = typeof event.detail === 'string'
            ? event.detail
            : 'Agent 流式执行失败'
          const error = new Error(
            requestId ? `${message}（请求编号：${requestId}）` : message,
          )
          error.code = event.code
          error.requestId = requestId
          throw error
        }
      }
    }
  }
}

export function getTutorTasks({ threadId, active = false, signal } = {}) {
  const params = new URLSearchParams()
  if (threadId) params.set('thread_id', threadId)
  if (active) params.set('active', 'true')
  return request('/tutor/tasks?' + params, { signal })
}

function taskCommand(taskId, operation, body, { idempotencyKey, signal } = {}) {
  const suffix = taskId ? '/' + encodeURIComponent(taskId) + '/' + operation : ''
  return request('/tutor/tasks' + suffix, {
    method: 'POST',
    signal,
    headers: {
      'Content-Type': 'application/json',
      ...(idempotencyKey ? { 'Idempotency-Key': idempotencyKey } : {}),
    },
    body: JSON.stringify(body),
  })
}

export const startTutorTask = (body, options) => taskCommand(null, null, body, options)
export const reconcileTutorTask = (id, options) => taskCommand(id, 'reconcile', {}, options)
export const hideTutorTask = id => taskCommand(id, 'hide', {})
export const continueTutorTask = (id, body, options) => taskCommand(id, 'continue', body, options)
export const cancelTutorTask = (id, body) => taskCommand(id, 'cancel', body)
export const tutorTaskHint = (id, body, options) => taskCommand(id, 'hints', body, options)

export function getTutorNextStep({ threadId, documentId, signal }) {
  const params = new URLSearchParams({ thread_id: threadId, document_id: documentId, use_memory: 'true' })
  return request('/tutor/next-step?' + params, { signal, cache: 'no-store' })
}

export async function getTutorThreads({ signal, offset = 0, includeTasks = false } = {}) {
  const items = new Map()
  const tasks = new Map()
  let learningTools = []
  while (true) {
    const params = new URLSearchParams()
    if (includeTasks) params.set('include_tasks', 'true')
    if (includeTasks && !offset) params.set('include_tools', 'true')
    if (offset) params.set('offset', offset)
    const page = await request('/tutor/threads' + (params.size ? '?' + params : ''), { signal })
    if (!offset && Array.isArray(page.learning_tools)) learningTools = page.learning_tools
    const count = items.size + tasks.size
    const taskThreads = includeTasks && Array.isArray(page.task_threads) ? page.task_threads : []
    for (const thread of page.items) items.set(thread.conversation_id, thread)
    for (const task of taskThreads) tasks.set(task.thread_id, task)
    if (Math.max(page.items.length, taskThreads.length) < 50 || items.size + tasks.size === count) break
    offset += 50
  }
  return includeTasks
    ? { items: mergeTutorThreads([...items.values()], tasks.values()), learningTools }
    : { items: [...items.values()] }
}

export async function getTutorTurns(conversationId, { signal } = {}) {
  const path = '/tutor/threads/' + encodeURIComponent(conversationId)
  const first = await request(path, { signal })
  const turns = [...first.turns]
  while (turns.length < first.total) {
    const next = await request(path + '?after=' + turns.length, { signal })
    if (!next.turns.length) throw new Error('会话记录不完整，请重新打开')
    turns.push(...next.turns)
  }
  return { ...first, turns }
}

// A streamed reply is only durable after the server has confirmed the commit.
export async function streamTutor(payload, { signal, idempotencyKey, onDelta, onSources, onLearningTools }) {
  const res = await fetch(BASE_URL + '/tutor/stream', withAuth({
    method: 'POST', signal,
    headers: { 'Content-Type': 'application/json', 'Idempotency-Key': idempotencyKey },
    body: JSON.stringify(payload),
  }))
  if (!res.ok) throw apiError(res, await res.json().catch(() => ({})), '无法启动导师会话')
  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let answer = ''
  let terminal = null
  try {
    while (true) {
      const { value, done } = await reader.read()
      if (done) {
        if (terminal?.type === 'error') {
          throw apiError(res, { ...terminal, detail: terminal.message }, '导师回复失败')
        }
        if (terminal?.type === 'done' && answer.trim()) return answer
        throw new Error('回复中断，请重试或重新打开会话核对')
      }
      buffer += decoder.decode(value, { stream: true })
      const lines = buffer.split('\n')
      buffer = lines.pop()
      for (const line of lines) {
        if (!line.startsWith('data:')) continue
        if (terminal) throw new Error('导师返回了多余的消息，请重新打开会话核对')
        const event = JSON.parse(line.slice(5))
        if (event.type === 'delta' && typeof event.text === 'string') {
          answer += event.text
          onDelta?.(event.text)
        } else if (event.type === 'sources') {
          onSources?.(event.items)
        } else if (event.type === 'learning_tools' && Array.isArray(event.items)) {
          onLearningTools?.(event.items)
        } else if (event.type === 'error' || event.type === 'done') {
          // Let the server finish cleanup and close the HTTP response normally.
          terminal = event
        }
      }
    }
  } finally {
    if (!terminal) await reader.cancel().catch(() => {})
    reader.releaseLock()
  }
}

/** 用户主动读取服务器上的私人学习备份；页面加载不会调用。 */
export async function getLearningBackup({ signal } = {}) {
  return request('/learning-backup', { signal })
}

/** 用 compare-and-swap 上传本机笔记与课程分组快照。 */
export async function putLearningBackup(expectedRevision, snapshot) {
  return request('/learning-backup', {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ expected_revision: expectedRevision, snapshot }),
  })
}

/** 按已查看的版本号删除服务器学习备份。 */
export async function deleteLearningBackup(expectedRevision) {
  const query = new URLSearchParams({ expected_revision: String(expectedRevision) })
  return request(`/learning-backup?${query}`, { method: 'DELETE' })
}

/* ═══════════════════════════════════════════════════════════════════
   Correctable learning knowledge model
   ═══════════════════════════════════════════════════════════════════ */

export async function getLearningKnowledge({
  documentId = null,
  goalId = null,
  scopeVersion = null,
  limit = 20,
  signal,
} = {}) {
  const query = new URLSearchParams({ limit: String(limit) })
  if (documentId) query.set('document_id', documentId)
  if (goalId) query.set('goal_id', goalId)
  if (scopeVersion != null) query.set('scope_version', String(scopeVersion))
  return request(`/learning/knowledge?${query}`, { signal })
}

const knowledgeJson = (method, body) => ({
  method,
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
})

export const createLearningKnowledgeGoal = body =>
  request('/learning/knowledge/goals', knowledgeJson('POST', body))

export const setEvidenceDispute = (id, body) =>
  request(`/learning/knowledge/evidence/${encodeURIComponent(id)}/attribution`, knowledgeJson('POST', body))

export const confirmKnowledgePrerequisite = (id, revision) =>
  request(
    `/learning/knowledge/prerequisites/${encodeURIComponent(id)}/confirm`,
    knowledgeJson('POST', { expected_revision: revision }),
  )

export const updateLearningKnowledgeGoalScope = (goalId, body) =>
  request(
    `/learning/knowledge/goals/${encodeURIComponent(goalId)}/scope`,
    knowledgeJson('PUT', body),
  )

export const actOnLearningKnowledgeInference = (inferenceId, action, expectedRevision) =>
  request(
    `/learning/knowledge/inferences/${encodeURIComponent(inferenceId)}/${action}`,
    knowledgeJson('POST', { expected_revision: expectedRevision }),
  )

export const decideLearningKnowledgePrerequisite = (suggestionId, decision, expectedRevision) =>
  request(
    `/learning/knowledge/prerequisite-suggestions/${encodeURIComponent(suggestionId)}/decision`,
    knowledgeJson('POST', { expected_revision: expectedRevision, decision }),
  )

export const createLearningKnowledgePrerequisite = body =>
  request('/learning/knowledge/prerequisites', knowledgeJson('POST', body))

export const deleteLearningKnowledgePrerequisite = (prerequisiteId, expectedRevision) => {
  const query = new URLSearchParams({ expected_revision: String(expectedRevision) })
  return request(
    `/learning/knowledge/prerequisites/${encodeURIComponent(prerequisiteId)}?${query}`,
    { method: 'DELETE' },
  )
}

export const createLearningKnowledgeMapping = body =>
  request('/learning/knowledge/mappings', knowledgeJson('POST', body))

export const deleteLearningKnowledgeMapping = (mappingId, expectedRevision) => {
  const query = new URLSearchParams({ expected_revision: String(expectedRevision) })
  return request(
    `/learning/knowledge/mappings/${encodeURIComponent(mappingId)}?${query}`,
    { method: 'DELETE' },
  )
}
