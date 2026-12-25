import {
  ADAPTIVE_RECOVERY_STORAGE_KEY,
  normalizeAdaptiveRecovery,
} from './adaptiveRecovery.js'
import {
  QUIZ_RECOVERY_STORAGE_KEY,
  normalizeQuizRecovery,
} from './quizRecovery.js'

const ACTIVE_STATES = new Set(['starting', 'active', 'awaiting_user', 'uncertain', 'unavailable'])

const KIND_META = {
  quiz: { title: '普通客观题', to: '/quiz' },
  adaptive: { title: '自适应辅导', to: '/adaptive' },
  autonomous: { title: '资料查询', to: '/tutor' },
}

function timestampMs(value) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return 0
  return value < 10_000_000_000 ? value * 1000 : value
}

function progressSummary(kind, progress = {}) {
  if (typeof progress.summary === 'string' && progress.summary.trim()) {
    return progress.summary.trim()
  }
  if (kind === 'quiz' && Number.isInteger(progress.answered) && Number.isInteger(progress.total)) {
    return `已答 ${progress.answered} / ${progress.total} 题`
  }
  if (kind === 'adaptive' && Number.isInteger(progress.turn)) {
    return `第 ${progress.turn} 轮`
  }
  if (kind === 'autonomous' && typeof progress.question === 'string' && progress.question.trim()) {
    return progress.question.trim()
  }
  return ''
}

export function normalizeTutorTask(task) {
  const meta = KIND_META[task?.kind]
  if (!meta || typeof task.task_id !== 'string' || !task.task_id) return null
  const engineRef = typeof task.engine_ref === 'string' && task.engine_ref ? task.engine_ref : null
  return {
    id: task.task_id,
    taskId: task.task_id,
    threadId: typeof task.thread_id === 'string' && task.thread_id ? task.thread_id : null,
    kind: task.kind,
    state: task.state,
    title: meta.title,
    documentId: typeof task.document_id === 'string' && task.document_id ? task.document_id : null,
    summary: progressSummary(task.kind, task.progress),
    to: meta.to,
    engineKey: engineRef ? `${task.kind}:${engineRef}` : `task:${task.task_id}`,
    hasPending: false,
    localOnly: false,
    updatedAt: timestampMs(task.updated_at),
    raw: task,
  }
}

function readJson(storage, key) {
  try {
    const raw = storage?.getItem(key)
    return raw ? JSON.parse(raw) : null
  } catch {
    return null
  }
}

export function readLocalTutorRecoveries(nowMs = Date.now(), storage = globalThis.sessionStorage) {
  const nowSeconds = nowMs / 1000
  const items = []
  const quiz = normalizeQuizRecovery(readJson(storage, QUIZ_RECOVERY_STORAGE_KEY))
  const completedStandardQuiz = quiz?.intent?.kind === 'standard'
    && !quiz.pending_answer
    && quiz.acknowledged_answer_count >= quiz.intent.request.count
  if (quiz?.session?.expires_at > nowSeconds && !completedStandardQuiz) {
    const answered = quiz.acknowledged_answer_count
    const total = quiz.intent.kind === 'standard' ? quiz.intent.request.count : null
    items.push({
      id: `local-quiz:${quiz.session.session_id}`,
      taskId: null,
      threadId: null,
      kind: 'quiz',
      state: 'active',
      title: quiz.intent.kind === 'standard' ? '继续未完成的测验' : '继续未完成的错题复习',
      documentId: quiz.intent.request.document_id,
      summary: total == null ? `已答 ${answered} 题` : `已答 ${answered} / ${total} 题`,
      to: '/quiz',
      engineKey: `quiz:${quiz.session.session_id}`,
      hasPending: Boolean(quiz.pending_answer),
      localOnly: true,
      updatedAt: 0,
      expiresAt: quiz.session.expires_at * 1000,
      raw: null,
    })
  }

  const adaptive = normalizeAdaptiveRecovery(readJson(storage, ADAPTIVE_RECOVERY_STORAGE_KEY))
  if (adaptive?.session && adaptive.snapshot && !adaptive.snapshot.done && adaptive.snapshot.expires_at > nowSeconds) {
    const mode = adaptive.snapshot.turn_type === 'teach' ? '讲解环节' : '练习环节'
    const topic = adaptive.snapshot.decision?.topic || adaptive.intent.goal
    items.push({
      id: `local-adaptive:${adaptive.session.adaptive_session_id}`,
      taskId: null,
      threadId: null,
      kind: 'adaptive',
      state: 'active',
      title: '继续未完成的自适应学习',
      documentId: adaptive.intent.document_id,
      summary: `${topic} · 第 ${adaptive.snapshot.turn} 轮（${mode}）`,
      to: '/adaptive',
      engineKey: `adaptive:${adaptive.session.adaptive_session_id}`,
      hasPending: Boolean(adaptive.pending_submit),
      localOnly: true,
      updatedAt: 0,
      expiresAt: adaptive.snapshot.expires_at * 1000,
      raw: null,
    })
  }
  return items
}

export function mergeTutorTaskRecoveries(tasks = [], localRecoveries = []) {
  const merged = new Map()
  for (const task of tasks) {
    const normalized = normalizeTutorTask(task)
    if (normalized) merged.set(normalized.engineKey, normalized)
  }
  for (const local of localRecoveries) {
    const current = merged.get(local.engineKey)
    if (!current) {
      merged.set(local.engineKey, local)
      continue
    }
    merged.set(local.engineKey, {
      ...current,
      hasPending: current.hasPending || local.hasPending,
      expiresAt: local.expiresAt,
      summary: local.hasPending
        ? `${local.summary} · 有待提交答案`
        : (current.summary || local.summary),
    })
  }
  return [...merged.values()].sort((left, right) => right.updatedAt - left.updatedAt)
}

export function isActiveTutorTask(task) {
  return ACTIVE_STATES.has(task?.state)
}

export function selectVisibleTutorTasks(tasks = [], completedLimit = 3) {
  const active = tasks.filter(isActiveTutorTask)
  const completed = tasks
    .filter(task => ['completed', 'expired', 'failed'].includes(task?.state))
    .sort((left, right) => timestampMs(right.updated_at) - timestampMs(left.updated_at))
    .slice(0, completedLimit)
  return [...active, ...completed]
}
