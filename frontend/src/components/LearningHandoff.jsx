import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  ADAPTIVE_RECOVERY_STORAGE_KEY,
  normalizeAdaptiveRecovery,
} from '../state/adaptiveRecovery'
import {
  QUIZ_RECOVERY_STORAGE_KEY,
  normalizeQuizRecovery,
} from '../state/quizRecovery'

/* ═══════════════════════════════════════════════════════════════════
   LearningHandoff — 仅读取本地未过期且可继续的 Quiz / Adaptive 会话
   绝不修改存储、绝不自动开始、绝不展示答案、绝不发网络请求。
   ═══════════════════════════════════════════════════════════════════ */

function readStorageJson(key) {
  try {
    const storage = globalThis.sessionStorage
    if (!storage) return null
    const raw = storage.getItem(key)
    if (!raw) return null
    return JSON.parse(raw)
  } catch {
    return null
  }
}

function readResumableQuiz(nowSeconds) {
  const parsed = readStorageJson(QUIZ_RECOVERY_STORAGE_KEY)
  if (!parsed) return null
  const recovery = normalizeQuizRecovery(parsed)
  if (!recovery || !recovery.session || recovery.intent.request.user_id !== 'default_user') return null
  if (recovery.session.expires_at <= nowSeconds) return null

  const {
    intent,
    acknowledged_answer_count: answeredCount,
    pending_answer: pendingAnswer,
  } = recovery

  if (intent.kind === 'standard') {
    const total = intent.request.count
    if (!pendingAnswer && answeredCount >= total) return null
    const topic = intent.request.description && intent.request.description !== '全文'
      ? intent.request.description
      : ''
    return {
      kind: 'quiz',
      to: '/quiz',
      eyebrow: '上次未完成',
      title: '继续未完成的测验',
      actionLabel: '继续测验',
      summary: [
        intent.request.document_id,
        topic,
        `已答 ${answeredCount} / ${total} 题`,
      ].filter(Boolean).join(' · '),
      hasPending: Boolean(pendingAnswer),
      expiresAt: recovery.session.expires_at,
    }
  }

  return {
    kind: 'quiz',
    to: '/quiz',
    eyebrow: '上次未完成',
    title: '继续未完成的错题复习',
    actionLabel: '继续复习',
    summary: [
      intent.request.document_id,
      answeredCount > 0 ? `已答 ${answeredCount} 题` : '错题复习进行中',
    ].filter(Boolean).join(' · '),
    hasPending: Boolean(pendingAnswer),
    expiresAt: recovery.session.expires_at,
  }
}

function readResumableAdaptive(nowSeconds) {
  const parsed = readStorageJson(ADAPTIVE_RECOVERY_STORAGE_KEY)
  if (!parsed) return null
  const recovery = normalizeAdaptiveRecovery(parsed)
  if (!recovery || !recovery.session || !recovery.snapshot) return null
  if (recovery.snapshot.done) return null
  if (recovery.snapshot.expires_at <= nowSeconds) return null

  const topic = recovery.snapshot.decision?.topic || recovery.intent.goal
  const modeLabel = recovery.snapshot.turn_type === 'teach' ? '讲解环节' : '练习环节'
  return {
    kind: 'adaptive',
    to: '/adaptive',
    eyebrow: '上次未完成',
    title: '继续未完成的自适应学习',
    actionLabel: '继续自适应学习',
    summary: [
      recovery.intent.document_id,
      topic,
      `第 ${recovery.snapshot.turn} 轮（${modeLabel}）`,
    ].filter(Boolean).join(' · '),
    hasPending: Boolean(recovery.pending_submit),
    expiresAt: recovery.snapshot.expires_at,
  }
}

function getResumableLearningSession(nowMs = Date.now()) {
  const nowSeconds = nowMs / 1000
  const quiz = readResumableQuiz(nowSeconds)
  const adaptive = readResumableAdaptive(nowSeconds)
  if (quiz && adaptive) {
    if (quiz.hasPending !== adaptive.hasPending) {
      return quiz.hasPending ? quiz : adaptive
    }
    return adaptive.expiresAt > quiz.expiresAt ? adaptive : quiz
  }
  return quiz || adaptive || null
}

export default function LearningHandoff() {
  const [session, setSession] = useState(() => getResumableLearningSession())

  useEffect(() => {
    const refresh = () => {
      if (document.visibilityState === 'hidden') return
      setSession(getResumableLearningSession())
    }
    let timer
    const expire = () => {
      const remaining = session.expiresAt * 1000 - Date.now()
      if (remaining > 0) timer = setTimeout(expire, Math.min(remaining, 2_147_483_647))
      else refresh()
    }
    if (session) expire()
    window.addEventListener('focus', refresh)
    window.addEventListener('pageshow', refresh)
    document.addEventListener('visibilitychange', refresh)
    return () => {
      clearTimeout(timer)
      window.removeEventListener('focus', refresh)
      window.removeEventListener('pageshow', refresh)
      document.removeEventListener('visibilitychange', refresh)
    }
  }, [session])

  if (!session) return null

  return (
    <section
      className="today-card today-handoff"
      aria-labelledby="today-handoff-title"
    >
      <div className="today-handoff-body">
        <p className="today-eyebrow">{session.eyebrow}</p>
        <h2 id="today-handoff-title" className="today-handoff-title">
          {session.title}
        </h2>
        <p className="today-handoff-summary">{session.summary}</p>
      </div>
      <Link className="today-deck-button primary today-handoff-action" to={session.to}>
        {session.actionLabel}
      </Link>
    </section>
  )
}
