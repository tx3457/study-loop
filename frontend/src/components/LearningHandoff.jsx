import { useCallback, useEffect, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { getTutorTasks, reconcileTutorTask } from '../api/client'
import { openTutorTask } from '../state/openTutorTask'
import { mergeTutorTaskRecoveries, readLocalTutorRecoveries } from '../state/tutorTasks'

function actionLabel(item) {
  if (item.kind === 'quiz') return '继续测验'
  if (item.kind === 'adaptive') return '继续自适应学习'
  return '继续任务'
}

export default function LearningHandoff() {
  const navigate = useNavigate()
  const [items, setItems] = useState(() => readLocalTutorRecoveries())
  const [error, setError] = useState('')

  const refresh = useCallback(async () => {
    if (globalThis.document?.visibilityState === 'hidden') return
    const local = readLocalTutorRecoveries()
    setItems(current => mergeTutorTaskRecoveries(
      current.filter(item => !item.localOnly).map(item => item.raw).filter(Boolean),
      local,
    ))
    try {
      const result = await getTutorTasks({ active: true })
      setItems(mergeTutorTaskRecoveries(result?.items, local))
    } catch {
      // Task discovery is additive; local recovery remains available on older servers.
    }
  }, [])

  useEffect(() => {
    const initialRefresh = setTimeout(refresh, 0)
    window.addEventListener('focus', refresh)
    window.addEventListener('pageshow', refresh)
    document.addEventListener('visibilitychange', refresh)
    return () => {
      clearTimeout(initialRefresh)
      window.removeEventListener('focus', refresh)
      window.removeEventListener('pageshow', refresh)
      document.removeEventListener('visibilitychange', refresh)
    }
  }, [refresh])

  useEffect(() => {
    const expiries = items.map(item => item.expiresAt).filter(value => value > Date.now())
    if (!expiries.length) return undefined
    const timer = setTimeout(refresh, Math.min(Math.min(...expiries) - Date.now(), 2_147_483_647))
    return () => clearTimeout(timer)
  }, [items, refresh])

  if (!items.length) return null

  const open = async item => {
    setError('')
    if (item.kind === 'autonomous' || item.state !== 'active') {
      navigate('/tutor', { state: { conversationId: item.threadId, documentId: item.documentId } })
      return
    }
    try {
      const current = await reconcileTutorTask(item.taskId)
      if (current.task_id !== item.taskId || current.thread_id !== item.threadId) {
        throw new Error('任务进度不匹配，请刷新后重试。')
      }
      await openTutorTask(current, navigate)
    } catch (openError) {
      setError(openError.message || '无法打开任务，请先在导师页核对进度。')
    }
  }

  return (
    <div className="today-handoff-list">
      {error && <p role="alert" className="today-handoff-error">{error}</p>}
      {items.map(item => (
        <section
          key={item.id}
          className="today-card today-handoff"
          aria-label={item.title}
        >
          <div className="today-handoff-body">
            <p className="today-eyebrow">{item.localOnly ? '本机待恢复' : '学习任务'}</p>
            <h2 className="today-handoff-title">{item.title}</h2>
            <p className="today-handoff-summary">
              {[item.documentId, item.summary].filter(Boolean).join(' · ')}
            </p>
          </div>
          {item.localOnly ? (
            <Link className="today-deck-button primary today-handoff-action" to={item.to}>
              {actionLabel(item)}
            </Link>
          ) : (
            <button
              type="button"
              className="today-deck-button primary today-handoff-action"
              onClick={() => void open(item)}
            >
              {actionLabel(item)}
            </button>
          )}
        </section>
      ))}
    </div>
  )
}
