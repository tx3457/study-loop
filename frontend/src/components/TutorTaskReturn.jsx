import { useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { createIdempotencyKey, reconcileTutorTask, tutorTaskHint } from '../api/client'
import {
  beginTutorHintCommand,
  completeTutorHintCommand,
  createTutorHintCommandState,
} from '../state/tutorCoaching'
import './TutorTaskReturn.css'

export default function TutorTaskReturn({ binding, documentId, revision, index, complete, locked }) {
  const navigate = useNavigate()
  const [hint, setHint] = useState('')
  const [hintLevel, setHintLevel] = useState(null)
  const [maxHintLevel, setMaxHintLevel] = useState(null)
  const [message, setMessage] = useState('')
  const [busy, setBusy] = useState(false)
  const taskId = binding.task_id
  const questionOpen = Number.isInteger(index)
  const state = useRef(createTutorHintCommandState(revision))

  useEffect(() => {
    if (!complete) return
    let active = true
    queueMicrotask(() => {
      if (active) void reconcileTutorTask(taskId).catch(() => {
        if (active) setMessage('收到作答结果。返回导师后可核对任务进度。')
      })
    })
    return () => { active = false }
  }, [complete, taskId])

  // Use a fresh component for each question. Serialize requests so that a
  // hint waits for the server to acknowledge exposure on this exact revision.
  const track = action => {
    const command = state.current
    const send = async () => {
      const request = beginTutorHintCommand(command, action, createIdempotencyKey)
      if (!request) return null
      const result = await tutorTaskHint(taskId, {
        action, question_index: index, revision: request.revision,
      }, { idempotencyKey: request.idempotencyKey })
      completeTutorHintCommand(command, action, result)
      return result
    }
    command.queue = command.queue.then(send, send)
    return command.queue
  }

  const restoreHint = result => {
    if (typeof result?.hint === 'string' && result.hint.trim()) setHint(result.hint)
    if (Number.isInteger(result?.hint_level) && result.hint_level >= 0 && result.hint_level <= 3) {
      setHintLevel(result.hint_level)
    }
    if (Number.isInteger(result?.max_hint_level) && result.max_hint_level >= 0 && result.max_hint_level <= 3) {
      setMaxHintLevel(result.max_hint_level)
    }
  }

  useEffect(() => {
    if (!questionOpen) return
    let active = true
    const questionPath = window.location.pathname
    const command = state.current
    queueMicrotask(() => {
      if (!active) return
      track('show').then(result => {
        if (!active) return
        restoreHint(result)
        if (result.hint_status === 'shown') setMessage('这道题已使用过提示。')
        if (result.hint_status === 'unknown') setMessage('无法确认本题是否独立完成。')
      }).catch(() => {
        if (active) setMessage('无法确认提示记录，本题不作为独立复测依据。')
      })
    })
    const away = () => {
      if (document.visibilityState === 'hidden') void track('leave').catch(() => {})
    }
    document.addEventListener('visibilitychange', away)
    return () => {
      active = false
      document.removeEventListener('visibilitychange', away)
      // Sidebar and browser Back can bypass the explicit return button.
      // Transitions within the quiz (including answer submission) stay put.
      if (window.location.pathname !== questionPath
        && !command.completed.has('leave') && !command.pending.leave) {
        void track('leave').catch(() => {})
      }
    }
    // taskId and index are stable for the life of this keyed component.
  }, [taskId, index, questionOpen]) // eslint-disable-line react-hooks/exhaustive-deps

  async function askForHint() {
    setBusy(true)
    try {
      const result = await track('hint')
      restoreHint(result)
      const level = Number.isInteger(result?.hint_level) ? result.hint_level : null
      const maximum = Number.isInteger(result?.max_hint_level) ? result.max_hint_level : null
      setMessage(level != null && maximum != null
        ? `已查看第 ${level} / ${maximum} 层提示，本题仍会正常计分。`
        : '本题记录为使用过提示，成绩照常保存。')
    } catch (error) {
      setMessage(error.message || '提示暂不可用，请刷新核对练习。')
    } finally {
      setBusy(false)
    }
  }

  const progressiveHint = hintLevel != null && maxHintLevel != null
  const canAskForHint = questionOpen && (!hint || (progressiveHint && hintLevel < maxHintLevel))
  const hintButtonLabel = hint && progressiveHint ? `再给一点提示（${hintLevel}/${maxHintLevel}）` : '给我提示'

  async function returnToTutor() {
    setBusy(true)
    try {
      if (questionOpen) await track('leave')
      navigate('/tutor', { state: { conversationId: binding.thread_id, documentId } })
    } catch {
      setMessage('暂时无法核对题目进度，请刷新后再试。')
      setBusy(false)
    }
  }

  return (
    <aside className="task-return" aria-label="导师练习">
      <div>
        <button type="button" onClick={returnToTutor} disabled={busy || locked}>返回 AI 导师</button>
        {canAskForHint && <button type="button" onClick={askForHint} disabled={busy || locked}>{hintButtonLabel}</button>}
        {questionOpen && !message && <small>使用提示或离开本题后，仍可计分，但不能作为独立复测依据。</small>}
      </div>
      {hint && <p className="task-return-hint">{hint}</p>}
      {message && <p role="status">{message}</p>}
    </aside>
  )
}
