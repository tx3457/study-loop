import { useEffect, useState } from 'react'
import { getTutorNextStep } from '../api/client'
import { prepareTeachingStep } from '../state/tutorCoaching'

const HELP = {
  shown: '使用过提示', requested: '申请过提示', none_recorded: '未记录到提示', unknown: '提示情况未知',
}

export default function TutorNextStep({ documentId, threadId, taskId, questionCount, onAsk, onQuiz, busy, hasDraft }) {
  const [step, setStep] = useState(null)
  const [dismissed, setDismissed] = useState(false)

  useEffect(() => {
    if (dismissed) return
    let request
    const refresh = () => {
      request?.abort()
      const controller = new AbortController()
      request = controller
      setStep(null)
      getTutorNextStep({ documentId, threadId, signal: controller.signal })
        .then(result => {
          if (!controller.signal.aborted) setStep(prepareTeachingStep(result?.suggestion, taskId, questionCount))
        })
        .catch(() => {}) // The conversation works even if the optional advice is unavailable.
    }
    const timer = setTimeout(refresh, 0)
    window.addEventListener('focus', refresh)
    return () => {
      clearTimeout(timer)
      window.removeEventListener('focus', refresh)
      request?.abort()
    }
  }, [documentId, threadId, taskId, questionCount, dismissed])

  if (!step || dismissed) return null
  const { evidence } = step
  return (
    <section className="tutor-step" aria-label="下一步建议">
      <div className="tutor-step-heading">
        <strong><span>下一步</span>{step.concept}</strong>
        <button type="button" onClick={() => setDismissed(true)} aria-label="收起这条建议">暂时跳过</button>
      </div>
      <p>{step.reason}</p>
      {evidence && (
        <small>
          {evidence.business_date} · 第 {evidence.question_index + 1} 题 · {evidence.correct ? '答对' : '答错'}
          {' · '}{HELP[evidence.hint_status] || HELP.unknown}
        </small>
      )}
      <div className="tutor-step-actions">
        <button type="button" disabled={busy} onClick={() => onAsk(step)}>
          {hasDraft ? '追加到草稿' : step.label}
        </button>
        <button type="button" disabled={busy} onClick={() => onQuiz(step)}>
          {step.variantRetest ? '同知识点变式复测' : '换一道新题'}
        </button>
      </div>
    </section>
  )
}
