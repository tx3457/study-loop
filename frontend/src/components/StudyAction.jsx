import { useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { createIdempotencyKey } from '../api/client'
import {
  createWrongQuestionQuizRecovery, readQuizRecovery, sameQuizIntent, writeQuizRecovery,
} from '../state/quizRecovery'

/** Starting from a recommendation must never silently replace a pending answer. */
export default function StudyAction({ item, minutes, criteria }) {
  const navigate = useNavigate()
  const [error, setError] = useState('')
  const documentId = item.document_id || null
  const due = documentId && item.kind === 'due_review' && item.due_target_id && item.original_available !== false
  const goal = item.kind === 'learning_goal'
  const prompt = [
    minutes && '今天我有 ' + minutes + ' 分钟。',
    goal ? '请先诊断我的基础，再带我推进这个目标：' : '请帮我检查对这个知识点的理解：',
    item.target,
    goal && criteria && '验收标准：' + criteria,
  ].filter(Boolean).join('\n')

  function review(variant) {
    try {
      const current = readQuizRecovery()
      const next = createWrongQuestionQuizRecovery(
        documentId, createIdempotencyKey(), 'default_user', item.due_target_id, variant,
      )
      if (!next) throw new Error('这项复习已失效，请刷新安排。')
      if (current) {
        if (!sameQuizIntent(current.intent, next.intent)) {
          throw new Error('已有另一份未完成的练习。请先完成或在答题页放弃它。')
        }
      } else if (!writeQuizRecovery(next)) {
        throw new Error('浏览器无法保存本次进度，请检查存储权限。')
      }
      navigate('/quiz')
    } catch (err) {
      setError(err.message)
    }
  }

  return (
    <div className="study-action">
      {due ? (
        <>
          <button type="button" onClick={() => review(false)}>复习原题</button>
          {item.variant_available && (
            <button type="button" onClick={() => review(true)}>变式复测</button>
          )}
        </>
      ) : (
        <Link to="/tutor" state={{
          documentId,
          prompt,
          mode: goal ? 'guide' : 'diagnose',
          action: goal ? 'practice' : null,
          goalId: item.goal_id || null,
          scopeVersion: Number.isInteger(item.scope_version) ? item.scope_version : null,
        }}>
          {goal ? '跟导师学' : '诊断错因'}
        </Link>
      )}
      {documentId && !due && (
        <Link to={'/quiz?' + new URLSearchParams({ document_id: documentId, topic: item.target })}>
          专项练习
        </Link>
      )}
      {item.kind === 'due_review' && item.original_available === false && <small>暂无可重练原题</small>}
      {error && <p role="alert">{error} <Link to="/quiz">前往答题页</Link></p>}
    </div>
  )
}
