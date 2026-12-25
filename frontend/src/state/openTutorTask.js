import { createIdempotencyKey, getAdaptiveSnapshot } from '../api/client'
import { createStandardQuizRecovery, readQuizRecovery, writeQuizRecovery } from './quizRecovery'
import {
  createAdaptiveRecovery, normalizeAdaptiveSnapshot, readAdaptiveRecovery, writeAdaptiveRecovery,
} from './adaptiveRecovery'
import { recoveryChoice } from './recoveryChoice'
import { DEFAULT_USER_ID } from './recoveryValidation'

// Jump straight to the existing session. Never issue another start request.
export async function openTutorTask(task, navigate) {
  const { kind, engine_ref: id, document_id: doc, thread_id: thread, task_id: taskId } = task
  if (!doc || !thread || !taskId || !['active', 'completed'].includes(task.state)
      || !['quiz', 'adaptive'].includes(kind)) throw new Error('请先核对任务进度。')
  const quiz = kind === 'quiz'
  const read = quiz ? readQuizRecovery : readAdaptiveRecovery
  const write = quiz ? writeQuizRecovery : writeAdaptiveRecovery
  const original = read()
  const choice = recoveryChoice(original, id, kind)
  if (choice === 'conflict') {
    throw new Error('已有另一份练习尚未确认。请先在原页面完成或放弃它。')
  }
  let record = original
  if (choice === 'new') {
    const key = createIdempotencyKey()
    if (quiz) {
      const intent = createStandardQuizRecovery({
        user_id: DEFAULT_USER_ID, document_id: doc, description: '导师专项练习',
        count: task.progress?.total, type: 'choice', difficulty: 'medium',
      }, key)
      if (!intent) throw new Error('练习信息不完整，请刷新任务。')
      record = {
        ...intent,
        session: { session_id: id, revision: task.engine_revision, expires_at: task.engine_expires_at },
        acknowledged_answer_count: task.progress?.answered ?? 0,
      }
    } else {
      const snapshot = normalizeAdaptiveSnapshot(await getAdaptiveSnapshot(id), id)
      if (!snapshot || snapshot.busy) throw new Error('辅导进度暂时无法读取，请稍后核对。')
      // An asynchronous lookup must never overwrite an intervening submit.
      if (JSON.stringify(read()) !== JSON.stringify(original)) throw new Error('本地辅导进度已更新，请重新打开。')
      record = {
        ...createAdaptiveRecovery({ document_id: doc, goal: snapshot.decision.topic || '导师辅导' }, key),
        session: { adaptive_session_id: id }, snapshot,
      }
    }
  }
  const tutorTask = { task_id: taskId, thread_id: thread, engine_ref: id }
  if (!write({ ...record, tutor_task: tutorTask })) {
    throw new Error('无法保存本次进度，请检查浏览器存储权限。')
  }
  navigate(quiz ? '/quiz' : '/adaptive')
}
