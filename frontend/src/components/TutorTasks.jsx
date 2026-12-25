import { useCallback, useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  cancelTutorTask,
  continueTutorTask,
  createIdempotencyKey,
  getKnowledgeBases,
  getKnowledgeCapabilities,
  getTutorTasks,
  hideTutorTask,
  reconcileTutorTask,
  startTutorTask,
} from '../api/client'
import { openTutorTask } from '../state/openTutorTask'
import { isActiveTutorTask, selectVisibleTutorTasks } from '../state/tutorTasks'
import TutorNextStep from './TutorNextStep'
import './TutorTasks.css'

const STATE_LABELS = {
  starting: '准备中',
  active: '进行中',
  awaiting_user: '等待回答',
  completed: '已完成',
  uncertain: '待核对',
  expired: '已过期',
  failed: '启动失败',
  cancelled: '已取消',
  unavailable: '暂不可用',
}

const KIND_LABELS = {
  quiz: '普通客观题',
  adaptive: '自适应辅导',
  autonomous: '资料查询',
}

function taskSummary(task) {
  const progress = task.progress || {}
  if (typeof progress.summary === 'string' && progress.summary.trim()) return progress.summary
  if (task.kind === 'quiz' && Number.isInteger(progress.answered) && Number.isInteger(progress.total)) {
    const score = typeof progress.score === 'number' ? ` · ${Math.round(progress.score * 100)}%` : ''
    return `已答 ${progress.answered} / ${progress.total} 题${score}`
  }
  if (task.kind === 'adaptive' && Number.isInteger(progress.turn)) {
    const score = typeof progress.score === 'number' ? ` · 最近一轮正确率 ${Math.round(progress.score * 100)}%` : ''
    return `第 ${progress.turn} 轮${score}`
  }
  return ''
}

function citationLabel(citation, index) {
  if (typeof citation === 'string') return citation
  const title = citation?.title || citation?.excerpt || citation?.url || `来源 ${index + 1}`
  return <>
    {title}{citation?.page_number != null && ` · 第 ${citation.page_number} 页`}
    {citation?.snippet && <small>{citation.snippet}</small>}
  </>
}

export default function TutorTasks({
  threadId,
  documentId,
  useMemory,
  initialGoal = '',
  initialAction = null,
  initialCount = 3,
  goalId = null,
  scopeVersion = null,
  lastTopic = '',
  onAsk,
  onHistoryChange,
  hasDraft,
  chatLocked,
  knowledgeBaseId,
  allowCoaching,
  children,
}) {
  const navigate = useNavigate()
  const [tasks, setTasks] = useState([])
  const [showEarlier, setShowEarlier] = useState(false)
  const [loaded, setLoaded] = useState(false)
  const [disabledKinds, setDisabledKinds] = useState([])
  const [draft, setDraft] = useState(() => initialAction === 'practice'
    ? { action: 'practice', kind: 'quiz', goal: initialGoal, count: initialCount, idempotencyKey: createIdempotencyKey(), source: 'document', knowledgeBaseId: '' }
    : null)
  const [knowledgeBases, setKnowledgeBases] = useState([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [answers, setAnswers] = useState({})
  const mountedRef = useRef(false)
  const continueKeysRef = useRef(new Map())

  const load = useCallback(async signal => {
    try {
      const result = await getTutorTasks({ threadId, signal })
      if (signal.aborted || !mountedRef.current) return
      setDisabledKinds(Array.isArray(result?.disabled_kinds) ? result.disabled_kinds : [])
      const scoped = (Array.isArray(result?.items) ? result.items : [])
        .filter(task => task.thread_id === threadId)
      const settled = await Promise.allSettled(
        scoped.filter(task => isActiveTutorTask(task) || (task.kind === 'autonomous' && task.state === 'expired'))
          .map(task => reconcileTutorTask(task.task_id, { signal })),
      )
      const reconciled = new Map(settled
        .filter(item => item.status === 'fulfilled' && item.value.thread_id === threadId)
        .map(item => [item.value.task_id, item.value]))
      if (mountedRef.current && !signal.aborted) {
        setLoaded(true)
        setTasks(current => {
          const merged = new Map(current.map(item => [item.task_id, item]))
          for (const item of scoped) {
            const next = reconciled.get(item.task_id) || item
            if (!(merged.get(item.task_id)?.revision > next.revision)) merged.set(item.task_id, next)
          }
          return [...merged.values()]
        })
      }
    } catch {
      // Older servers do not expose task discovery. Chat remains fully usable.
    }
  }, [threadId])

  useEffect(() => {
    mountedRef.current = true
    const controller = new AbortController()
    const initialLoad = setTimeout(() => {
      void load(controller.signal)
      getKnowledgeCapabilities({ signal: controller.signal })
        .then(capabilities => {
          if (!capabilities?.enabled || !capabilities?.available) return null
          return getKnowledgeBases({ signal: controller.signal })
        })
        .then(result => {
          if (mountedRef.current && result) {
            setKnowledgeBases(Array.isArray(result.knowledge_bases) ? result.knowledge_bases : [])
          }
        })
        .catch(() => {})
    }, 0)
    return () => {
      mountedRef.current = false
      clearTimeout(initialLoad)
      controller.abort()
    }
  }, [load])

  useEffect(() => {
    const reconcileVisible = async () => {
      const active = tasks.filter(isActiveTutorTask)
      if (!active.length) return
      const settled = await Promise.allSettled(active.map(task => reconcileTutorTask(task.task_id)))
      if (!mountedRef.current) return
      for (const [index, result] of settled.entries()) {
        if (result.status === 'fulfilled' && result.value.thread_id === active[index].thread_id) {
          replaceTask(result.value)
        }
      }
    }
    window.addEventListener('focus', reconcileVisible)
    return () => window.removeEventListener('focus', reconcileVisible)
  }, [tasks, threadId])

  const openDraft = (action, suggestion = null) => {
    setError('')
    setDraft({
      action,
      kind: action === 'research' ? 'autonomous' : 'quiz',
      goal: action === 'research' ? '' : suggestion?.practice || initialGoal || lastTopic.slice(0, 500),
      count: suggestion ? 1 : 3,
      suggestion,
      variantRetest: Boolean(suggestion?.variantRetest),
      idempotencyKey: createIdempotencyKey(),
      source: knowledgeBaseId ? 'knowledge-base' : 'document',
      knowledgeBaseId: knowledgeBaseId || '',
      scopeThreadId: knowledgeBaseId ? threadId : createIdempotencyKey(),
    })
  }

  const replaceTask = next => {
    setTasks(current => {
      const index = current.findIndex(item => item.task_id === next.task_id)
      if (index < 0) return [next, ...current]
      return current.map(item => item.task_id === next.task_id && !(item.revision > next.revision) ? next : item)
    })
  }

  const start = async event => {
    event.preventDefault()
    if (busy || !draft) return
    const goal = (draft.variantRetest ? draft.suggestion.practice : draft.goal).trim()
    const selectedKnowledgeBase = draft.action === 'research' && draft.source === 'knowledge-base'
      ? draft.knowledgeBaseId
      : null
    if (!selectedKnowledgeBase && !documentId) {
      setError('请先选择学习材料。')
      return
    }
    if (!goal) {
      setError(draft.action === 'research' ? '请填写要查询的问题。' : '请填写练习目标。')
      return
    }
    if (draft.variantRetest && !useMemory) {
      setError('变式复测需要保留原题来源。请重新开启学习记忆，或明确改选普通练习。')
      return
    }
    setBusy(true)
    setError('')
    try {
      const graded = draft.kind === 'quiz' || draft.kind === 'adaptive'
      const selectedGoal = draft.suggestion ? draft.suggestion.goalId : goalId
      const selectedVersion = draft.suggestion ? draft.suggestion.scopeVersion : scopeVersion
      const payload = {
        thread_id: selectedKnowledgeBase ? draft.scopeThreadId : threadId,
        kind: draft.kind,
        document_id: selectedKnowledgeBase ? null : documentId,
        ...(selectedKnowledgeBase && { knowledge_base_id: selectedKnowledgeBase }),
        goal,
        ...(draft.kind === 'quiz' && { count: draft.count }),
        context_memory_allowed: graded ? useMemory : false,
        learning_write_policy: graded ? 'graded_evidence_only' : 'none',
        ...(graded && selectedGoal && Number.isInteger(selectedVersion)
          && { goal_id: selectedGoal, scope_version: selectedVersion }),
        ...(draft.variantRetest && useMemory && {
          variant_of_task_id: draft.suggestion.variantTaskId,
          variant_question_index: draft.suggestion.variantQuestionIndex,
        }),
      }
      const requestDigest = JSON.stringify(payload)
      const idempotencyKey = draft.requestDigest && draft.requestDigest !== requestDigest
        ? createIdempotencyKey()
        : draft.idempotencyKey
      setDraft(current => current && { ...current, requestDigest, idempotencyKey })
      const next = await startTutorTask(payload, { idempotencyKey })
      if (!mountedRef.current) return
      if (next.thread_id !== payload.thread_id) throw new Error('任务返回了不匹配的会话，请刷新后核对。')
      if (next.thread_id === threadId) replaceTask(next)
      setDraft(null)
      onHistoryChange(next)
      if (next.kind !== draft.kind || (next.document_id || null) !== payload.document_id) {
        setError('该会话已有任务，请先继续或收起已有任务。')
      } else if (next.kind !== 'autonomous' && ['active', 'completed'].includes(next.state)) {
        await openTutorTask(next, navigate)
      }
    } catch (startError) {
      setError(startError.message || '无法开始任务，请稍后重试。')
    } finally {
      setBusy(false)
    }
  }

  const reconcile = async task => {
    if (busy) return
    setBusy(true)
    setError('')
    try {
      const next = await reconcileTutorTask(task.task_id)
      if (next.thread_id !== task.thread_id) throw new Error('任务会话不匹配，已忽略本次结果。')
      replaceTask(next)
    } catch (reconcileError) {
      setError(reconcileError.message || '暂时无法核对任务进度。')
    } finally {
      setBusy(false)
    }
  }

  const openExisting = async task => {
    setError('')
    try {
      await openTutorTask(task, navigate)
    } catch (openError) {
      setError(openError.message || '无法打开任务，请先核对进度。')
    }
  }

  const hide = async task => {
    setBusy(true)
    setError('')
    try {
      await hideTutorTask(task.task_id)
      setTasks(current => current.filter(item => item.task_id !== task.task_id))
      onHistoryChange()
    } catch (hideError) {
      setError(hideError.message || '暂时无法收起任务。')
    } finally {
      setBusy(false)
    }
  }

  const continueResearch = async task => {
    const answer = (answers[task.task_id] || '').trim()
    if (!answer || busy) return
    setBusy(true)
    setError('')
    try {
      const requestIdentity = `${task.revision}:${answer}`
      const stored = continueKeysRef.current.get(task.task_id)
      const idempotencyKey = stored?.identity === requestIdentity
        ? stored.key
        : createIdempotencyKey()
      continueKeysRef.current.set(task.task_id, { identity: requestIdentity, key: idempotencyKey })
      const next = await continueTutorTask(
        task.task_id,
        { answer, revision: task.revision },
        { idempotencyKey },
      )
      if (next.thread_id !== task.thread_id) throw new Error('任务会话不匹配，已忽略本次结果。')
      continueKeysRef.current.delete(task.task_id)
      replaceTask(next)
      setAnswers(current => ({ ...current, [task.task_id]: '' }))
    } catch (continueError) {
      setError(continueError.message || '无法继续查询，回答已保留。')
    } finally {
      setBusy(false)
    }
  }

  const cancelResearch = async task => {
    if (busy) return
    setBusy(true)
    setError('')
    try {
      const next = await cancelTutorTask(task.task_id, { revision: task.revision })
      if (next.thread_id !== task.thread_id) throw new Error('任务会话不匹配，已忽略本次结果。')
      replaceTask(next)
    } catch (cancelError) {
      setError(cancelError.message || '无法取消任务。')
    } finally {
      setBusy(false)
    }
  }

  const taskHistory = selectVisibleTutorTasks(tasks, tasks.length)
  const primaryCount = Math.max(1, taskHistory.filter(isActiveTutorTask).length)
  const earlierCount = Math.max(0, taskHistory.length - primaryCount)
  const visibleTasks = showEarlier ? taskHistory : taskHistory.slice(0, primaryCount)
  const latest = tasks.filter(task => task.thread_id === threadId)
    .reduce((newer, task) => !newer || task.updated_at > newer.updated_at ? task : newer, null)
  const canSuggest = loaded && allowCoaching && useMemory && documentId && !draft && !knowledgeBaseId
    && !visibleTasks.some(isActiveTutorTask)
    && (!latest || (latest.state === 'completed' && latest.kind === 'quiz'
      && latest.context_memory_allowed && latest.document_id === documentId))

  return (
    <section className="tutor-tasks" aria-label="学习任务">
      <div className="tutor-task-actions" aria-label="学习方式">
        {!knowledgeBaseId && <button type="button" disabled={busy} onClick={() => openDraft('practice')}>带我练</button>}
        {!disabledKinds.includes('autonomous') && (
          <button type="button" disabled={busy} onClick={() => openDraft('research')}>查资料</button>
        )}
        {!draft && earlierCount > 0 && (
          <button type="button" className="tutor-earlier" aria-expanded={showEarlier}
            onClick={() => setShowEarlier(value => !value)}>
            {showEarlier ? '收起记录' : `更早记录（${earlierCount}）`}
          </button>
        )}
        {children?.length > 0 && useMemory && allowCoaching && documentId && !knowledgeBaseId && !draft && !busy && (
          <div className="tutor-review-links" role="group" aria-label="查阅学习记录">{children}</div>
        )}
      </div>

      {draft && (
        <div className="tutor-task-dialog" role="dialog" aria-modal="false" aria-label={draft.action === 'research' ? '查资料' : '带我练'}>
          <form onSubmit={start}>
            <div className="tutor-task-dialog-head">
              <strong>{draft.action === 'research' ? '查资料' : '带我练'}</strong>
              <button type="button" onClick={() => { setDraft(null); setError('') }} disabled={busy}>取消</button>
            </div>
            {draft.action === 'practice' ? (
              <>
                {draft.suggestion?.variantRetest && (
                  <fieldset className="tutor-task-variant-choice">
                    <legend>本次练习</legend>
                    <label><input type="radio" name="tutor-task-purpose" checked={draft.variantRetest} onChange={() => setDraft({ ...draft, variantRetest: true, kind: 'quiz', count: 1 })} />同知识点变式复测</label>
                    <label><input type="radio" name="tutor-task-purpose" checked={!draft.variantRetest} onChange={() => { setDraft({ ...draft, variantRetest: false }); setError('') }} />改为普通练习</label>
                  </fieldset>
                )}
                {draft.variantRetest && (
                  <p className="tutor-task-variant-note">围绕同一知识点生成 1 道新题。如果与原题过于相似或已经见过，系统会停止出题。</p>
                )}
                {!draft.variantRetest && (
                  <fieldset>
                    <legend>练习方式</legend>
                    <label><input type="radio" name="tutor-task-kind" value="quiz" checked={draft.kind === 'quiz'} onChange={() => setDraft({ ...draft, kind: 'quiz' })} />普通客观题</label>
                    {!disabledKinds.includes('adaptive') && (
                      <label><input type="radio" name="tutor-task-kind" value="adaptive" checked={draft.kind === 'adaptive'} onChange={() => setDraft({ ...draft, kind: 'adaptive' })} />自适应辅导</label>
                    )}
                  </fieldset>
                )}
              </>
            ) : <p>只读查询，不会联网、读取学习记忆或调用画像工具。</p>}
            {draft.action === 'research' && !knowledgeBaseId && knowledgeBases.length > 0 && (
              <fieldset>
                <legend>查询范围</legend>
                <label><input type="radio" name="tutor-task-source" checked={draft.source === 'document'} onChange={() => setDraft({ ...draft, source: 'document' })} />当前材料</label>
                <label><input type="radio" name="tutor-task-source" checked={draft.source === 'knowledge-base'} onChange={() => setDraft({ ...draft, source: 'knowledge-base', knowledgeBaseId: draft.knowledgeBaseId || knowledgeBases[0].id, scopeThreadId: draft.scopeThreadId || createIdempotencyKey() })} />知识库</label>
              </fieldset>
            )}
            {draft.action === 'research' && draft.source === 'knowledge-base' && knowledgeBases.length > 0 && (
              <label>
                <span>知识库</span>
                <select disabled={Boolean(knowledgeBaseId)} value={draft.knowledgeBaseId} onChange={event => setDraft({ ...draft, knowledgeBaseId: event.target.value })}>
                  {knowledgeBases.map(base => <option key={base.id} value={base.id}>{base.name}</option>)}
                </select>
              </label>
            )}
            <label>
              <span>{draft.action === 'research' ? '查询问题' : '练习目标'}</span>
              <textarea
                aria-label={draft.action === 'research' ? '查询问题' : '练习目标'}
                value={draft.variantRetest ? draft.suggestion.practice : draft.goal}
                readOnly={Boolean(draft.variantRetest)}
                maxLength={500}
                rows={2}
                onChange={event => setDraft({ ...draft, goal: event.target.value })}
              />
            </label>
            {draft.kind === 'quiz' && !draft.variantRetest && (
              <label>
                <span>题量</span>
                <select value={draft.count} onChange={event => setDraft({ ...draft, count: Number(event.target.value) })}>
                  {[1, 2, 3, 5, 8, 10].map(count => <option key={count} value={count}>{count} 题</option>)}
                </select>
              </label>
            )}
            {error && <p className="tutor-task-error" role="alert">{error}</p>}
            <footer>
              <small>{draft.source === 'knowledge-base'
                ? (knowledgeBases.find(base => base.id === draft.knowledgeBaseId)?.name || '尚未选择知识库')
                : (documentId || '请在上方选择学习材料')} · {draft.action === 'research'
                ? '不读取学习记忆'
                : `${useMemory ? '参考学习记忆' : '不参考学习记忆'} · 正式作答会记录成绩`}</small>
              <button className="tutor-task-confirm" disabled={busy || disabledKinds.includes(draft.kind)}>{busy ? '正在开始…' : '确认开始'}</button>
            </footer>
          </form>
        </div>
      )}

      {!draft && error && <p className="tutor-task-error" role="alert">{error}</p>}

      {!draft && (canSuggest || visibleTasks.length > 0) && (
        <div className="tutor-task-list">
          {canSuggest && (
            <TutorNextStep
              key={JSON.stringify([threadId, documentId, latest?.task_id, latest?.revision])}
              documentId={documentId} threadId={threadId} taskId={latest?.task_id || null}
              questionCount={latest?.progress?.total}
              onAsk={onAsk} onQuiz={step => openDraft('practice', step)}
              busy={busy || chatLocked} hasDraft={hasDraft}
            />
          )}
          {visibleTasks.map(task => (
            <article key={task.task_id} className="tutor-task-card">
              <div className="tutor-task-card-head">
                <strong>{KIND_LABELS[task.kind] || '学习任务'}</strong>
                <span>{STATE_LABELS[task.state] || task.state}</span>
              </div>
              <small>{task.document_id || (task.knowledge_base_id ? '知识库' : '未绑定材料')}</small>
              {taskSummary(task).length > 90
                ? <details><summary>展开查阅结果</summary><p>{taskSummary(task)}</p></details>
                : taskSummary(task) && <p>{taskSummary(task)}</p>}
              {Array.isArray(task.progress?.citations) && task.progress.citations.length > 0 && (
                <details>
                  <summary>查看来源（{task.progress.citations.length}）</summary>
                  <ol>{task.progress.citations.map((citation, index) => <li key={citation?.url || index}>{citationLabel(citation, index)}</li>)}</ol>
                </details>
              )}
              {task.kind === 'autonomous' && task.state === 'awaiting_user' && task.progress?.question && (
                <label className="tutor-task-answer">
                  <span>{task.progress.question}</span>
                  <textarea value={answers[task.task_id] || ''} onChange={event => setAnswers(current => ({ ...current, [task.task_id]: event.target.value }))} rows={2} />
                </label>
              )}
              <div className="tutor-task-card-actions">
                {task.kind !== 'autonomous' && ['active', 'completed'].includes(task.state) && task.engine_ref && (
                  <button type="button" disabled={busy} onClick={() => void openExisting(task)}>
                    {task.state === 'completed' ? '查看结果' : '继续'}
                  </button>
                )}
                {task.kind === 'autonomous' && task.state === 'awaiting_user' && (
                  <button type="button" disabled={busy || !(answers[task.task_id] || '').trim()} onClick={() => void continueResearch(task)}>继续查询</button>
                )}
                {isActiveTutorTask(task) && (
                  <button type="button" disabled={busy} onClick={() => void reconcile(task)}>核对进度</button>
                )}
                {task.kind === 'autonomous' && isActiveTutorTask(task) && (
                  <button type="button" disabled={busy} onClick={() => void cancelResearch(task)}>取消任务</button>
                )}
                <button type="button" title="从任务列表收起，保留作答记录" disabled={busy} onClick={() => void hide(task)}>收起任务</button>
              </div>
            </article>
          ))}
        </div>
      )}
    </section>
  )
}
