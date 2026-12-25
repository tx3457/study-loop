const TASK_TITLES = { quiz: '客观题练习', adaptive: '自适应辅导', autonomous: '资料查询' }

export function mergeTutorThreads(chats, tasks) {
  const threads = new Map(chats.map(item => [item.conversation_id, item]))
  for (const task of tasks) {
    const id = task.thread_id
    if (!id || !Object.hasOwn(TASK_TITLES, task.kind)) continue
    const chat = threads.get(id)
    if (chat && (chat.document_id ?? null) !== (task.document_id ?? null)) continue
    threads.set(id, {
      conversation_id: id,
      title: chat?.title || TASK_TITLES[task.kind],
      document_id: task.document_id ?? null,
      knowledge_base_id: task.knowledge_base_id ?? null,
      updated_at: Math.max(Number(chat?.updated_at) || 0, Number(task.updated_at) || 0),
    })
  }
  return [...threads.values()].sort((a, b) => b.updated_at - a.updated_at)
}

const MOVES = {
  explain: ['分析错因', 'diagnose', '请先问我当时是怎么想的，再帮我定位出错的那一步。'],
  retest: ['换个例子', 'guide', '请换个情境问我一个问题，先让我自己推理。'],
  diagnose: ['先摸底', 'guide', '请先用一个小问题了解我的基础，等我回答后再讲解。'],
  recall: ['我来复述', 'feynman', '让我先用自己的话复述，再帮我指出一个遗漏。'],
  advance: ['换个情境', 'guide', '请改变一个关键条件，看看我能否把这个方法用到新情境中。'],
}

export function createTutorHintCommandState(revision) {
  return { revision, pending: {}, completed: new Set(), queue: Promise.resolve() }
}

export function beginTutorHintCommand(command, action, createKey) {
  if (action !== 'hint' && command.completed.has(action)) return null
  return command.pending[action] ??= {
    idempotencyKey: createKey(), revision: command.revision,
  }
}

export function completeTutorHintCommand(command, action, result) {
  command.revision = result.revision
  delete command.pending[action]
  if (action !== 'hint') command.completed.add(action)
}

export function prepareTeachingStep(raw, expectedTaskId, questionCount = null) {
  if (!raw || !Object.hasOwn(MOVES, raw.action) || (raw.task_id ?? null) !== expectedTaskId
    || typeof raw.concept !== 'string' || !raw.concept.trim() || raw.concept.length > 80
    || typeof raw.reason !== 'string' || !raw.reason.trim()) return null
  const bound = raw.goal_id != null || raw.scope_version != null
  if (bound && (!raw.goal_id || typeof raw.goal_id !== 'string'
    || !Number.isInteger(raw.scope_version) || raw.scope_version < 1)) return null
  const [label, mode, request] = MOVES[raw.action]
  const questionIndex = raw.evidence?.question_index
  const variantRetest = typeof raw.task_id === 'string' && raw.task_id.length > 0
    && raw.evidence?.from_current_task === true
    && Number.isInteger(questionIndex) && questionIndex >= 0
    && Number.isInteger(questionCount) && questionCount > 0 && questionIndex < questionCount
  return {
    label, mode, concept: raw.concept, reason: raw.reason, evidence: raw.evidence,
    goalId: raw.goal_id ?? null, scopeVersion: raw.scope_version ?? null,
    variantRetest,
    variantTaskId: variantRetest ? raw.task_id : null,
    variantQuestionIndex: variantRetest ? questionIndex : null,
    question: `关于「${raw.concept}」，${request}`,
    practice: `请围绕「${raw.concept}」出一道新情境题，检验我能否独立应用。避免重复原题。`,
  }
}

export function appendQuestion(draft, question) {
  if (draft.endsWith(question)) return draft
  const next = draft ? `${draft}\n\n${question}` : question
  return next.length <= 16000 ? next : null
}
