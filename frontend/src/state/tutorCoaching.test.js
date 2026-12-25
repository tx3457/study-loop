import test from 'node:test'
import assert from 'node:assert/strict'
import {
  appendQuestion,
  beginTutorHintCommand,
  completeTutorHintCommand,
  createTutorHintCommandState,
  mergeTutorThreads,
  prepareTeachingStep,
} from './tutorCoaching.js'

test('history coalesces by conversation, keeps chat title and separate same-name materials', () => {
  const chats = [{ conversation_id: 'a', title: '原会话', document_id: '课件', updated_at: 1 }]
  const tasks = [
    { thread_id: 'a', kind: 'quiz', document_id: '课件', updated_at: 7 },
    { thread_id: 'b', kind: 'quiz', document_id: '课件', updated_at: 5 },
    { thread_id: 'c', kind: 'autonomous', knowledge_base_id: 'kb1', updated_at: 6 },
  ]
  const result = mergeTutorThreads(chats, tasks)
  assert.deepEqual(result.map(row => row.conversation_id), ['a', 'c', 'b'])
  assert.equal(result[0].title, '原会话')
  assert.equal(result[0].updated_at, 7)
  assert.equal(result[1].knowledge_base_id, 'kb1')
  assert.equal(chats[0].updated_at, 1)
})

test('only the expected task and a complete scope can prefill an action', () => {
  const fromTask = { action: 'retest', concept: '归并排序', reason: '看过提示', task_id: 't2',
    goal_id: 'g', scope_version: 2, evidence: { question_index: 0, hint_status: 'shown' } }
  assert.equal(prepareTeachingStep(fromTask, 't1'), null)
  assert.equal(prepareTeachingStep(fromTask, null), null)
  assert.equal(prepareTeachingStep({ ...fromTask, scope_version: null }, 't2'), null)
  assert.equal(prepareTeachingStep({ ...fromTask, action: 'send' }, 't2'), null)
  const step = prepareTeachingStep(fromTask, 't2')
  assert.equal(step.goalId, 'g')
  assert.equal(step.scopeVersion, 2)
  assert.match(step.practice, /归并排序/)
  assert.match(step.question, /归并排序/)
  assert.doesNotMatch(step.question, /t2|scope_version/)
})

test('variant retest requires evidence from a valid question in the completed task', () => {
  const suggestion = {
    action: 'retest', concept: '归并排序', reason: '需要换个情境确认掌握', task_id: 't2',
    goal_id: 'g', scope_version: 2,
    evidence: { from_current_task: true, question_index: 1, hint_status: 'none_recorded' },
  }
  const step = prepareTeachingStep(suggestion, 't2', 3)
  assert.equal(step.variantRetest, true)
  assert.equal(step.variantTaskId, 't2')
  assert.equal(step.variantQuestionIndex, 1)

  for (const evidence of [
    { ...suggestion.evidence, from_current_task: false },
    { ...suggestion.evidence, question_index: -1 },
    { ...suggestion.evidence, question_index: 3 },
    { ...suggestion.evidence, question_index: 1.5 },
  ]) {
    const ordinary = prepareTeachingStep({ ...suggestion, evidence }, 't2', 3)
    assert.equal(ordinary.variantRetest, false)
    assert.equal(ordinary.variantTaskId, null)
    assert.equal(ordinary.variantQuestionIndex, null)
  }
  assert.equal(prepareTeachingStep({ ...suggestion, task_id: null }, null, 3).variantRetest, false)
  assert.equal(prepareTeachingStep(suggestion, 't2').variantRetest, false)
})

test('a late suggestion cannot replace an unsent draft or truncate a long one', () => {
  assert.equal(appendQuestion('保留的草稿', '我先复述'), '保留的草稿\n\n我先复述')
  assert.equal(appendQuestion('已有内容\n\n再试', '再试'), '已有内容\n\n再试')
  assert.equal(appendQuestion('字'.repeat(15999), '继续'), null)
})

test('hint retries keep their key until success, then advance revision with a fresh key', () => {
  const command = createTutorHintCommandState(5)
  const keys = ['key-1', 'key-2']
  const createKey = () => keys.shift()
  const first = beginTutorHintCommand(command, 'hint', createKey)
  assert.deepEqual(first, { idempotencyKey: 'key-1', revision: 5 })
  assert.equal(beginTutorHintCommand(command, 'hint', createKey), first)

  completeTutorHintCommand(command, 'hint', { revision: 6 })
  assert.deepEqual(beginTutorHintCommand(command, 'hint', createKey), {
    idempotencyKey: 'key-2', revision: 6,
  })
})
