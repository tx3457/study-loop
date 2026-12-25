import assert from 'node:assert/strict'
import test from 'node:test'

import {
  mergeTutorTaskRecoveries,
  normalizeTutorTask,
  selectVisibleTutorTasks,
} from './tutorTasks.js'

test('normalizes a quiz task into a read-only recovery card', () => {
  const task = normalizeTutorTask({
    task_id: 'task-quiz-1',
    thread_id: 'thread-1',
    kind: 'quiz',
    state: 'active',
    document_id: '算法.pdf',
    engine_ref: 'quiz-session-1',
    progress: { answered: 2, total: 5 },
    updated_at: 1798192800,
  })

  assert.deepEqual(task, {
    id: 'task-quiz-1',
    taskId: 'task-quiz-1',
    threadId: 'thread-1',
    kind: 'quiz',
    state: 'active',
    title: '普通客观题',
    documentId: '算法.pdf',
    summary: '已答 2 / 5 题',
    to: '/quiz',
    engineKey: 'quiz:quiz-session-1',
    hasPending: false,
    localOnly: false,
    updatedAt: 1798192800000,
    raw: task.raw,
  })
})

test('merges duplicate server and local recoveries while preserving a pending local answer', () => {
  const tasks = [{
    task_id: 'task-quiz-1',
    kind: 'quiz',
    state: 'active',
    document_id: '算法.pdf',
    engine_ref: 'quiz-session-1',
    progress: { answered: 1, total: 5 },
    updated_at: 1798192800,
  }]
  const local = [{
    id: 'local-quiz',
    kind: 'quiz',
    state: 'active',
    title: '动态规划',
    documentId: '算法.pdf',
    summary: '已答 1 / 5 题',
    to: '/quiz',
    engineKey: 'quiz:quiz-session-1',
    hasPending: true,
    localOnly: true,
    updatedAt: 0,
    raw: null,
  }]

  const merged = mergeTutorTaskRecoveries(tasks, local)

  assert.equal(merged.length, 1)
  assert.equal(merged[0].taskId, 'task-quiz-1')
  assert.equal(merged[0].hasPending, true)
  assert.equal(merged[0].localOnly, false)
  assert.equal(merged[0].summary, '已答 1 / 5 题 · 有待提交答案')
})

test('keeps unrelated local and cross-device tasks in most-recent-first order', () => {
  const tasks = [{
    task_id: 'task-adaptive-1',
    kind: 'adaptive',
    state: 'awaiting_user',
    document_id: '线代.pdf',
    engine_ref: 'adaptive-session-1',
    progress: { turn: 3, summary: '第 3 轮 · 讲解环节' },
    updated_at: 1798196400,
  }]
  const local = [{
    id: 'local-quiz',
    taskId: null,
    threadId: null,
    kind: 'quiz',
    state: 'active',
    title: '继续未完成的测验',
    documentId: '算法.pdf',
    summary: '已答 1 / 4 题',
    to: '/quiz',
    engineKey: 'quiz:quiz-session-2',
    hasPending: false,
    localOnly: true,
    updatedAt: 1,
    raw: null,
  }]

  const merged = mergeTutorTaskRecoveries(tasks, local)

  assert.deepEqual(merged.map(item => item.id), ['task-adaptive-1', 'local-quiz'])
  assert.equal(merged[0].summary, '第 3 轮 · 讲解环节')
})

test('keeps every active task but limits completed history on the tutor surface', () => {
  const tasks = [
    { task_id: 'active-1', state: 'active', updated_at: 10 },
    { task_id: 'done-1', state: 'completed', updated_at: 9 },
    { task_id: 'done-2', state: 'completed', updated_at: 8 },
    { task_id: 'uncertain-1', state: 'uncertain', updated_at: 7 },
    { task_id: 'done-3', state: 'completed', updated_at: 6 },
    { task_id: 'done-4', state: 'completed', updated_at: 5 },
    { task_id: 'cancelled-1', state: 'cancelled', updated_at: 4 },
  ]

  assert.deepEqual(
    selectVisibleTutorTasks(tasks).map(task => task.task_id),
    ['active-1', 'uncertain-1', 'done-1', 'done-2', 'done-3'],
  )
})
