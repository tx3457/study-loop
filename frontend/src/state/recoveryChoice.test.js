import assert from 'node:assert/strict'
import test from 'node:test'
import { recoveryChoice } from './recoveryChoice.js'

test('only the exact same executor session resumes a pending answer', () => {
  const quiz = { session: { session_id: 'q1' }, pending_answer: { question_index: 0 } }
  const other = { session: { adaptive_session_id: 'q1' }, snapshot: { done: false } }
  assert.equal(recoveryChoice(quiz, 'q1', 'quiz'), 'resume')
  assert.equal(recoveryChoice(quiz, 'q2', 'quiz'), 'conflict')
  assert.equal(recoveryChoice(other, 'q1', 'quiz'), 'conflict')
  assert.equal(recoveryChoice(other, 'q2', 'adaptive'), 'conflict')
  assert.equal(recoveryChoice(null, 'q2', 'quiz'), 'new')
  assert.equal(recoveryChoice(null, '', 'quiz'), 'conflict')
  assert.equal(recoveryChoice({ session: null }, 'q2', 'quiz'), 'conflict')
})

test('completed, acknowledged sessions may be superseded but unconfirmed answers survive', () => {
  const done = { session: { adaptive_session_id: 'a1' }, snapshot: { done: true } }
  assert.equal(recoveryChoice(done, 'a2', 'adaptive'), 'new')
  assert.equal(recoveryChoice({ ...done, pending_submit: {} }, 'a2', 'adaptive'), 'conflict')
  const quiz = { session: { session_id: 'q1' }, intent: { kind: 'standard', request: { count: 2 } },
    acknowledged_answer_count: 2 }
  assert.equal(recoveryChoice(quiz, 'q2', 'quiz'), 'new')
  assert.equal(recoveryChoice({ ...quiz, pending_answer: {} }, 'q2', 'quiz'), 'conflict')
})
