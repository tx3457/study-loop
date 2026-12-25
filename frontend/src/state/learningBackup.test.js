import test from 'node:test'
import assert from 'node:assert/strict'

import {
  LearningBackupError,
  buildLocalBackup,
  mergeBackupIntoStorage,
  serializeBackup,
  validateBackup,
} from './learningBackup.js'

const NOTES_KEY = 'study_notebook_confirmed_notes_v1'
const COURSES_KEY = 'study-loop.courses.v1'

const note = (overrides = {}) => ({
  id: 'note-1',
  text: '线性代数核心概念笔记',
  documentId: 'doc-1',
  conversationId: 'conv-1',
  confirmed: true,
  createdAt: '2026-03-01T08:00:00.000Z',
  updatedAt: '2026-03-01T09:30:00+08:00',
  ...overrides,
})

const course = (overrides = {}) => ({
  id: 'course-1',
  name: '基础数学',
  goal: '掌握矩阵运算',
  documentIds: ['doc-1', 'doc-2'],
  ...overrides,
})

function memoryStore(initial = {}, failKey = null) {
  const values = new Map(Object.entries(initial))
  return {
    getItem(key) { return values.has(key) ? values.get(key) : null },
    setItem(key, value) {
      if (key === failKey) throw new DOMException('quota', 'QuotaExceededError')
      values.set(key, String(value))
    },
    removeItem(key) { values.delete(key) },
  }
}

test('严格验证后端 v1 契约并返回隔离对象', () => {
  const input = {
    version: 1,
    notes: [note(), note({ id: 'note-2', documentId: null, conversationId: null })],
    courses: [course(), course({ id: 'course-2', goal: '', documentIds: [] })],
  }
  const output = validateBackup(input)
  assert.deepEqual(output, input)
  assert.notEqual(output, input)
  assert.notEqual(output.notes[0], input.notes[0])
  assert.notEqual(output.courses[0].documentIds, input.courses[0].documentIds)

  assert.throws(() => validateBackup({ ...input, extra: true }), /不支持的字段/)
  assert.throws(() => validateBackup({ ...input, notes: [note({ extra: true })] }), /不支持的字段/)
  assert.throws(() => validateBackup({ ...input, version: 2 }), /版本 1/)
  assert.throws(() => validateBackup({ ...input, notes: [note(), note()] }), /笔记 id 重复/)
  assert.throws(() => validateBackup({ ...input, courses: [course({ documentIds: ['doc-1', 'doc-1'] })] }), /重复/)
  assert.throws(() => validateBackup({ ...input, notes: [note({ confirmed: false })] }), /confirmed/)
  assert.throws(() => validateBackup({ ...input, notes: [note({ createdAt: '2026-02-30T08:00:00Z' })] }), /日期/)
})

test('从严格可读的本机笔记与课程构造统一备份 JSON', () => {
  const store = memoryStore({
    [NOTES_KEY]: JSON.stringify([note()]),
    [COURSES_KEY]: JSON.stringify([course()]),
  })
  const snapshot = buildLocalBackup(store)
  assert.deepEqual(snapshot, { version: 1, notes: [note()], courses: [course()] })
  assert.deepEqual(JSON.parse(serializeBackup(snapshot)), snapshot)

  store.setItem(NOTES_KEY, '{broken')
  assert.throws(
    () => buildLocalBackup(store),
    error => error instanceof LearningBackupError && error.code === 'CORRUPTED_LOCAL_DATA',
  )
})

test('合并只新增新 id，不覆盖本机同 id，并返回具体计数', () => {
  const localNote = note({ text: '本机版本' })
  const localCourse = course({ goal: '本机目标' })
  const store = memoryStore({
    [NOTES_KEY]: JSON.stringify([localNote]),
    [COURSES_KEY]: JSON.stringify([localCourse]),
  })
  const result = mergeBackupIntoStorage({
    version: 1,
    notes: [note({ text: '远端冲突版本' }), note({ id: 'note-2', text: '新增笔记' })],
    courses: [course({ goal: '远端冲突目标' }), course({ id: 'course-2', name: '新课程' })],
  }, store)

  assert.deepEqual(result, {
    notes: { added: 1, skipped: 1 },
    courses: { added: 1, skipped: 1 },
  })
  const savedNotes = JSON.parse(store.getItem(NOTES_KEY))
  const savedCourses = JSON.parse(store.getItem(COURSES_KEY))
  assert.equal(savedNotes.find(item => item.id === 'note-1').text, '本机版本')
  assert.equal(savedCourses.find(item => item.id === 'course-1').goal, '本机目标')
  assert.equal(savedNotes[0].id, 'note-2')
  assert.equal(savedCourses[0].id, 'course-2')
})

test('课程写入失败会回滚先写入的笔记，不留下半次导入', () => {
  const beforeNotes = JSON.stringify([note()])
  const beforeCourses = JSON.stringify([course()])
  const store = memoryStore({
    [NOTES_KEY]: beforeNotes,
    [COURSES_KEY]: beforeCourses,
  }, COURSES_KEY)

  assert.throws(
    () => mergeBackupIntoStorage({
      version: 1,
      notes: [note({ id: 'note-2' })],
      courses: [course({ id: 'course-2' })],
    }, store),
    error => error instanceof LearningBackupError && error.code === 'STORAGE_WRITE_FAILED',
  )
  assert.equal(store.getItem(NOTES_KEY), beforeNotes)
  assert.equal(store.getItem(COURSES_KEY), beforeCourses)
})

test('拒绝服务器无法读取的空白边界和合并后超限的集合', () => {
  const valid = { version: 1, notes: [note()], courses: [course()] }
  for (const invalid of [
    { notes: [note({ id: ' note-1' })] }, { notes: [note({ text: 'x ' })] },
    { courses: [course({ goal: ' test' })] }, { notes: [note({ createdAt: '0000-02-01T00:00:00Z' })] },
  ]) assert.throws(() => validateBackup({ ...valid, ...invalid }))
  const courses = Array.from({ length: 200 }, (_, n) => course({ id: String(n) }))
  const store = memoryStore({ [COURSES_KEY]: JSON.stringify(courses) })
  assert.throws(() => mergeBackupIntoStorage(valid, store))
  assert.equal(store.getItem(NOTES_KEY), null)
  assert.equal(store.getItem(COURSES_KEY), JSON.stringify(courses))
})
