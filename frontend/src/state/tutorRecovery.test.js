import assert from 'node:assert/strict'
import test from 'node:test'

import {
  clearTutorRecovery,
  readTutorRecovery,
  writeTutorRecovery,
} from './tutorRecovery.js'

function memoryStorage() {
  const values = new Map()
  return {
    getItem: key => values.get(key) ?? null,
    setItem: (key, value) => values.set(key, String(value)),
    removeItem: key => values.delete(key),
  }
}

const request = {
  message: '原问题',
  conversationId: 'conversation-1',
  idempotencyKey: '12345678-request-key',
  documentId: '并发编程.pdf',
  mode: 'exam',
  useMemory: false,
}

test('待确认请求在 session storage 中完整往返', () => {
  const storage = memoryStorage()
  writeTutorRecovery(request, storage)
  assert.deepEqual(readTutorRecovery(storage), request)
})

test('旧请求不能清除后来写入的新请求', () => {
  const storage = memoryStorage()
  writeTutorRecovery(request, storage)
  writeTutorRecovery({ ...request, idempotencyKey: '12345678-newer-key' }, storage)

  assert.equal(clearTutorRecovery(request.idempotencyKey, storage), false)
  assert.equal(readTutorRecovery(storage)?.idempotencyKey, '12345678-newer-key')
})

test('损坏或不完整记录不会变成可重试请求', () => {
  const storage = memoryStorage()
  storage.setItem('study-loop.tutor.recovery.v1', JSON.stringify({ message: '缺少请求标识' }))
  assert.equal(readTutorRecovery(storage), null)
})

test('浏览器禁用会话存储时，读取与清除不会让导师页崩溃', () => {
  const before = Object.getOwnPropertyDescriptor(globalThis, 'sessionStorage')
  Object.defineProperty(globalThis, 'sessionStorage', {
    configurable: true,
    get() { throw new Error('blocked') },
  })
  try {
    assert.equal(readTutorRecovery(), null)
    assert.equal(writeTutorRecovery(request), false)
    assert.equal(clearTutorRecovery(request.idempotencyKey), false)
  } finally {
    if (before) Object.defineProperty(globalThis, 'sessionStorage', before)
    else delete globalThis.sessionStorage
  }
})

test('拒绝改变原设置、截短消息或缺失版本的恢复记录', () => {
  const storage = memoryStorage()
  for (const patch of [{ version: 2 }, { version: undefined }, { useMemory: 'false' },
    { message: 'a'.repeat(16001) }, { documentId: 1 }, { conversationId: 'path/error' }]) {
    storage.setItem('study-loop.tutor.recovery.v1', JSON.stringify({ ...request, version: 1, ...patch }))
    assert.equal(readTutorRecovery(storage), null)
  }
})
