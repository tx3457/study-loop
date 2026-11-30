// IndexedDB 适配器打开数据库的几条路径：被别的页面占用、迟到的连接、版本变更后重新打开。
// Node 里没有 IndexedDB，这里用一个只模拟 open 的假工厂；读写本身由浏览器里的端到端测试验证。

import { describe, test } from 'node:test'
import assert from 'node:assert/strict'

import { BLOCKED_MESSAGE, createIndexedDbStorage } from '../storage-indexeddb.js'

function fakeDb() {
  return {
    closed: false,
    objectStoreNames: { contains: () => true },
    close() {
      this.closed = true
    },
    transaction() {
      throw new Error('这个假数据库不支持读写')
    },
  }
}

/** 每次 open 返回一个请求对象，由测试决定何时触发 blocked / success。 */
function fakeFactory() {
  const requests = []
  return {
    requests,
    open() {
      const request = { result: fakeDb() }
      requests.push(request)
      return request
    },
  }
}

describe('createIndexedDbStorage 打开数据库', () => {
  test('被别的页面占用时超时放弃并给出中文说明；迟到的连接被关掉，下次重新打开', async () => {
    const factory = fakeFactory()
    const storage = createIndexedDbStorage({ indexedDB: factory, blockedTimeoutMs: 20 })

    const pending = storage.get('meta', 'state')
    factory.requests[0].onblocked()
    await assert.rejects(pending, { message: BLOCKED_MESSAGE })

    factory.requests[0].onsuccess()
    assert.equal(factory.requests[0].result.closed, true)

    const retry = storage.get('meta', 'state')
    assert.equal(factory.requests.length, 2)
    factory.requests[1].onsuccess()
    await assert.rejects(retry, /不支持读写/)
  })

  test('被占用后在超时前打开成功就照常使用', async () => {
    const factory = fakeFactory()
    const storage = createIndexedDbStorage({ indexedDB: factory, blockedTimeoutMs: 1000 })
    const pending = storage.get('meta', 'state')
    factory.requests[0].onblocked()
    factory.requests[0].onsuccess()
    await assert.rejects(pending, /不支持读写/)
    assert.equal(factory.requests[0].result.closed, false)
  })

  test('别的页面要升级数据库时关闭连接，下次使用时重新打开', async () => {
    const factory = fakeFactory()
    const storage = createIndexedDbStorage({ indexedDB: factory })
    const first = storage.get('meta', 'state')
    factory.requests[0].onsuccess()
    await assert.rejects(first, /不支持读写/)

    const db = factory.requests[0].result
    db.onversionchange()
    assert.equal(db.closed, true)

    const second = storage.get('meta', 'state')
    assert.equal(factory.requests.length, 2)
    factory.requests[1].onsuccess()
    await assert.rejects(second, /不支持读写/)
  })

  test('当前环境没有 IndexedDB 时给出中文说明', async () => {
    const storage = createIndexedDbStorage({ indexedDB: null })
    const original = globalThis.indexedDB
    try {
      globalThis.indexedDB = undefined
      await assert.rejects(storage.get('meta', 'state'), /不支持 IndexedDB/)
    } finally {
      globalThis.indexedDB = original
    }
  })
})
