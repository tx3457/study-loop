// IndexedDB 存储，供 app 使用（Android WebView、Chromium）。接口见 storage-memory.js。
// 每次 commit 是一个 readwrite 事务：一次作答的排期、每日统计、已处理的 review_id 一起落盘。
// 数据库在第一次读写时才打开。

import { STORE_NAMES } from './constants.js'

const DATABASE_VERSION = 1
// 另一个页面占着旧版本的连接不放时，等这么久就放弃，并告诉用户原因。
const BLOCKED_TIMEOUT_MS = 10000
export const BLOCKED_MESSAGE = '数据库被另一个打开的 StudyLoop 页面占用，请关闭其他页面后重试'

function transactionDone(transaction) {
  return new Promise((resolve, reject) => {
    transaction.oncomplete = () => resolve()
    transaction.onerror = () => reject(transaction.error ?? new Error('IndexedDB 写入失败'))
    transaction.onabort = () => reject(transaction.error ?? new Error('IndexedDB 事务被中止'))
  })
}

export function createIndexedDbStorage({
  databaseName = 'studyloop-practice',
  indexedDB,
  blockedTimeoutMs = BLOCKED_TIMEOUT_MS,
} = {}) {
  let opening = null

  function open() {
    if (opening) return opening
    const factory = indexedDB ?? globalThis.indexedDB
    const current = new Promise((resolve, reject) => {
      if (!factory) {
        reject(new Error('当前环境不支持 IndexedDB'))
        return
      }
      let settled = false
      let blockedTimer = null
      const finish = (callback, value) => {
        if (settled) return false
        settled = true
        clearTimeout(blockedTimer)
        callback(value)
        return true
      }
      const forget = () => {
        if (opening === current) opening = null
      }

      const request = factory.open(databaseName, DATABASE_VERSION)
      request.onupgradeneeded = () => {
        const db = request.result
        for (const name of STORE_NAMES) {
          if (!db.objectStoreNames.contains(name)) db.createObjectStore(name)
        }
      }
      request.onblocked = () => {
        clearTimeout(blockedTimer)
        blockedTimer = setTimeout(() => finish(reject, new Error(BLOCKED_MESSAGE)), blockedTimeoutMs)
      }
      request.onsuccess = () => {
        const db = request.result
        if (!finish(resolve, db)) {
          // 已经因为被占用放弃了，这个迟到的连接没人用，关掉。
          db.close()
          return
        }
        // 别的页面要升级数据库时让出连接；连接被关掉（例如系统清理了存储）后也一样，
        // 下次读写时重新打开。
        db.onversionchange = () => {
          db.close()
          forget()
        }
        db.onclose = forget
      }
      request.onerror = () => finish(reject, request.error ?? new Error('打不开 IndexedDB'))
    })
    opening = current
    current.catch(() => {
      if (opening === current) opening = null
    })
    return current
  }

  return {
    async get(store, key) {
      const db = await open()
      const transaction = db.transaction(store, 'readonly')
      const request = transaction.objectStore(store).get(key)
      await transactionDone(transaction)
      return request.result
    },

    async getAll(store) {
      const db = await open()
      const transaction = db.transaction(store, 'readonly')
      const objectStore = transaction.objectStore(store)
      const keys = objectStore.getAllKeys()
      const values = objectStore.getAll()
      await transactionDone(transaction)
      return keys.result.map((key, index) => [key, values.result[index]])
    },

    async commit(ops) {
      if (ops.length === 0) return
      const db = await open()
      const names = [...new Set(ops.map(op => op.store))]
      const transaction = db.transaction(names, 'readwrite', { durability: 'strict' })
      const done = transactionDone(transaction)
      try {
        for (const op of ops) {
          const objectStore = transaction.objectStore(op.store)
          if (op.type === 'put') objectStore.put(op.value, op.key)
          else if (op.type === 'delete') objectStore.delete(op.key)
          else if (op.type === 'clear') objectStore.clear()
          else throw new Error(`未知的写操作：${op.type}`)
        }
      } catch (error) {
        done.catch(() => {})
        try {
          transaction.abort()
        } catch {
          // 事务已经结束，没有可撤销的。
        }
        throw error
      }
      await done
    },
  }
}
