// 内存存储，供测试使用。接口与 IndexedDB 实现相同：
//
//   get(store, key)   → 这条记录的副本；没有时为 undefined
//   getAll(store)     → [[key, value], ...]，按 key 排序
//   commit(ops)       → 一组写操作，要么全部生效，要么全部不生效
//     op: { type: 'put', store, key, value } | { type: 'delete', store, key } | { type: 'clear', store }
//
// 读写都复制一份，调用方改动拿到的对象不会影响已存的数据（与 IndexedDB 的结构化克隆一致）。

import { STORE_NAMES } from './constants.js'

function compareKeys(a, b) {
  if (a < b) return -1
  if (a > b) return 1
  return 0
}

export function createMemoryStorage() {
  const stores = new Map(STORE_NAMES.map(name => [name, new Map()]))

  function storeOf(name) {
    const store = stores.get(name)
    if (!store) throw new Error(`未知的存储表：${name}`)
    return store
  }

  return {
    async get(store, key) {
      const value = storeOf(store).get(key)
      return value === undefined ? undefined : structuredClone(value)
    },

    async getAll(store) {
      return [...storeOf(store)]
        .sort(([a], [b]) => compareKeys(a, b))
        .map(([key, value]) => [key, structuredClone(value)])
    },

    async commit(ops) {
      // 先在副本上全部做完，中途出错则什么都不改。
      const staged = new Map()
      const draft = name => {
        if (!staged.has(name)) staged.set(name, new Map(storeOf(name)))
        return staged.get(name)
      }
      for (const op of ops) {
        const target = draft(op.store)
        if (op.type === 'put') target.set(op.key, structuredClone(op.value))
        else if (op.type === 'delete') target.delete(op.key)
        else if (op.type === 'clear') target.clear()
        else throw new Error(`未知的写操作：${op.type}`)
      }
      for (const [name, store] of staged) stores.set(name, store)
    },
  }
}
