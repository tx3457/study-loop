// 内存存储适配器：读写互不影响、一组写操作要么全部生效要么全部不生效。

import { describe, test } from 'node:test'
import assert from 'node:assert/strict'

import { createMemoryStorage } from '../storage-memory.js'

describe('createMemoryStorage', () => {
  test('读到的是副本，按 key 排序', async () => {
    const storage = createMemoryStorage()
    const value = { list: [1] }
    await storage.commit([
      { type: 'put', store: 'meta', key: 'b', value },
      { type: 'put', store: 'meta', key: 'a', value: { list: [] } },
    ])
    value.list.push(2)
    const read = await storage.get('meta', 'b')
    read.list.push(3)
    assert.deepEqual(await storage.get('meta', 'b'), { list: [1] })
    assert.deepEqual((await storage.getAll('meta')).map(([key]) => key), ['a', 'b'])
    assert.equal(await storage.get('meta', 'missing'), undefined)
  })

  test('一组写操作中途出错时什么都不改', async () => {
    const storage = createMemoryStorage()
    await storage.commit([{ type: 'put', store: 'decks', key: 'd', value: { n: 1 } }])
    await assert.rejects(storage.commit([
      { type: 'put', store: 'decks', key: 'd', value: { n: 2 } },
      { type: 'delete', store: 'decks', key: 'd' },
      { type: 'explode', store: 'decks', key: 'd' },
    ]))
    assert.deepEqual(await storage.get('decks', 'd'), { n: 1 })
  })

  test('clear、delete 按顺序生效', async () => {
    const storage = createMemoryStorage()
    await storage.commit([
      { type: 'put', store: 'cards', key: 'x', value: 1 },
      { type: 'put', store: 'cards', key: 'y', value: 2 },
    ])
    await storage.commit([
      { type: 'clear', store: 'cards' },
      { type: 'put', store: 'cards', key: 'z', value: 3 },
      { type: 'delete', store: 'cards', key: 'missing' },
    ])
    assert.deepEqual(await storage.getAll('cards'), [['z', 3]])
    await assert.rejects(storage.get('nope', 'x'))
  })
})
