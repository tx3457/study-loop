// 题卡生成（对应 tests/test_practice.py 的 TestBuildDeck）。

import { describe, test } from 'node:test'
import assert from 'node:assert/strict'

import {
  BUILD_FAILED_MESSAGE,
  NO_CARDS_MESSAGE,
  NO_CARDS_YET_MESSAGE,
} from '../constants.js'
import {
  INVALID_API_KEY_MESSAGE,
  INVALID_JSON_MESSAGE,
  LlmError,
  NETWORK_MESSAGE,
  NO_API_KEY_MESSAGE,
  RATE_LIMITED_MESSAGE,
  TIMEOUT_MESSAGE,
} from '../llm.js'
import { STORAGE_UNAVAILABLE_MESSAGE } from '../constants.js'
import {
  build,
  contentError,
  createLatch,
  deckRecord,
  question,
  retryableError,
  scheduleOf,
  sections,
  setup,
} from './support.js'

describe('按片段顺序分批生成', () => {
  test('一批三个窗口，按材料顺序出题，之后停下', async () => {
    const { engine, storage, llm } = await setup()

    const result = await engine.buildDeck({ documentId: 'notes.md' })
    assert.equal(result.deck.build.status, 'building')
    await engine.whenIdle()

    assert.deepEqual(llm.calls.map(call => call.type), ['choice', 'choice', 'true_false'])
    assert.ok(llm.calls[0].text.startsWith('第 0 段'))
    assert.ok(llm.calls[1].text.startsWith('第 2 段'))
    assert.ok(llm.calls[2].text.startsWith('第 4 段'))
    assert.ok(llm.calls.every(call => call.text.split('\n\n').length === 2))
    assert.equal(llm.calls[0].apiKey, 'sk-test')
    const deck = await deckRecord(storage)
    assert.deepEqual([deck.status, deck.next_chunk, deck.total_chunks], ['ready', 6, 20])
    assert.equal(Object.keys(await scheduleOf(storage)).length, 9)
    const cards = await storage.getAll('cards')
    assert.equal(cards.length, 9)
    assert.ok(cards.every(([cardId]) => /^pc_[0-9a-f]{24}$/.test(cardId)))
  })

  test('之后的批次接着往后出，直到出完整份材料', async () => {
    const { engine, storage, llm } = await setup()
    for (let round = 0; round < 4; round += 1) await build(engine)

    const deck = await deckRecord(storage)
    assert.deepEqual([deck.status, deck.next_chunk], ['complete', 20])
    // 20 个片段 = 10 个窗口，分 4 批（3 + 3 + 3 + 1）。
    assert.equal(llm.calls.length, 10)
    assert.equal(Object.keys(await scheduleOf(storage)).length, 30)

    const again = await build(engine)
    assert.equal(again.deck.build.status, 'complete')
    assert.equal(llm.calls.length, 10)
  })

  test('重复的题不会加两次', async () => {
    const { engine, storage } = await setup({
      handler: () => ({ questions: [question('同一道题'), question('同 一 道 题')] }),
    })
    await build(engine)
    assert.equal(Object.keys(await scheduleOf(storage)).length, 1)
  })

  test('太短的窗口不调用模型', async () => {
    const { engine, llm } = await setup({ chunkCount: 0 })
    await engine.addMaterial({
      name: 'notes.md',
      sections: [{ text: '目录', page_number: 1 }, ...sections(3, { from: 1 })],
    })
    await build(engine)
    // 第一个窗口含"目录"和下一个片段，够长，正常出题。
    assert.equal(llm.calls.length, 2)
    assert.ok(llm.calls[0].text.startsWith('目录'))

    await engine.addMaterial({ name: 'tiny.md', sections: [{ text: '封面', page_number: 1 }] })
    await build(engine, 'tiny.md')
    assert.equal(llm.calls.length, 2)
    const today = await engine.getToday()
    const tiny = today.decks.find(deck => deck.document_id === 'tiny.md')
    assert.deepEqual([tiny.build.status, tiny.build.error], ['failed', NO_CARDS_MESSAGE])
  })
})

describe('失败与重试', () => {
  test('失败写进状态，重试从失败的窗口接着出', async () => {
    const { engine, storage, llm } = await setup()
    await build(engine)
    llm.failNext = 1

    await build(engine)

    let deck = await deckRecord(storage)
    assert.equal(deck.status, 'failed')
    assert.equal(deck.next_chunk, 6)
    assert.equal(Object.keys(await scheduleOf(storage)).length, 9)
    const summary = await engine.getToday()
    assert.equal(summary.decks[0].build.status, 'failed')
    // 写进去的是具体原因，不是笼统的"生成失败"。
    assert.equal(summary.decks[0].build.error, retryableError().message)
    assert.notEqual(summary.decks[0].build.error, BUILD_FAILED_MESSAGE)

    const callsBefore = llm.calls.length
    await build(engine)
    deck = await deckRecord(storage)
    assert.deepEqual([deck.status, deck.next_chunk], ['ready', 12])
    assert.ok(llm.calls[callsBefore].text.startsWith('第 6 段'))
  })

  test('一批中间的窗口失败时，它前面的窗口照常落盘', async () => {
    const { engine, storage } = await setup({
      handler: (call, number) => {
        if (number === 2) throw retryableError()
        return { questions: [0, 1, 2].map(i => question(`题 ${number}-${i}`)) }
      },
    })
    await build(engine)

    const deck = await deckRecord(storage)
    assert.equal(deck.status, 'failed')
    // 第三个窗口虽然出了题，也要等第二个重试成功后再按顺序写入。
    assert.equal(deck.next_chunk, 2)
    assert.equal(Object.keys(await scheduleOf(storage)).length, 3)
  })

  test('content 类失败跳过这个窗口，不反复重试', async () => {
    const { engine, storage } = await setup({
      handler: (call, number) => {
        if (number === 2) throw contentError()
        return { questions: [0, 1, 2].map(i => question(`题 ${number}-${i}`, call.type)) }
      },
    })
    await build(engine)

    const deck = await deckRecord(storage)
    assert.equal(Object.keys(await scheduleOf(storage)).length, 6)
    assert.deepEqual([deck.status, deck.next_chunk, deck.skipped_windows], ['ready', 6, 1])
  })

  test('返回的 JSON 里没有题目列表时同样跳过这个窗口', async () => {
    const { engine, storage } = await setup({
      handler: (call, number) => (number === 1 ? { answer: '不是题目' } : { questions: [question(`题 ${number}`, call.type)] }),
    })
    await build(engine)
    const deck = await deckRecord(storage)
    assert.deepEqual([deck.status, deck.next_chunk, deck.skipped_windows], ['ready', 6, 1])
  })

  test('同一个窗口连续三次 retryable 失败后跳过它', async () => {
    let attempts = 0
    const { engine, storage } = await setup({
      handler: call => {
        if (call.text.startsWith('第 0 段')) {
          attempts += 1
          throw retryableError('timeout')
        }
        const marker = call.text.slice(0, 5)
        return { questions: [0, 1, 2].map(i => question(`${marker} ${i}`, call.type)) }
      },
    })

    for (const expected of [1, 2, 3]) {
      await build(engine)
      const deck = await deckRecord(storage)
      // 第一个窗口就失败，进度还没有被写过。
      assert.deepEqual([deck.status, deck.next_chunk ?? 0], ['failed', 0])
      assert.deepEqual([deck.fail_at, deck.fail_count], [0, expected])
    }

    // 第四次不再碰那个窗口，直接从后面继续。
    await build(engine)
    const deck = await deckRecord(storage)
    assert.equal(attempts, 3)
    assert.equal(deck.status, 'ready')
    assert.equal(deck.next_chunk, 8)
    assert.equal(deck.skipped_windows, 1)
    assert.equal('fail_at' in deck, false)
    assert.equal(Object.keys(await scheduleOf(storage)).length, 9)
  })

  test('开头的窗口出不了合格的题时继续往后', async () => {
    const { engine, storage, llm } = await setup()
    llm.unusable = 4

    await build(engine)

    // 第一批 3 个窗口都没有合格题目，于是再来一批；其中第 1 个仍不合格，后 2 个出了题。
    assert.equal(llm.calls.length, 6)
    assert.equal(Object.keys(await scheduleOf(storage)).length, 6)
    assert.equal((await deckRecord(storage)).status, 'ready')
  })

  test('还没出成题与整份材料出不了题分开报告', async () => {
    const { engine, storage, llm } = await setup({ chunkCount: 60 })
    llm.unusable = 100

    await build(engine)

    const deck = await deckRecord(storage)
    assert.deepEqual([deck.status, deck.error], ['failed', NO_CARDS_YET_MESSAGE])
    assert.equal(deck.next_chunk, 24) // 12 个窗口后停下，材料还没走完
    assert.notEqual(NO_CARDS_YET_MESSAGE, NO_CARDS_MESSAGE)
  })

  test('整份材料都出不了题：报告可重试的失败，重试从头再来', async () => {
    const { engine, storage, llm } = await setup({ chunkCount: 4 })
    llm.unusable = 10

    await build(engine)
    let deck = await deckRecord(storage)
    assert.deepEqual([deck.status, deck.error, deck.next_chunk], ['failed', NO_CARDS_MESSAGE, 4])
    assert.equal(llm.calls.length, 2)

    const retried = await engine.buildDeck({ documentId: 'notes.md' })
    assert.equal(retried.deck.build.status, 'building')
    await engine.whenIdle()
    assert.equal(llm.calls.length, 4)
    assert.ok(llm.calls[2].text.startsWith('第 0 段'))
    deck = await deckRecord(storage)
    assert.deepEqual([deck.status, deck.error], ['failed', NO_CARDS_MESSAGE])
  })
})

describe('buildDeck 接口', () => {
  test('材料不存在时 404，不启动生成', async () => {
    const { engine, llm } = await setup()
    await assert.rejects(engine.buildDeck({ documentId: 'missing.md' }), { status: 404, message: '材料不存在或已删除' })
    await engine.whenIdle()
    assert.equal(llm.calls.length, 0)
  })

  test('已经出完的材料什么都不做', async () => {
    const { engine, llm } = await setup()
    for (let round = 0; round < 4; round += 1) await build(engine)
    const calls = llm.calls.length

    const result = await engine.buildDeck({ documentId: 'notes.md' })

    assert.equal(result.deck.build.status, 'complete')
    await engine.whenIdle()
    assert.equal(llm.calls.length, calls)
  })

  test('同一份材料同时只跑一个生成任务', async () => {
    const latch = createLatch()
    const { engine, llm } = await setup({
      handler: async (call, number) => {
        await latch.wait()
        return { questions: [question(`题 ${number}`, call.type)] }
      },
    })
    await engine.buildDeck({ documentId: 'notes.md' })
    await engine.buildDeck({ documentId: 'notes.md' })
    latch.open()
    await engine.whenIdle()
    assert.equal(llm.calls.length, 3)
  })
})

describe('模型配置问题', () => {
  test('没填 Key：不调用模型，题卡状态给出可显示的说明', async () => {
    const { engine, storage, llm } = await setup({ apiKey: '' })

    await build(engine)

    assert.equal(llm.calls.length, 0)
    const deck = (await engine.getToday()).decks[0]
    assert.deepEqual([deck.build.status, deck.build.error], ['failed', NO_API_KEY_MESSAGE])
    // 不是这个窗口的问题，不算在窗口的失败次数里。
    assert.equal((await deckRecord(storage)).fail_count, undefined)
  })

  test('Key 无效：中止这一批并显示原因；改好后从原处继续', async () => {
    let broken = true
    const { engine, storage } = await setup({
      handler: (call, number) => {
        if (broken) throw new LlmError(INVALID_API_KEY_MESSAGE, { kind: 'config', code: 'invalid_key', httpStatus: 401 })
        return { questions: [question(`题 ${number}`, call.type)] }
      },
    })
    for (let round = 0; round < 4; round += 1) await build(engine)

    let deck = await deckRecord(storage)
    assert.deepEqual([deck.status, deck.error, deck.next_chunk ?? 0], ['failed', INVALID_API_KEY_MESSAGE, 0])
    assert.equal(deck.fail_count, undefined)

    broken = false
    await build(engine)
    deck = await deckRecord(storage)
    assert.deepEqual([deck.status, deck.next_chunk, deck.skipped_windows ?? 0], ['ready', 6, 0])
  })
})

describe('哪些失败算在窗口头上', () => {
  function failing(error) {
    let broken = true
    const handler = (call, number) => {
      if (broken) throw error
      return { questions: [question(`题 ${number}`, call.type)] }
    }
    return { handler, fix: () => { broken = false } }
  }

  test('断网、限流重试多少次都不跳过内容，错误说明写具体原因', async () => {
    for (const [error, message] of [
      [new LlmError(NETWORK_MESSAGE, { kind: 'retryable', code: 'network' }), NETWORK_MESSAGE],
      [new LlmError(RATE_LIMITED_MESSAGE, { kind: 'retryable', code: 'rate_limited', httpStatus: 429 }), RATE_LIMITED_MESSAGE],
    ]) {
      const { handler, fix } = failing(error)
      const { engine, storage, llm } = await setup({ handler })
      for (let round = 0; round < 5; round += 1) await build(engine)

      let deck = await deckRecord(storage)
      assert.deepEqual([deck.status, deck.error, deck.next_chunk ?? 0], ['failed', message, 0])
      assert.equal(deck.fail_count, undefined)
      assert.equal((await engine.getToday()).decks[0].build.error, message)

      fix()
      const callsBefore = llm.calls.length
      await build(engine)
      deck = await deckRecord(storage)
      assert.ok(llm.calls[callsBefore].text.startsWith('第 0 段'))
      assert.deepEqual([deck.status, deck.next_chunk, deck.skipped_windows ?? 0], ['ready', 6, 0])
    }
  })

  test('超时和 5xx 计入这个窗口的失败次数', async () => {
    for (const error of [
      new LlmError(TIMEOUT_MESSAGE, { kind: 'retryable', code: 'timeout' }),
      retryableError(),
    ]) {
      const { handler } = failing(error)
      const { engine, storage } = await setup({ handler })
      await build(engine)
      await build(engine)
      const deck = await deckRecord(storage)
      assert.deepEqual([deck.fail_at, deck.fail_count, deck.error], [0, 2, error.message])
    }
  })

  test('存储写不进去不算窗口的问题，错误说明写存储的原因', async () => {
    const { engine, storage } = await setup()
    const original = storage.commit
    let failures = 0
    storage.commit = async ops => {
      if (ops.some(op => op.store === 'cards') && failures === 0) {
        failures += 1
        throw new Error('disk error')
      }
      return original(ops)
    }
    await build(engine)
    storage.commit = original
    const deck = await deckRecord(storage)
    assert.deepEqual([deck.status, deck.error, deck.fail_count], ['failed', STORAGE_UNAVAILABLE_MESSAGE, undefined])
  })

  test('跳过的窗口数出现在题卡状态里', async () => {
    const { engine } = await setup({
      handler: (call, number) => {
        if (number === 2) throw contentError()
        return { questions: [question(`题 ${number}`, call.type)] }
      },
    })
    await build(engine)
    assert.equal((await engine.getToday()).decks[0].build.skipped_windows, 1)
  })
})

describe('整批都被服务商以 4xx 拒绝', () => {
  test('不跳过这些窗口：中止这一批，进度不前进，写入服务商的原话', async () => {
    let broken = true
    const said = 'The parameter temperature is not allowed for this model'
    const { engine, storage, llm } = await setup({
      handler: (call, number) => {
        if (broken) throw new LlmError(`模型服务报错（HTTP 400）：${said}`, { kind: 'content', code: 'rejected', httpStatus: 400, detail: said })
        return { questions: [question(`题 ${number}`, call.type)] }
      },
    })
    await build(engine)

    let deck = await deckRecord(storage)
    assert.equal(deck.status, 'failed')
    assert.equal(deck.next_chunk ?? 0, 0)
    assert.equal(deck.skipped_windows ?? 0, 0)
    assert.ok(deck.error.includes(said), deck.error)
    assert.deepEqual(await scheduleOf(storage), {})

    broken = false
    const callsBefore = llm.calls.length
    await build(engine)
    deck = await deckRecord(storage)
    assert.ok(llm.calls[callsBefore].text.startsWith('第 0 段'))
    assert.deepEqual([deck.status, deck.next_chunk, deck.skipped_windows ?? 0], ['ready', 6, 0])
  })

  test('只是返回内容解析不出题目时照常跳过', async () => {
    const { engine, storage } = await setup({
      handler: () => {
        throw new LlmError(INVALID_JSON_MESSAGE, { kind: 'content', code: 'invalid_json' })
      },
    })
    await build(engine)
    // 一张题都没出成时会一直往后试，直到材料走完：不会卡在原地。
    const deck = await deckRecord(storage)
    assert.deepEqual([deck.next_chunk, deck.skipped_windows], [20, 10])
    assert.deepEqual([deck.status, deck.error], ['failed', NO_CARDS_MESSAGE])
  })
})

describe('模型多给的题', () => {
  test('一个窗口最多收 6 道，顺序号不和后面的窗口撞上', async () => {
    const { engine, storage } = await setup({
      chunkCount: 6,
      handler: (call, number) => ({
        questions: Array.from({ length: 2000 }, (_, index) => question(`题 ${number}-${index}`, call.type)),
      }),
    })
    await build(engine)
    const cards = (await storage.getAll('cards')).map(([, card]) => card)
    assert.equal(cards.length, 18)
    const orders = cards.map(card => card.order).sort((a, b) => a - b)
    assert.equal(new Set(orders).size, 18)
    assert.deepEqual(orders, [0, 1, 2, 3, 4, 5, 2000, 2001, 2002, 2003, 2004, 2005, 4000, 4001, 4002, 4003, 4004, 4005])
  })
})
