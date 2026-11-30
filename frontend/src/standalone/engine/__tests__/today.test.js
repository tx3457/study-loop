// 今日概览、连续天数与材料管理（对应 tests/test_practice.py 的 TestTodaySummary）。

import { describe, test } from 'node:test'
import assert from 'node:assert/strict'

import { createEngine } from '../engine.js'
import { createMemoryStorage } from '../storage-memory.js'
import {
  answer,
  build,
  createClock,
  createFakeLlm,
  createLatch,
  day,
  metaState,
  question,
  scheduleOf,
  sections,
  setup,
  snapshot,
} from './support.js'

describe('getToday', () => {
  test('计数、今日进度和连续天数', async () => {
    const { engine, clock } = await setup()
    await build(engine)
    for (const offset of [0, 1, 2]) {
      clock.setDay(offset)
      const card = (await engine.startSession({ count: 1 })).cards[0]
      await answer(engine, card, { correct: offset !== 1 })
    }

    const summary = await engine.getToday()

    assert.deepEqual(Object.keys(summary).sort(), [
      'answered_today', 'clock_suspect', 'correct_today', 'daily_goal', 'date', 'decks', 'due_count',
      'new_count', 'streak_days', 'suggested_document_id',
    ])
    assert.equal(summary.clock_suspect, false)
    assert.equal(summary.date, day(2))
    assert.deepEqual([summary.answered_today, summary.correct_today], [1, 1])
    assert.equal(summary.streak_days, 3)
    assert.equal(summary.daily_goal, 10)
    assert.equal(summary.suggested_document_id, 'notes.md')
    const deck = summary.decks[0]
    assert.deepEqual([deck.total, deck.build.status], [9, 'ready'])
    assert.deepEqual([deck.build.covered_chunks, deck.build.total_chunks], [6, 20])
    assert.ok(deck.new + deck.due <= deck.total)

    // 次日早上还没学：连续天数仍从昨天往前数；隔一天没学就归零。
    clock.setDay(3)
    assert.equal((await engine.getToday()).streak_days, 3)
    clock.setDay(4)
    assert.equal((await engine.getToday()).streak_days, 0)
  })

  test('调用方报的日期在设备日期前后一天内才采用', async () => {
    const { engine } = await setup()
    assert.equal((await engine.getToday({ localDate: day(1) })).date, day(1))
    assert.equal((await engine.getToday({ localDate: day(-1) })).date, day(-1))
    assert.equal((await engine.getToday({ localDate: day(-2) })).date, day(0))
    assert.equal((await engine.getToday({ localDate: 'not-a-date' })).date, day(0))
  })

  test('没练过的材料显示为未开始', async () => {
    const { engine } = await setup()
    const summary = await engine.getToday()
    assert.deepEqual([summary.due_count, summary.new_count], [0, 0])
    assert.equal(summary.suggested_document_id, 'notes.md')
    assert.deepEqual(summary.decks[0], {
      document_id: 'notes.md',
      total: 0,
      new: 0,
      due: 0,
      mastered: 0,
      build: { status: 'not_started', covered_chunks: 0, total_chunks: 0, error: null, skipped_windows: 0 },
    })
  })

  test('没有材料时', async () => {
    const { engine } = await setup({ chunkCount: 0 })
    const summary = await engine.getToday()
    assert.deepEqual([summary.decks, summary.suggested_document_id], [[], null])
  })

  test('连续天数超过 120 天也不截断，与当前连续无关的旧记录被清掉', async () => {
    const storage = createMemoryStorage()
    const days = {}
    for (let offset = 1; offset <= 150; offset += 1) days[day(-offset)] = { answered: 3, correct: 2 }
    for (let offset = 300; offset < 320; offset += 1) days[day(-offset)] = { answered: 1, correct: 1 }
    await storage.commit([{ type: 'put', store: 'meta', key: 'state', value: { days, applied: [], last_document_id: null } }])
    const { engine } = await setup({ storage })
    await build(engine)
    const card = (await engine.startSession({ count: 1 })).cards[0]

    const result = await answer(engine, card, { correct: true })

    assert.equal(result.today.streak_days, 151)
    const kept = (await metaState(storage)).days
    assert.equal(Object.keys(kept).length, 151)
    assert.equal(kept[day(-300)], undefined)
  })

  test('每日目标来自设置', async () => {
    const { engine } = await setup()
    await engine.saveSettings({ daily_goal: 25 })
    assert.equal((await engine.getToday()).daily_goal, 25)
  })

  test('生成进行中时题卡状态为 building', async () => {
    const latch = createLatch()
    const { engine } = await setup({
      handler: async (call, number) => {
        await latch.wait()
        return { questions: [question(`题 ${number}`, call.type)] }
      },
    })
    await engine.buildDeck({ documentId: 'notes.md' })
    assert.equal((await engine.getToday()).decks[0].build.status, 'building')
    latch.open()
    await engine.whenIdle()
    assert.equal((await engine.getToday()).decks[0].build.status, 'ready')
  })
})

describe('材料', () => {
  test('导入：切片、按导入顺序列出', async () => {
    const { engine } = await setup()
    const added = await engine.addMaterial({ name: '  other.md ', sections: sections(3) })
    assert.deepEqual(added, { document_id: 'other.md', chunk_count: 3, replaced: false })
    const list = await engine.listMaterials()
    assert.deepEqual(list.map(item => item.document_id), ['notes.md', 'other.md'])
    assert.deepEqual(Object.keys(list[0]).sort(), ['added_at', 'char_count', 'chunk_count', 'document_id'])
    assert.equal(list[1].chunk_count, 3)
    assert.ok(list[1].char_count > 300)
  })

  test('切完没有内容或名称为空时报错', async () => {
    const { engine } = await setup({ chunkCount: 0 })
    await assert.rejects(engine.addMaterial({ name: 'empty.md', sections: [{ text: '  \n\n ', page_number: 1 }] }), /没有可以出题的文字内容/)
    await assert.rejects(engine.addMaterial({ name: ' ', sections: sections(1) }), /名称不能为空/)
    await assert.rejects(engine.addMaterial({ name: 'x.md', sections: 'text' }), /格式不对/)
    assert.deepEqual(await engine.listMaterials(), [])
  })

  test('同名材料重新导入：旧题卡和排期作废，练过的材料自动为新内容备题', async () => {
    const { engine, storage } = await setup()
    await build(engine)
    const old = (await engine.startSession({ count: 1 })).cards[0]
    await answer(engine, old, { correct: false })

    const replaced = await engine.addMaterial({ name: 'notes.md', sections: sections(10, { from: 100 }), replace: true })

    assert.deepEqual(replaced, { document_id: 'notes.md', chunk_count: 10, replaced: true })
    await assert.rejects(answer(engine, old, { correct: true }), { status: 404 })
    assert.deepEqual(await engine.listMistakes(), [])
    assert.deepEqual(await scheduleOf(storage), {})
    assert.deepEqual(await storage.getAll('cards'), [])
    const summary = await engine.getToday()
    assert.deepEqual([summary.decks[0].total, summary.decks[0].build.status], [0, 'not_started'])
    // 作答统计是学习记录，不随材料作废。
    assert.equal(summary.answered_today, 1)

    const session = await engine.startSession({ count: 5 })
    assert.deepEqual(session.cards, [])
    assert.equal(session.deck.build.status, 'building')
    await engine.whenIdle()
    const fresh = await engine.startSession({ count: 5 })
    assert.equal(fresh.cards.length, 5)
    assert.equal((await engine.getToday()).decks[0].build.total_chunks, 10)
    await engine.whenIdle()
  })

  test('重新导入时正在跑的旧生成任务作废，不写入新材料', async () => {
    const latch = createLatch()
    let block = true
    const { engine, storage, llm } = await setup({
      handler: async (call, number) => {
        if (block) await latch.wait()
        return { questions: [question(`题 ${number}`, call.type)] }
      },
    })
    await engine.buildDeck({ documentId: 'notes.md' })
    await engine.addMaterial({ name: 'notes.md', sections: sections(4, { from: 50 }), replace: true })
    block = false
    latch.open()
    await engine.whenIdle()

    assert.deepEqual(await scheduleOf(storage), {})
    assert.equal(await storage.get('decks', 'notes.md'), undefined)
    assert.equal((await engine.getToday()).decks[0].build.status, 'not_started')

    await build(engine)
    assert.ok(llm.calls.at(-1).text.startsWith('第 52 段'))
    assert.equal(Object.keys(await scheduleOf(storage)).length, 2)
  })

  test('删除材料立刻删除它的片段、题卡、排期和进度，并停掉生成', async () => {
    const latch = createLatch()
    let block = false
    const { engine, storage } = await setup({
      handler: async (call, number) => {
        if (block) await latch.wait()
        return { questions: [question(`题 ${number}`, call.type)] }
      },
    })
    await build(engine)
    const card = (await engine.startSession({ count: 1 })).cards[0]
    await engine.whenIdle()
    block = true
    await engine.buildDeck({ documentId: 'notes.md' })

    assert.deepEqual(await engine.deleteMaterial('notes.md'), { document_id: 'notes.md', deleted: true })
    latch.open()
    await engine.whenIdle()

    assert.deepEqual(await engine.listMaterials(), [])
    for (const store of ['materials', 'chunks', 'cards', 'schedule', 'decks']) {
      assert.deepEqual(await storage.getAll(store), [], store)
    }
    await assert.rejects(answer(engine, card, { correct: false }), { status: 404 })
    assert.deepEqual((await metaState(storage)).days, {})
    assert.deepEqual(await engine.deleteMaterial('notes.md'), { document_id: 'notes.md', deleted: false })
  })

  test('数据从存储重新读出后一切照旧', async () => {
    const storage = createMemoryStorage()
    const first = await setup({ storage })
    await build(first.engine)
    const card = (await first.engine.startSession({ count: 1 })).cards[0]
    await answer(first.engine, card, { correct: false })
    await first.engine.whenIdle()
    const before = await first.engine.getToday()

    const clock = createClock()
    const reopened = createEngine({ storage, llm: createFakeLlm(), clock: clock.now })

    assert.deepEqual(await reopened.getToday(), before)
    assert.equal((await reopened.listMistakes())[0].card_id, card.card_id)
    assert.equal((await reopened.getSettings()).api_key, 'sk-test')
  })
})

describe('订阅', () => {
  test('生成开始、每写入一个窗口、结束时通知；取消订阅后不再通知', async () => {
    const { engine } = await setup()
    let count = 0
    const unsubscribe = engine.subscribe(() => {
      count += 1
    })

    await build(engine)
    // 开始 1 次 + 三个窗口各 1 次 + 结束 1 次。
    assert.equal(count, 5)

    unsubscribe()
    await build(engine)
    assert.equal(count, 5)
  })

  test('失败时也通知，订阅方抛错不影响引擎', async () => {
    const { engine, llm } = await setup()
    const seen = []
    engine.subscribe(() => {
      throw new Error('listener bug')
    })
    engine.subscribe(() => {
      seen.push('called')
    })
    llm.failNext = 1
    await build(engine)
    assert.ok(seen.length >= 3)
    assert.equal((await engine.getToday()).decks[0].build.status, 'failed')
  })
})

describe('同名材料', () => {
  test('没有 replace 时抛 409，带上已有材料的概况，数据不动', async () => {
    const { engine, storage } = await setup()
    await assert.rejects(engine.addMaterial({ name: 'notes.md', sections: sections(3, { from: 100 }) }), error => {
      assert.equal(error.status, 409)
      assert.equal(error.code, 'material_exists')
      assert.equal(error.message, '已经有同名的材料')
      assert.deepEqual(Object.keys(error.existing).sort(), ['added_at', 'char_count', 'chunk_count', 'document_id', 'has_progress'])
      assert.deepEqual([error.existing.document_id, error.existing.chunk_count, error.existing.has_progress], ['notes.md', 20, false])
      return true
    })

    await build(engine)
    const before = await snapshot(storage)
    await assert.rejects(
      engine.addMaterial({ name: ' notes.md ', sections: sections(3, { from: 100 }), replace: 'yes' }),
      error => error.status === 409 && error.existing.has_progress === true,
    )
    assert.deepEqual(await snapshot(storage), before)

    const replaced = await engine.addMaterial({ name: 'notes.md', sections: sections(3, { from: 100 }), replace: true })
    assert.deepEqual(replaced, { document_id: 'notes.md', chunk_count: 3, replaced: true })
  })
})

describe('手机时钟被拨乱', () => {
  test('130 天连续记录 → 时钟拨到一年后答一题 → 拨回来：连续天数不归零，那张卡还能正常推进', async () => {
    const storage = createMemoryStorage()
    const days = {}
    for (let offset = 1; offset <= 130; offset += 1) days[day(-offset)] = { answered: 5, correct: 4 }
    await storage.commit([{ type: 'put', store: 'meta', key: 'state', value: { days, applied: [], last_document_id: null } }])
    const { engine, clock } = await setup({ storage })
    await build(engine)
    assert.equal((await engine.getToday()).streak_days, 130)

    clock.setDay(365)
    const card = (await engine.startSession({ count: 3 })).cards[0]
    const future = await answer(engine, card, { correct: true })
    assert.equal(future.applied, true)
    assert.equal(future.next_due, day(366))
    // 拨到将来那天也不会把之前的记录清掉。
    assert.equal(Object.keys((await metaState(storage)).days).length, 131)

    clock.setDay(0)
    const summary = await engine.getToday()
    assert.equal(summary.streak_days, 130)
    assert.equal(summary.clock_suspect, true)
    assert.equal(summary.decks[0].due, 1)

    const session = await engine.startSession({ count: 5 })
    const again = session.cards.find(item => item.card_id === card.card_id)
    assert.equal(again?.kind, 'review')
    const now = await answer(engine, card, { correct: false })
    assert.equal(now.applied, true)
    assert.deepEqual([now.next_due, now.interval_days], [day(1), 1])
    assert.equal(now.today.streak_days, 131)
    const kept = (await metaState(storage)).days
    assert.ok(Object.keys(kept).length <= 131)
    assert.equal(kept[day(-130)]?.answered, 5)
  })

  test('clock_suspect：设备的今天比见过的最晚日期早 2 天以上才提示', async () => {
    const { engine, clock } = await setup()
    clock.setDay(10)
    assert.equal((await engine.getToday()).clock_suspect, false)
    clock.setDay(9)
    assert.equal((await engine.getToday()).clock_suspect, false)
    clock.setDay(8)
    assert.equal((await engine.getToday()).clock_suspect, true)
    clock.setDay(11)
    assert.equal((await engine.getToday()).clock_suspect, false)
  })
})
