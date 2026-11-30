// 取题规则（对应 tests/test_practice.py 的 TestStartSession）。

import { describe, test } from 'node:test'
import assert from 'node:assert/strict'

import { answer, build, metaState, question, scheduleOf, sections, setup } from './support.js'

describe('startSession', () => {
  test('新题按材料顺序给出，不调用模型', async () => {
    const { engine, llm } = await setup()
    await build(engine)
    const calls = llm.calls.length

    const session = await engine.startSession({ count: 1 })
    const five = await engine.startSession({ count: 5 })

    assert.equal(llm.calls.length, calls)
    assert.equal(session.cards[0].question, '题 1-0')
    assert.deepEqual(five.cards.map(card => card.kind), Array(5).fill('new'))
    assert.deepEqual(five.cards.map(card => card.question), ['题 1-0', '题 1-1', '题 1-2', '题 2-0', '题 2-1'])
    assert.deepEqual([five.remaining_due, five.remaining_new], [0, 4])
    assert.match(five.session_id, /^ps_[0-9a-f]{16}$/)
    assert.equal(five.date, '2026-11-30')
    const first = five.cards[0]
    assert.deepEqual(Object.keys(first).sort(), [
      'answer_index', 'card_id', 'document_id', 'explanation', 'kind', 'options',
      'page_number', 'question', 'source', 'streak', 'type',
    ])
    assert.deepEqual([first.page_number, first.type, first.streak], [1, 'choice', 0])
    // 选项去掉了模型自带的字母前缀，顺序入库前被打乱；正确答案仍然指向同一项。
    assert.deepEqual([...first.options].sort(), ['丁', '丙', '乙', '甲'].sort())
    assert.equal(first.options[first.answer_index], '乙')
    await engine.whenIdle()
  })

  test('取题不改变排期，只记住新题来自哪份材料', async () => {
    const { engine, storage } = await setup()
    await build(engine)
    const before = await scheduleOf(storage)

    const first = await engine.startSession({ count: 3 })
    const second = await engine.startSession({ count: 3 })

    assert.deepEqual(first.cards.map(card => card.card_id), second.cards.map(card => card.card_id))
    assert.deepEqual(await scheduleOf(storage), before)
    const meta = await metaState(storage)
    assert.deepEqual([meta.days, meta.applied], [{}, []])
    assert.equal(meta.last_document_id, 'notes.md')
  })

  test('到期复习在前，逾期最久的最先', async () => {
    const { engine, clock } = await setup()
    await build(engine)
    const [late, wrong] = (await engine.startSession({ count: 3 })).cards
    await answer(engine, late, { correct: true })
    clock.setDay(1)
    await answer(engine, wrong, { correct: false })
    clock.setDay(3)

    const session = await engine.startSession({ count: 4 })

    assert.deepEqual(session.cards.map(card => card.kind), ['review', 'review', 'new', 'new'])
    assert.equal(session.cards[0].card_id, late.card_id)
    assert.equal(session.cards[1].card_id, wrong.card_id)
    assert.equal(session.cards[0].streak, 1)
    assert.equal(session.cards[1].streak, 0)
    await engine.whenIdle()
  })

  test('复习积压时一组不少于 5 题仍留一题给新内容', async () => {
    const { engine, clock } = await setup()
    await build(engine)
    for (const card of (await engine.startSession({ count: 6 })).cards) {
      await answer(engine, card, { correct: true })
    }
    await engine.whenIdle()
    clock.setDay(1)

    const five = await engine.startSession({ count: 5 })
    const three = await engine.startSession({ count: 3 })

    assert.deepEqual(five.cards.map(card => card.kind), [...Array(4).fill('review'), 'new'])
    assert.equal(five.remaining_due, 2)
    assert.deepEqual(three.cards.map(card => card.kind), Array(3).fill('review'))
    await engine.whenIdle()
  })

  test('按材料取题，材料不存在时 404', async () => {
    const { engine } = await setup()
    await engine.addMaterial({ name: 'other.md', sections: sections(3) })
    await build(engine)
    await build(engine, 'other.md')

    const session = await engine.startSession({ count: 10, documentId: 'other.md' })

    assert.deepEqual(new Set(session.cards.map(card => card.document_id)), new Set(['other.md']))
    assert.equal(session.cards.length, 6)
    assert.equal(session.deck.document_id, 'other.md')
    await assert.rejects(engine.startSession({ count: 5, documentId: 'missing.md' }), { status: 404 })
    await assert.rejects(engine.startSession({ count: 0 }), { status: 422 })
    await assert.rejects(engine.startSession({ count: 21 }), { status: 422 })
  })

  test('材料删除后它的题卡不再出现', async () => {
    const { engine } = await setup()
    await build(engine)
    await engine.deleteMaterial('notes.md')

    const session = await engine.startSession({ count: 5 })
    const summary = await engine.getToday()

    assert.deepEqual(session.cards, [])
    assert.equal(session.deck, null)
    assert.deepEqual([summary.new_count, summary.decks], [0, []])
  })

  test('新题不足时自动续出，只续已经开始的材料', async () => {
    const { engine, llm } = await setup()
    // 没生成过题卡的材料：取题不会悄悄启动生成。
    const empty = await engine.startSession({ count: 5 })
    assert.deepEqual(empty.cards, [])
    assert.equal(empty.deck.build.status, 'not_started')
    await engine.whenIdle()
    assert.equal(llm.calls.length, 0)

    await build(engine)
    const one = await engine.startSession({ count: 1 })
    assert.equal(one.deck.build.status, 'ready') // 还剩 8 道新题，不低于阈值
    await engine.whenIdle()
    assert.equal(llm.calls.length, 3)

    const five = await engine.startSession({ count: 5 })
    assert.equal(five.deck.build.status, 'building')
    await engine.whenIdle()
    assert.equal(llm.calls.length, 6)
    assert.ok(llm.calls[3].text.startsWith('第 6 段'))
  })

  test('已经出完或失败的材料不自动续出', async () => {
    const { engine, llm } = await setup({ chunkCount: 3 })
    await build(engine)
    assert.equal((await engine.startSession({ count: 5 })).deck.build.status, 'complete')
    await engine.whenIdle()
    assert.equal(llm.calls.length, 2)

    const failing = await setup()
    await build(failing.engine)
    failing.llm.failNext = 1
    await build(failing.engine)
    const calls = failing.llm.calls.length
    const session = await failing.engine.startSession({ count: 5 })
    assert.equal(session.deck.build.status, 'failed')
    await failing.engine.whenIdle()
    assert.equal(failing.llm.calls.length, calls)
  })

  test('生成和作答交错进行时互不覆盖', async () => {
    let release
    const gate = new Promise(resolve => {
      release = resolve
    })
    let blocking = false
    const { engine, storage } = await setup({
      handler: async (call, number) => {
        if (blocking) await gate
        return { questions: [0, 1, 2].map(i => question(`题 ${number}-${i}`, call.type)) }
      },
    })
    await build(engine)
    blocking = true
    const session = await engine.startSession({ count: 5 }) // 剩 4 道新题，后台续出
    assert.equal(session.deck.build.status, 'building')

    const results = []
    for (const card of session.cards) results.push(await answer(engine, card, { correct: true }))
    release()
    await engine.whenIdle()

    assert.ok(results.every(result => result.applied))
    const schedule = await scheduleOf(storage)
    assert.equal(Object.keys(schedule).length, 18)
    for (const card of session.cards) assert.equal(schedule[card.card_id].seen, 1)
    assert.equal((await metaState(storage)).days['2026-11-30'].answered, 5)
    assert.equal((await engine.getToday()).decks[0].build.covered_chunks, 12)
  })

  test('续出失败时题卡状态显示失败', async () => {
    const { engine, llm } = await setup()
    await build(engine)
    llm.failNext = 3
    await engine.startSession({ count: 5 })
    await engine.whenIdle()
    const deck = (await engine.getToday()).decks[0]
    assert.deepEqual([deck.build.status, deck.build.covered_chunks], ['failed', 6])
  })
})
