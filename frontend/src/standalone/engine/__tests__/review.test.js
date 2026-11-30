// 作答规则与错题标记（对应 tests/test_practice.py 的 TestRecordReview）。

import { beforeEach, describe, mock, test } from 'node:test'
import assert from 'node:assert/strict'

import { REVIEW_NOT_SAVED_MESSAGE, STORAGE_FULL_MESSAGE } from '../constants.js'
import { createEngine } from '../engine.js'
import { INTERNAL_ERROR_MESSAGE } from '../errors.js'
import { createMemoryStorage } from '../storage-memory.js'
import { createClock, createFakeLlm, sections } from './support.js'
import { answer, build, day, metaState, scheduleOf, setup, snapshot } from './support.js'

let ctx
let cards

beforeEach(async () => {
  ctx = await setup()
  await build(ctx.engine)
  cards = (await ctx.engine.startSession({ count: 5 })).cards
  await ctx.engine.whenIdle()
})

describe('间隔推进', () => {
  test('答对时间隔 1 天 → 6 天 → 更长', async () => {
    const { engine, clock } = ctx
    const card = cards[0]

    const first = await answer(engine, card, { correct: true })
    assert.deepEqual([first.correct, first.applied, first.interval_days], [true, true, 1])
    assert.equal(first.next_due, day(1))
    assert.deepEqual(first.today, { answered: 1, correct: 1, daily_goal: 10, streak_days: 1 })
    assert.deepEqual(Object.keys(first).sort(), [
      'answer_index', 'applied', 'card_id', 'correct', 'interval_days', 'next_due', 'review_id', 'today',
    ])

    clock.setDay(1)
    const second = await answer(engine, card, { correct: true })
    assert.equal(second.interval_days, 6)
    assert.equal(second.next_due, day(7))

    clock.setDay(7)
    const third = await answer(engine, card, { correct: true })
    assert.ok(third.interval_days > 6)
  })

  test('答错重置：明天再来，并标记为错题', async () => {
    const { engine, clock } = ctx
    const card = cards[0]
    await answer(engine, card, { correct: true })
    clock.setDay(1)

    const result = await answer(engine, card, { correct: false })

    assert.deepEqual([result.correct, result.interval_days, result.next_due], [false, 1, day(2)])
    assert.equal(result.answer_index, card.answer_index)
    const mistakes = await engine.listMistakes()
    assert.equal(mistakes.length, 1)
    assert.deepEqual(mistakes[0], {
      card_id: card.card_id,
      document_id: 'notes.md',
      type: 'choice',
      question: card.question,
      options: card.options,
      answer_index: card.answer_index,
      explanation: card.explanation,
      source: card.source,
      page_number: card.page_number,
      lapses: 1,
      last_wrong_on: day(1),
    })

    // 第二天答对：错题标记清除。
    clock.setDay(2)
    await answer(engine, card, { correct: true })
    assert.deepEqual(await engine.listMistakes(), [])
  })

  test('还没清除的错题再答错只记一条，答错次数累加', async () => {
    const { engine, clock } = ctx
    const card = cards[0]
    await answer(engine, card, { correct: false })
    clock.setDay(1)
    await answer(engine, card, { correct: false })

    const mistakes = await engine.listMistakes()
    assert.equal(mistakes.length, 1)
    assert.deepEqual([mistakes[0].lapses, mistakes[0].last_wrong_on], [2, day(1)])
  })

  test('错题按最近答错的在前', async () => {
    const { engine, clock } = ctx
    await answer(engine, cards[0], { correct: false })
    await answer(engine, cards[1], { correct: false })
    clock.setDay(1)
    await answer(engine, cards[2], { correct: false })
    assert.deepEqual((await engine.listMistakes()).map(row => row.card_id), [
      cards[2].card_id, cards[1].card_id, cards[0].card_id,
    ])
  })

  test('还没到期又答对：不推进，不计数；还没到期答错：重置但不重复计数', async () => {
    const { engine, storage } = ctx
    const card = cards[0]
    const first = await answer(engine, card, { correct: true })

    const again = await answer(engine, card, { correct: true })
    assert.equal(again.applied, false)
    assert.equal(again.interval_days, first.interval_days)
    assert.equal(again.today.answered, 1)

    const wrong = await answer(engine, card, { correct: false })
    assert.equal(wrong.applied, true)
    assert.equal(wrong.today.answered, 1)
    assert.equal((await scheduleOf(storage))[card.card_id].n, 0)
    assert.equal((await engine.listMistakes()).length, 1)
  })

  test('提前答对不会把间隔继续拉长', async () => {
    const { engine, clock } = ctx
    const card = cards[0]
    await answer(engine, card, { correct: true }) // 第 0 天，明天到期
    clock.setDay(1)
    const due = await answer(engine, card, { correct: true }) // 到期复习，6 天后再来
    assert.equal(due.interval_days, 6)

    clock.setDay(3)
    const early = await answer(engine, card, { correct: true })

    assert.equal(early.applied, false)
    assert.deepEqual([early.interval_days, early.next_due], [6, day(7)])
    assert.equal(early.today.answered, 0)
  })
})

describe('幂等与重做', () => {
  test('同一个 reviewId 重发不会重复计分', async () => {
    const { engine, storage } = ctx
    const card = cards[0]
    const first = await answer(engine, card, { correct: true, id: 'review-0001' })
    const before = await snapshot(storage)

    const replay = await answer(engine, card, { correct: true, id: 'review-0001' })

    assert.equal(first.applied, true)
    assert.equal(replay.applied, false)
    assert.equal(replay.next_due, first.next_due)
    assert.equal(replay.today.answered, 1)
    assert.deepEqual(await snapshot(storage), before)
  })

  test('retry 记录作答但不改排期和统计', async () => {
    const { engine, storage } = ctx
    const card = cards[0]
    const wrong = await answer(engine, card, { correct: false })
    const schedule = await scheduleOf(storage)
    const days = (await metaState(storage)).days

    const retry = await answer(engine, card, { correct: true, retry: true })

    assert.deepEqual([retry.correct, retry.applied], [true, false])
    assert.equal(retry.next_due, wrong.next_due)
    assert.equal(retry.today.answered, 1)
    assert.deepEqual(await scheduleOf(storage), schedule)
    assert.deepEqual((await metaState(storage)).days, days)
    assert.equal((await engine.listMistakes()).length, 1)
  })
})

describe('迟到的作答', () => {
  test('算在作答当天', async () => {
    const { engine, storage } = ctx
    const card = cards[0]
    const answeredOn = day(-3)

    const result = await answer(engine, card, { correct: true, localDate: answeredOn })

    assert.equal(result.applied, true)
    assert.equal(result.next_due, day(-2))
    assert.deepEqual((await metaState(storage)).days, { [answeredOn]: { answered: 1, correct: 1 } })
    assert.equal((await scheduleOf(storage))[card.card_id].last, answeredOn)
  })

  test('不回退之后已经复习过的题卡，重发也不会凭空记错题', async () => {
    const { engine, storage, clock } = ctx
    const card = cards[0]
    clock.setDay(3)
    await answer(engine, card, { correct: true })
    const schedule = await scheduleOf(storage)
    const days = (await metaState(storage)).days

    // 第 1 天离线答错的那次，第 3 天之后才送达。
    for (let attempt = 0; attempt < 2; attempt += 1) {
      const late = await answer(engine, card, { correct: false, id: 'review-late-wrong', localDate: day(1) })
      assert.equal(late.applied, false)
    }

    assert.deepEqual(await scheduleOf(storage), schedule)
    assert.deepEqual((await metaState(storage)).days, days)
    assert.deepEqual(await engine.listMistakes(), [])
  })

  test('超过 30 天或来自未来的日期按设备的今天算', async () => {
    const { engine, storage } = ctx
    await answer(engine, cards[0], { correct: true, localDate: day(-31) })
    await answer(engine, cards[1], { correct: true, localDate: day(2) })
    assert.deepEqual(Object.keys((await metaState(storage)).days), [day(0)])
  })
})

describe('出错的作答', () => {
  test('题卡不存在时 404', async () => {
    await assert.rejects(
      ctx.engine.submitReview({ reviewId: 'review-0002', cardId: `pc_${'0'.repeat(24)}`, selectedIndex: 0 }),
      { status: 404, message: '题卡不存在或已作废' },
    )
  })

  test('选项不在题卡上时 422，不留痕迹', async () => {
    const { engine, storage } = ctx
    const before = await snapshot(storage)
    for (const selectedIndex of [9, -1, 1.5, '1']) {
      await assert.rejects(
        engine.submitReview({ reviewId: 'review-0003', cardId: cards[0].card_id, selectedIndex }),
        { status: 422, message: '所选选项不在这张题卡上' },
      )
    }
    assert.deepEqual(await snapshot(storage), before)
    assert.deepEqual(await engine.listMistakes(), [])
  })

  test('reviewId 不合格时 422', async () => {
    await assert.rejects(
      ctx.engine.submitReview({ reviewId: 'short', cardId: cards[0].card_id, selectedIndex: 0 }),
      { status: 422 },
    )
  })

  test('存储写入失败时 503，同一个 reviewId 重发把这次作答补上且只计一次', async () => {
    const { engine, storage } = ctx
    const card = cards[0]
    const original = storage.commit
    storage.commit = async () => {
      throw new Error('disk full')
    }
    await assert.rejects(answer(engine, card, { correct: false, id: 'review-disk-01' }), {
      status: 503,
      message: REVIEW_NOT_SAVED_MESSAGE,
    })
    assert.deepEqual((await metaState(storage)).days, {})
    storage.commit = original

    const resent = await answer(engine, card, { correct: false, id: 'review-disk-01' })
    assert.equal(resent.applied, true)
    assert.deepEqual([resent.today.answered, resent.today.correct], [1, 0])
    assert.equal((await engine.listMistakes()).length, 1)

    const again = await answer(engine, card, { correct: false, id: 'review-disk-01' })
    assert.equal(again.applied, false)
    assert.equal(again.today.answered, 1)
    assert.equal((await scheduleOf(storage))[card.card_id].lapses, 1)
  })

  test('写进去了却报失败：重发不重复计分', async () => {
    const { engine, storage } = ctx
    const card = cards[0]
    const original = storage.commit
    storage.commit = async ops => {
      await original(ops)
      throw new Error('transaction reported failure')
    }
    await assert.rejects(answer(engine, card, { correct: true, id: 'review-disk-02' }), { status: 503 })
    storage.commit = original

    const resent = await answer(engine, card, { correct: true, id: 'review-disk-02' })
    assert.equal(resent.applied, false)
    assert.deepEqual(resent.today, { answered: 1, correct: 1, daily_goal: 10, streak_days: 1 })
  })
})

describe('存储空间不足', () => {
  test('QuotaExceededError 给出 storage_full 和对应的说明，重发能补上', async () => {
    const { engine, storage } = ctx
    const card = cards[0]
    const original = storage.commit
    storage.commit = async () => {
      throw new DOMException('The quota has been exceeded.', 'QuotaExceededError')
    }
    await assert.rejects(answer(engine, card, { correct: true, id: 'review-full-01' }), {
      status: 503,
      code: 'storage_full',
      message: STORAGE_FULL_MESSAGE,
    })
    storage.commit = async () => {
      throw new Error('wrapped', { cause: new DOMException('quota', 'QuotaExceededError') })
    }
    await assert.rejects(answer(engine, card, { correct: true, id: 'review-full-01' }), { code: 'storage_full' })
    storage.commit = original
    assert.equal((await answer(engine, card, { correct: true, id: 'review-full-01' })).applied, true)
  })
})

describe('意料之外的异常', () => {
  test('转成 500 internal，原异常放在 cause 上，之后的作答照常处理', async () => {
    const logged = mock.method(console, 'error', () => {})
    try {
      let broken = false
      let counter = 0
      const engine = createEngine({
        storage: createMemoryStorage(),
        llm: createFakeLlm(),
        clock: createClock().now,
        idFactory: () => (broken ? 'not-hex!' : (counter += 1).toString(16).padStart(32, '0')),
      })
      await engine.saveSettings({ api_key: 'sk-test' })
      await engine.addMaterial({ name: 'notes.md', sections: sections(4) })
      await build(engine)
      const [first] = (await engine.startSession({ count: 1 })).cards

      broken = true
      await assert.rejects(engine.startSession({ count: 1 }), error => {
        assert.equal(error.status, 500)
        assert.equal(error.code, 'internal')
        assert.equal(error.message, INTERNAL_ERROR_MESSAGE)
        assert.ok(error.cause instanceof TypeError)
        return true
      })
      assert.equal(logged.mock.callCount(), 1)

      broken = false
      const result = await answer(engine, first, { correct: true })
      assert.equal(result.applied, true)
    } finally {
      logged.mock.restore()
    }
  })

  test('存储里有离谱的排期数值也不会抛 RangeError', async () => {
    const { storage, clock } = ctx
    const card = cards[0]
    const entry = (await scheduleOf(storage))[card.card_id]
    await storage.commit([{
      type: 'put',
      store: 'schedule',
      key: card.card_id,
      value: { ...entry, seen: 3, n: 3, interval: 1e9, ef: 1e6, due: day(0), last: day(-1) },
    }])
    // 换一个引擎实例从存储重新读。
    const reopened = createEngine({ storage, llm: createFakeLlm(), clock: clock.now })
    const result = await answer(reopened, card, { correct: true })
    assert.equal(result.applied, true)
    assert.ok(result.next_due <= '9999-12-31')
    assert.equal(result.interval_days, 36500)
  })
})
