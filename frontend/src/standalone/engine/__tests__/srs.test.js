// SM-2 与日期工具，和 services/srs.py、services/practice.py 的 resolve_today 逐值对照。

import { describe, test } from 'node:test'
import assert from 'node:assert/strict'

import { addDays, dayNumber, resolveToday } from '../dates.js'
import { pruneDays, streakDays } from '../schedule.js'
import { sm2Update } from '../srs.js'

describe('sm2Update', () => {
  test('答对：1 → 6 → interval × ef，ef 不变', () => {
    assert.deepEqual(sm2Update({ n: 0, ef: 2.5, interval: 0 }, 4), { n: 1, ef: 2.5, interval: 1 })
    assert.deepEqual(sm2Update({ n: 1, ef: 2.5, interval: 1 }, 4), { n: 2, ef: 2.5, interval: 6 })
    assert.deepEqual(sm2Update({ n: 2, ef: 2.5, interval: 6 }, 4), { n: 3, ef: 2.5, interval: 15 })
  })

  test('答错：清零、间隔 1 天、ef 下调但不低于 1.3', () => {
    assert.deepEqual(sm2Update({ n: 3, ef: 2.5, interval: 15 }, 2), { n: 0, ef: 2.18, interval: 1 })
    assert.deepEqual(sm2Update({ n: 0, ef: 1.4, interval: 1 }, 2), { n: 0, ef: 1.3, interval: 1 })
  })

  test('取整与 Python 的 round 一致（.5 取偶）', () => {
    assert.equal(sm2Update({ n: 2, ef: 2.5, interval: 5 }, 4).interval, 12)
    assert.equal(sm2Update({ n: 2, ef: 2.5, interval: 7 }, 4).interval, 18)
  })
})

describe('日期', () => {
  test('解析、加减和非法日期', () => {
    assert.equal(addDays('2026-11-30', 1), '2026-12-01')
    assert.equal(addDays('2024-03-01', -1), '2024-02-29')
    assert.equal(dayNumber('2026-02-30'), null)
    assert.equal(dayNumber('2026-1-1'), null)
  })

  test('报上来的日期最多比设备早 allowPastDays 天、晚一天', () => {
    const today = '2026-11-30'
    assert.equal(resolveToday(null, today), today)
    assert.equal(resolveToday('2026-12-01', today), '2026-12-01')
    assert.equal(resolveToday('2026-12-02', today), today)
    assert.equal(resolveToday('2026-11-28', today), today)
    assert.equal(resolveToday('2026-11-23', today, 30), '2026-11-23')
    assert.equal(resolveToday('2026-10-30', today, 30), today)
  })

  test('连续天数与旧记录清理', () => {
    const days = { '2026-11-28': { answered: 1 }, '2026-11-29': { answered: 2 }, '2026-11-26': { answered: 1 } }
    assert.equal(streakDays(days, '2026-11-30'), 2)
    assert.equal(streakDays({ ...days, '2026-11-30': { answered: 1 } }, '2026-11-30'), 3)
    assert.equal(streakDays({ '2026-11-29': { answered: 0 } }, '2026-11-30'), 0)
    const few = { ...days }
    pruneDays(few, '2026-11-30')
    assert.deepEqual(few, days) // 不超过 120 条时不清理
  })

  test('超过 120 条时只按条数删最旧的，不动当前这段连续学习', () => {
    const today = '2026-11-30'
    const days = {}
    for (let offset = 1; offset <= 100; offset += 1) days[addDays(today, -offset)] = { answered: 1, correct: 1 }
    // 和当前连续不相连的 30 条旧记录，每隔一天一条。
    for (let index = 0; index < 30; index += 1) days[addDays(today, -200 - index * 2)] = { answered: 1, correct: 0 }
    pruneDays(days, today)
    assert.equal(Object.keys(days).length, 120)
    assert.equal(days[addDays(today, -100)]?.answered, 1)
    // 删掉的是最旧的 10 条。
    assert.equal(days[addDays(today, -258)], undefined)
    assert.equal(days[addDays(today, -238)]?.answered, 1)
  })

  test('连续学习本身超过 120 天时一条都不删', () => {
    const today = '2026-11-30'
    const days = {}
    for (let offset = 0; offset < 150; offset += 1) days[addDays(today, -offset)] = { answered: 1, correct: 1 }
    pruneDays(days, today)
    assert.equal(Object.keys(days).length, 150)
    assert.equal(streakDays(days, today), 150)
  })

  test('时钟被拨到将来时，之前那段连续学习也受保护', () => {
    const realToday = '2026-11-30'
    const future = '2027-11-30'
    const days = {}
    for (let offset = 1; offset <= 130; offset += 1) days[addDays(realToday, -offset)] = { answered: 1, correct: 1 }
    days[future] = { answered: 1, correct: 1 }
    pruneDays(days, future)
    assert.equal(Object.keys(days).length, 131)
    assert.equal(streakDays(days, realToday), 130)
  })
})
