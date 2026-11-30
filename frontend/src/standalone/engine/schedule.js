// 题卡排期与每日统计的纯函数，规则移植自 services/practice.py。

import {
  DEFAULT_EF,
  MAX_DAYS_KEPT,
  QUALITY_CORRECT,
  QUALITY_WRONG,
} from './constants.js'
import { addDays } from './dates.js'
import { sm2Update } from './srs.js'
import { isPlainObject, toInt } from './util.js'

/**
 * 一张新题卡的排期条目。服务端用一个共享的错题记录库；本地没有，
 * 直接在条目上记"有没有未解决的错"（wrong_open）和最近一次答错的日期。
 */
export function newEntry(documentId, order, hash) {
  return {
    doc: documentId,
    order,
    hash,
    n: 0,
    ef: DEFAULT_EF,
    interval: 0,
    due: null,
    last: null,
    seen: 0,
    lapses: 0,
    wrong_open: false,
    last_wrong_on: null,
    last_wrong_at: null,
  }
}

export function isDue(entry, today) {
  return Boolean(entry.seen) && typeof entry.due === 'string' && entry.due <= today
}

export function isNew(entry) {
  return !entry.seen
}

/** 推进一次排期。entry 必须是调用方自己的副本，这里直接改它。 */
export function applyReview(entry, correct, today) {
  const updated = sm2Update(entry, correct ? QUALITY_CORRECT : QUALITY_WRONG)
  Object.assign(entry, updated)
  entry.due = addDays(today, updated.interval)
  entry.last = today
}

function practised(days, day) {
  if (typeof day !== 'string') return false
  const record = Object.hasOwn(days, day) ? days[day] : null
  return isPlainObject(record) && toInt(record.answered) > 0
}

/** 到 end 为止（含 end）往前连续学习的那些日子。 */
function runEndingAt(days, end) {
  const run = []
  let cursor = end
  while (practised(days, cursor)) {
    run.push(cursor)
    cursor = addDays(cursor, -1)
  }
  return run
}

/** 连续学习天数。今天还没学时从昨天往前数，这样早上打开不会看到 0。 */
export function streakDays(days, today) {
  const end = practised(days, today) ? today : addDays(today, -1)
  return runEndingAt(days, end).length
}

/**
 * 每日记录超过 MAX_DAYS_KEPT 条时，只删最旧的多出来的那几条，直接改 days。
 * 永远不删当前这段连续学习：既包括到今天为止的这段，也包括今天之前最近一次学习
 * 所在的那段——手机时钟被拨到将来时，"今天"并不可信，真正的连续记录在它前面。
 * 只按条数删、不按"今天减多少天"删，时钟拨乱也不会把记录清空。
 */
export function pruneDays(days, today) {
  const keys = Object.keys(days).sort()
  let excess = keys.length - MAX_DAYS_KEPT
  if (excess <= 0) return
  const keep = new Set(runEndingAt(days, today))
  const latestBefore = keys.filter(key => key < today && practised(days, key)).at(-1)
  for (const key of runEndingAt(days, latestBefore)) keep.add(key)
  for (const key of keys) {
    if (excess === 0) break
    if (keep.has(key)) continue
    delete days[key]
    excess -= 1
  }
}
