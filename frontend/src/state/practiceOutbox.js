import { useSyncExternalStore } from 'react'
import {
  createIdempotencyKey,
  localDateString,
  submitPracticeReview,
} from '../api/client.js'

/* ═══════════════════════════════════════════════════════════════════
   碎片练习的作答待发送队列

   答题时界面已经在本地判完对错，上报只是把结果交给服务端安排复习。
   手机网络不稳是常态，所以每次作答先写进 localStorage 再发请求。
   每条带一个固定的 review_id，服务端按它去重，重发多少次都只计一次分。

   失败分三类：
   - 全局问题（断网、401 令牌、403 来源、429 限流）：整轮停下，按退避时间再试。
   - 这一条的问题（5xx、408）：只把这一条往后推（指数退避），其他卡照常发送；
     同一张卡的后续作答排在它后面，保持先后顺序。超过尝试上限后不再自动重发，
     由今日页让学习者选择重试或放弃。
   - 重发也不会成功（404 卡片已作废、422 选项不存在等其他 4xx）：丢弃。

   触发时机：每次作答、online 事件、应用启动，以及按退避时间安排的定时重发
   （设备一直在线时不会有 online 事件）。
   ═══════════════════════════════════════════════════════════════════ */

export const PRACTICE_OUTBOX_STORAGE_KEY = 'study-loop.practice.outbox.v1'
export const PRACTICE_REVIEW_MAX_ATTEMPTS = 8

// 正常情况下队列只有几条；上限只防止长期离线时无限增长。
const MAX_ENTRIES = 300
const BASE_DELAY_MS = 5_000
const MAX_DELAY_MS = 5 * 60_000
// 正常网络下作答在这段时间内就送达了，超过才提示"待同步"，避免每答一题闪一下。
const DELAY_HINT_MS = 3_000
// 另一个标签页正在发送时，稍后再看一眼（它也可能在中途被关掉）。
const LOCK_BUSY_RETRY_MS = 3_000
const MIN_TIMER_MS = 1_000
const LOCK_NAME = 'study-loop.practice.outbox'

const SERVER_SNAPSHOT = Object.freeze({
  pending: 0,
  stalled: 0,
  delayed: false,
  blocked: null,
  persistent: true,
})

const listeners = new Set()
let fallbackQueue = []
let storageAvailable = null
let globalFailure = null
let activeFlush = null
let flushAgain = false
let flushTimer = null
let hintTimer = null
let snapshot = null
let watchingStorage = false

function isEntry(value) {
  return Boolean(value)
    && typeof value === 'object'
    && typeof value.review_id === 'string'
    && value.review_id.length > 0
    && typeof value.card_id === 'string'
    && value.card_id.length > 0
    && (value.session_id === null || typeof value.session_id === 'string')
    && Number.isInteger(value.selected_index)
    && value.selected_index >= 0
    && typeof value.retry === 'boolean'
    && typeof value.local_date === 'string'
}

function normalizeEntry(value) {
  if (!isEntry(value)) return null
  const number = key => (Number.isFinite(value[key]) && value[key] > 0 ? value[key] : 0)
  return {
    ...value,
    queued_at: number('queued_at'),
    attempts: Math.floor(number('attempts')),
    next_attempt_at: number('next_attempt_at'),
  }
}

function backoff(attempts) {
  return Math.min(BASE_DELAY_MS * 2 ** Math.max(0, attempts - 1), MAX_DELAY_MS)
}

function isStalled(entry) {
  return entry.attempts >= PRACTICE_REVIEW_MAX_ATTEMPTS
}

// 第一次用到时试写一次，确认这个浏览器能把队列存下来。
function storageWorks() {
  if (storageAvailable === null) {
    try {
      const probeKey = `${PRACTICE_OUTBOX_STORAGE_KEY}.probe`
      globalThis.localStorage.setItem(probeKey, '1')
      globalThis.localStorage.removeItem(probeKey)
      storageAvailable = true
    } catch {
      storageAvailable = false
    }
  }
  return storageAvailable
}

function readQueue() {
  if (!storageWorks()) return fallbackQueue
  try {
    const raw = globalThis.localStorage.getItem(PRACTICE_OUTBOX_STORAGE_KEY)
    if (!raw) return []
    const parsed = JSON.parse(raw)
    return Array.isArray(parsed) ? parsed.map(normalizeEntry).filter(Boolean) : []
  } catch {
    // 存储在使用中途变得不可读：退回到内存，至少本页面内还能重发。
    storageAvailable = false
    return fallbackQueue
  }
}

function writeQueue(queue) {
  const overflow = queue.slice(0, Math.max(0, queue.length - MAX_ENTRIES))
  const next = queue.slice(-MAX_ENTRIES)
  if (storageWorks()) {
    try {
      if (next.length > 0) {
        globalThis.localStorage.setItem(PRACTICE_OUTBOX_STORAGE_KEY, JSON.stringify(next))
      } else {
        globalThis.localStorage.removeItem(PRACTICE_OUTBOX_STORAGE_KEY)
      }
    } catch {
      storageAvailable = false
    }
  }
  if (!storageAvailable) fallbackQueue = next
  for (const entry of overflow) notify({ type: 'dropped', entry, reason: 'overflow' })
}

function computeSnapshot() {
  const queue = readQueue()
  const now = Date.now()
  const oldest = queue.reduce((min, entry) => Math.min(min, entry.queued_at), Infinity)
  const pending = queue.length
  return {
    pending,
    stalled: queue.filter(isStalled).length,
    delayed: pending > 0 && (
      globalFailure !== null
      || queue.some(entry => entry.attempts > 0)
      || now - oldest >= DELAY_HINT_MS
    ),
    blocked: pending > 0 ? globalFailure?.reason ?? null : null,
    persistent: storageWorks(),
  }
}

function refreshSnapshot() {
  const next = computeSnapshot()
  const changed = !snapshot || Object.keys(next).some(key => next[key] !== snapshot[key])
  if (changed) snapshot = next

  // 作答刚入队时不提示；到了提示时间还没送达，再刷新一次让界面显示出来。
  clearTimeout(hintTimer)
  hintTimer = null
  if (next.pending > 0 && !next.delayed) {
    const oldest = readQueue().reduce((min, entry) => Math.min(min, entry.queued_at), Infinity)
    hintTimer = setTimeout(() => {
      hintTimer = null
      notify({ type: 'change' })
    }, Math.max(0, oldest + DELAY_HINT_MS - Date.now()))
  }
}

function notify(event) {
  refreshSnapshot()
  for (const listener of [...listeners]) listener(event)
}

function updateEntry(reviewId, patch) {
  writeQueue(readQueue().map(entry => (
    entry.review_id === reviewId ? { ...entry, ...patch } : entry
  )))
}

function removeEntry(reviewId) {
  writeQueue(readQueue().filter(entry => entry.review_id !== reviewId))
}

function classify(error) {
  const status = error?.status
  if (!status) return { scope: 'global', reason: 'offline' }
  if (status === 401) return { scope: 'global', reason: 'auth' }
  if (status === 403) {
    return { scope: 'global', reason: error.code === 'origin_not_allowed' ? 'origin' : 'forbidden' }
  }
  if (status === 429) return { scope: 'global', reason: 'rate_limited' }
  if (status >= 500 || status === 408) return { scope: 'entry' }
  return { scope: 'drop' }
}

async function drainOnce() {
  // 某张卡最早的一条还在等待时，这张卡后面的作答也要等，保持先后顺序。
  const waitingCards = new Set()
  for (const snapshotEntry of readQueue()) {
    if (waitingCards.has(snapshotEntry.card_id)) continue
    // 发送前一条期间队列可能变了（其他页面放弃了它之类），以最新的为准。
    const entry = readQueue().find(item => item.review_id === snapshotEntry.review_id)
    if (!entry) continue
    if (isStalled(entry) || entry.next_attempt_at > Date.now()) {
      waitingCards.add(entry.card_id)
      continue
    }
    try {
      const response = await submitPracticeReview({
        reviewId: entry.review_id,
        sessionId: entry.session_id,
        cardId: entry.card_id,
        selectedIndex: entry.selected_index,
        retry: entry.retry,
        localDate: entry.local_date,
      })
      globalFailure = null
      removeEntry(entry.review_id)
      notify({ type: 'synced', entry, response })
    } catch (error) {
      const outcome = classify(error)
      if (outcome.scope === 'global') {
        const attempts = (globalFailure?.attempts ?? 0) + 1
        globalFailure = {
          reason: outcome.reason,
          attempts,
          retryAt: Date.now() + backoff(attempts),
        }
        notify({ type: 'change' })
        return 'blocked'
      }
      // 服务器有响应，说明网络和令牌都没问题。
      globalFailure = null
      if (outcome.scope === 'entry') {
        const attempts = entry.attempts + 1
        updateEntry(entry.review_id, {
          attempts,
          next_attempt_at: Date.now() + backoff(attempts),
        })
        waitingCards.add(entry.card_id)
        notify({ type: 'change' })
        continue
      }
      removeEntry(entry.review_id)
      notify({ type: 'dropped', entry, reason: 'rejected', error })
    }
  }
  return 'done'
}

// 多个标签页共用同一个队列：有 Web Locks 时同一时间只让一个标签页发送。
async function withSendLock(task) {
  const locks = globalThis.navigator?.locks
  if (typeof locks?.request !== 'function') return task()
  return locks.request(LOCK_NAME, { ifAvailable: true }, lock => (lock ? task() : 'busy'))
}

function scheduleRetry(result) {
  clearTimeout(flushTimer)
  flushTimer = null
  const queue = readQueue()
  if (queue.length === 0) return

  let retryAt = null
  if (result === 'busy') {
    retryAt = Date.now() + LOCK_BUSY_RETRY_MS
  } else if (result === 'blocked' && globalFailure) {
    retryAt = globalFailure.retryAt
  } else {
    // 每张卡只看排在最前的那一条：它发出去之前，后面的不会被发送。
    const firstPerCard = new Map()
    for (const entry of queue) {
      if (!firstPerCard.has(entry.card_id)) firstPerCard.set(entry.card_id, entry)
    }
    const times = [...firstPerCard.values()]
      .filter(entry => !isStalled(entry))
      .map(entry => entry.next_attempt_at)
    if (times.length > 0) retryAt = Math.min(...times)
  }
  if (retryAt === null) return
  flushTimer = setTimeout(() => {
    flushTimer = null
    flushPracticeOutbox()
  }, Math.max(MIN_TIMER_MS, retryAt - Date.now()))
}

function watchOtherTabs() {
  if (watchingStorage || typeof window === 'undefined') return
  watchingStorage = true
  // 另一个标签页改了队列（作答、送达、放弃）时，这里的待同步计数也要跟上。
  window.addEventListener('storage', event => {
    if (event.key === PRACTICE_OUTBOX_STORAGE_KEY || event.key === null) {
      notify({ type: 'change' })
    }
  })
}

/** 当前还没送达服务端的作答条数。 */
export function pendingPracticeReviewCount() {
  return readQueue().length
}

/** 还没送达的作答（按作答顺序）。 */
export function pendingPracticeReviews() {
  return readQueue()
}

/**
 * 记下一次作答。review_id 在这里生成并随条目保存，之后无论重发几次都用它。
 * local_date 取作答当时的日期，跨过零点后重发也算在答题的那一天。
 */
export function enqueuePracticeReview({ sessionId = null, cardId, selectedIndex, retry = false }) {
  const entry = {
    review_id: createIdempotencyKey(),
    session_id: sessionId,
    card_id: cardId,
    selected_index: selectedIndex,
    retry: Boolean(retry),
    local_date: localDateString(),
    queued_at: Date.now(),
    attempts: 0,
    next_attempt_at: 0,
  }
  writeQueue([...readQueue(), entry])
  notify({ type: 'queued', entry })
  return entry
}

/**
 * 发送队列里可以发的作答。同一时刻只有一轮在发；发送期间又有新作答进来，
 * 这一轮结束后会接着再发一轮。还有没送达的就按退避时间安排下一次。
 * 返回 true 表示队列已清空。
 */
export function flushPracticeOutbox() {
  if (activeFlush) {
    flushAgain = true
    return activeFlush
  }
  activeFlush = (async () => {
    clearTimeout(flushTimer)
    flushTimer = null
    let result
    do {
      flushAgain = false
      result = await withSendLock(drainOnce)
    } while (result === 'done' && flushAgain)
    scheduleRetry(result)
    return readQueue().length === 0
  })().finally(() => {
    activeFlush = null
  })
  return activeFlush
}

/** 最多等 timeoutMs：服务器挂起时不让页面一直等着补发。 */
export function flushPracticeOutboxWithin(timeoutMs) {
  return Promise.race([
    flushPracticeOutbox(),
    new Promise(resolve => setTimeout(() => resolve(false), timeoutMs)),
  ])
}

/** 学习者选择重试：把超过尝试上限的作答重新计数并立即发送。 */
export function retryStalledPracticeReviews() {
  writeQueue(readQueue().map(entry => (
    isStalled(entry) ? { ...entry, attempts: 0, next_attempt_at: 0 } : entry
  )))
  notify({ type: 'change' })
  return flushPracticeOutbox()
}

/** 学习者选择放弃：删掉超过尝试上限的作答。 */
export function discardStalledPracticeReviews() {
  const queue = readQueue()
  const stalled = queue.filter(isStalled)
  writeQueue(queue.filter(entry => !isStalled(entry)))
  if (stalled.length === 0) notify({ type: 'change' })
  for (const entry of stalled) notify({ type: 'dropped', entry, reason: 'discarded' })
}

/** 订阅队列变化：queued、synced（带服务端响应）、dropped、change。 */
export function subscribePracticeOutbox(listener) {
  watchOtherTabs()
  listeners.add(listener)
  return () => listeners.delete(listener)
}

export function getPracticeOutboxSnapshot() {
  if (!snapshot) refreshSnapshot()
  return snapshot
}

/**
 * 队列状态：pending 待发送条数；stalled 超过尝试上限的条数；delayed 是否该提示
 * "待同步"（发送失败过，或最旧的一条超过几秒还没送达）；blocked 整轮停下的原因
 * （offline / auth / origin / forbidden / rate_limited）；persistent 能否存进本机。
 */
export function usePracticeOutbox() {
  return useSyncExternalStore(
    subscribePracticeOutbox,
    getPracticeOutboxSnapshot,
    () => SERVER_SNAPSHOT,
  )
}
