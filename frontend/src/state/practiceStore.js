import { localDateString } from '../api/client.js'

/* ═══════════════════════════════════════════════════════════════════
   碎片练习的本地状态：今日数据缓存、每组题量偏好、预取的一组题卡
   ═══════════════════════════════════════════════════════════════════ */

const TODAY_CACHE_KEY = 'study-loop.practice.today.v1'
const COUNT_KEY = 'study-loop.practice.count.v1'
const CLOCK_NOTICE_KEY = 'study-loop.practice.clock-notice-dismissed.v1'
export const PRACTICE_COUNT_CHOICES = [3, 5, 10]
const DEFAULT_COUNT = 5
const MAX_COUNT = 20
// 预取的题卡只在短时间内可信：放久了到期情况会变，也可能已经在别处答过。
const PREFETCH_TTL_MS = 10 * 60 * 1000
const BUILD_STATUSES = new Set(['not_started', 'building', 'ready', 'complete', 'failed'])

function nonNegative(value) {
  const number = Number(value)
  return Number.isFinite(number) && number > 0 ? Math.floor(number) : 0
}

function text(value) {
  return typeof value === 'string' ? value : ''
}

export function normalizePracticeDeck(value) {
  if (!value || typeof value !== 'object' || !text(value.document_id)) return null
  const build = value.build && typeof value.build === 'object' ? value.build : {}
  const error = text(build.error).trim()
  return {
    document_id: value.document_id,
    total: nonNegative(value.total),
    new: nonNegative(value.new),
    due: nonNegative(value.due),
    mastered: nonNegative(value.mastered),
    build: {
      status: BUILD_STATUSES.has(build.status) ? build.status : 'not_started',
      covered_chunks: nonNegative(build.covered_chunks),
      total_chunks: nonNegative(build.total_chunks),
      error: error || null,
      // 独立版本的引擎才给：跳过了几段出不了题的内容。服务端没有这一项，按 0 处理。
      skipped_windows: nonNegative(build.skipped_windows),
    },
  }
}

export function normalizePracticeToday(value) {
  if (!value || typeof value !== 'object' || !Array.isArray(value.decks)) return null
  return {
    date: text(value.date) || localDateString(),
    due_count: nonNegative(value.due_count),
    new_count: nonNegative(value.new_count),
    answered_today: nonNegative(value.answered_today),
    correct_today: nonNegative(value.correct_today),
    daily_goal: nonNegative(value.daily_goal),
    streak_days: nonNegative(value.streak_days),
    suggested_document_id: text(value.suggested_document_id) || null,
    // 独立版本的引擎才给：手机日期比之前记录到的早，复习安排可能不准。
    clock_suspect: value.clock_suspect === true,
    decks: value.decks.map(normalizePracticeDeck).filter(Boolean),
  }
}

function normalizeCard(value) {
  if (
    !value
    || typeof value !== 'object'
    || !text(value.card_id)
    || !text(value.question).trim()
    || !Array.isArray(value.options)
    || value.options.length < 2
    || value.options.length > 6
    || !value.options.every(option => typeof option === 'string')
    || !Number.isInteger(value.answer_index)
    || value.answer_index < 0
    || value.answer_index >= value.options.length
  ) return null
  return {
    card_id: value.card_id,
    document_id: text(value.document_id),
    type: value.type === 'true_false' ? 'true_false' : 'choice',
    question: value.question.trim(),
    options: value.options,
    answer_index: value.answer_index,
    explanation: text(value.explanation).trim(),
    source: text(value.source).trim(),
    page_number: Number.isInteger(value.page_number) && value.page_number > 0
      ? value.page_number
      : null,
    kind: value.kind === 'review' ? 'review' : 'new',
  }
}

export function normalizePracticeSession(value) {
  if (!value || typeof value !== 'object' || !text(value.session_id) || !Array.isArray(value.cards)) {
    return null
  }
  return {
    session_id: value.session_id,
    date: text(value.date) || localDateString(),
    cards: value.cards.map(normalizeCard).filter(Boolean),
    remaining_due: nonNegative(value.remaining_due),
    remaining_new: nonNegative(value.remaining_new),
    deck: normalizePracticeDeck(value.deck),
  }
}

/** 上次成功取到的今日数据；没有或已损坏时返回 null。 */
export function readPracticeTodayCache() {
  try {
    const raw = globalThis.localStorage?.getItem(TODAY_CACHE_KEY)
    return raw ? normalizePracticeToday(JSON.parse(raw)) : null
  } catch {
    return null
  }
}

export function writePracticeTodayCache(today) {
  try {
    globalThis.localStorage?.setItem(TODAY_CACHE_KEY, JSON.stringify(today))
  } catch {
    // 存不下只意味着下次进页面没有缓存可先显示，不影响本次使用。
  }
}

export function clampPracticeCount(value) {
  const number = Number(value)
  return Number.isInteger(number) && number >= 1 && number <= MAX_COUNT ? number : null
}

export function readPracticeCount() {
  try {
    const stored = Number(globalThis.localStorage?.getItem(COUNT_KEY))
    return PRACTICE_COUNT_CHOICES.includes(stored) ? stored : DEFAULT_COUNT
  } catch {
    return DEFAULT_COUNT
  }
}

export function writePracticeCount(count) {
  try {
    globalThis.localStorage?.setItem(COUNT_KEY, String(count))
  } catch {
    // 记不住题量只是下次回到默认值。
  }
}

/** "手机日期好像不对"的提示是哪天关掉的（YYYY-MM-DD）；没关过返回 null。 */
export function readClockNoticeDismissedOn() {
  try {
    return globalThis.localStorage?.getItem(CLOCK_NOTICE_KEY) || null
  } catch {
    return null
  }
}

export function writeClockNoticeDismissedOn(date) {
  try {
    globalThis.localStorage?.setItem(CLOCK_NOTICE_KEY, date)
  } catch {
    // 记不住只是今天之内再打开时会再提示一次。
  }
}

let prefetched = null

/** 今日页预取的一组题卡，交给练习页直接使用，省去点"开始学习"后的等待。 */
export function savePrefetchedPracticeSession({ count, documentId = null, session }) {
  prefetched = {
    count,
    documentId,
    date: localDateString(),
    savedAt: Date.now(),
    session,
  }
}

/** 取出预取的题卡。不论是否匹配，取一次就作废，避免同一组题被用两次。 */
export function takePrefetchedPracticeSession({ count, documentId = null }) {
  const entry = prefetched
  prefetched = null
  if (
    !entry
    || entry.count !== count
    || entry.documentId !== documentId
    || entry.date !== localDateString()
    || Date.now() - entry.savedAt > PREFETCH_TTL_MS
  ) return null
  return entry.session
}

export function discardPrefetchedPracticeSession() {
  prefetched = null
}
