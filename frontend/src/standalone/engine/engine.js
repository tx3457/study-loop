// 碎片练习的本地引擎：出题、排期、练习全部在手机里完成，只有生成题卡时调用模型服务。
// 规则移植自 services/practice.py；getToday / buildDeck / startSession / submitReview 的
// 返回形状与服务端四个接口（models/practice.py）完全一致。
//
// 和服务端有意不同的地方：
//   - 删除材料立即删除它的片段、题卡和排期，没有 30 天宽限期。
//   - 同名材料重新导入要调用方明确 replace: true，替换后旧题卡和排期作废。
//   - 没有共享的错题记录库，错题标记记在题卡的排期条目上。
//   - 一次作答的全部变更在存储的一次提交里落盘，没有快照文件。
//
// 并发：所有读写状态的操作排进一个队列依次执行；后台生成只有"写入一个窗口"这一步进队列，
// 调用模型时不占队列，所以生成和作答可以交错进行而不会互相覆盖。
// 内存里保留一份已提交数据的副本（片段正文除外）：只有存储提交成功后才更新它，
// 提交失败就丢掉它，下次从存储重新读。
//
// 对外的方法只抛 EngineError（带 status、code）或 LlmError（带 kind、code）；
// 意料之外的异常一律转成 status 500、code 'internal'，不让调用方的重发队列卡住。
//
// 手机时钟可能被拨乱：每日记录只按条数清理；见过的最晚日期记在状态里，设备的今天
// 明显早于它时 getToday 给出 clock_suspect；排期日期在设备今天之后的题卡按到期处理。

import { parseBackup } from './backup.js'
import { cardFromQuestion, shuffleCardOptions } from './cards.js'
import { chunkSections } from './chunker.js'
import {
  BACKUP_FORMAT,
  BACKUP_VERSION,
  BUILD_BATCH_WINDOWS,
  BUILD_FAILED_MESSAGE,
  CARD_NOT_FOUND_MESSAGE,
  CLOCK_SUSPECT_DAYS,
  DOCUMENT_NOT_FOUND_MESSAGE,
  INVALID_CHOICE_MESSAGE,
  MASTERED_INTERVAL_DAYS,
  MATERIAL_EXISTS_MESSAGE,
  MAX_APPLIED_REVIEWS,
  MAX_EMPTY_WINDOWS,
  MAX_LATE_REVIEW_DAYS,
  MAX_QUESTIONS_PER_WINDOW,
  MAX_SESSION_CARDS,
  MAX_WINDOW_FAILURES,
  MIN_SESSION_CARDS,
  MIN_WINDOW_CHARS,
  NO_CARDS_MESSAGE,
  NO_CARDS_YET_MESSAGE,
  ORDER_STRIDE,
  QUESTIONS_PER_WINDOW,
  REVIEW_NOT_SAVED_MESSAGE,
  STORAGE_FULL_MESSAGE,
  STORAGE_UNAVAILABLE_MESSAGE,
  TOPUP_THRESHOLD,
  WINDOW_CHUNKS,
} from './constants.js'
import { daysBetween, isIsoDate, localDateString, resolveToday } from './dates.js'
import { EngineError, internal, invalid } from './errors.js'
import { LlmError, NO_API_KEY_MESSAGE, shouldRetryGeneration } from './llm.js'
import { buildQuestionMessages, CONNECTION_TEST_MESSAGES } from './prompt.js'
import {
  applyReview,
  isDue,
  isNew,
  newEntry,
  pruneDays,
  streakDays,
} from './schedule.js'
import { readSettings, validateSettingsPatch } from './settings.js'
import { charLength, isPlainObject, toInt } from './util.js'

// 片段正文可能很大，不放进内存副本，出题和导出时再读。
const MIRRORED_STORES = ['materials', 'cards', 'schedule', 'decks', 'meta']
const STATE_KEY = 'state'
const SETTINGS_KEY = 'settings'
const REVIEW_ID_PATTERN = /^[A-Za-z0-9_-]{8,64}$/
const MAX_NAME_CHARS = 512
const CONNECTION_TEST_TIMEOUT_MS = 30000

/** 材料被删除或换了内容，这一次生成作废：不落盘，也不记失败。 */
class StaleBuildError extends Error {}

function defaultIdFactory() {
  const bytes = new Uint8Array(16)
  globalThis.crypto.getRandomValues(bytes)
  return Array.from(bytes, byte => byte.toString(16).padStart(2, '0')).join('')
}

/** 并发上限：所有材料的出题请求共用，连着给几份材料备题也不会一下子撞上限流。 */
function createGate(limit) {
  let active = 0
  const waiting = []
  return async function run(task) {
    if (active < limit) active += 1
    else await new Promise(resolve => waiting.push(resolve))
    try {
      return await task()
    } finally {
      const next = waiting.shift()
      // 名额直接交给排队的下一个，避免中途被新来的抢走而超过上限。
      if (next) next()
      else active -= 1
    }
  }
}

function compareText(a, b) {
  if (a < b) return -1
  if (a > b) return 1
  return 0
}

/** 排期日期在设备今天之后：手机时钟曾被拨到将来，这张卡的排期不可信，按到期处理。 */
function clockSkewed(entry, deviceDay) {
  return Boolean(entry.seen) && typeof entry.last === 'string' && entry.last > deviceDay
}

function dueNow(entry, today, deviceDay) {
  return isDue(entry, today) || clockSkewed(entry, deviceDay)
}

function isQuotaError(error) {
  return error?.name === 'QuotaExceededError' || error?.cause?.name === 'QuotaExceededError'
}

function storageError(error, message = STORAGE_UNAVAILABLE_MESSAGE) {
  if (isQuotaError(error)) {
    return new EngineError(STORAGE_FULL_MESSAGE, 503, { code: 'storage_full', cause: error })
  }
  return new EngineError(message, 503, { code: 'storage_unavailable', cause: error })
}

function notFound(message) {
  return new EngineError(message, 404, { code: 'not_found' })
}

/** 服务商以 4xx 拒绝了这个窗口（不包括返回内容解析不出题目）。 */
function isHttpRejection(error) {
  return error instanceof LlmError
    && error.kind === 'content'
    && Number.isInteger(error.httpStatus)
    && error.httpStatus >= 400
    && error.httpStatus < 500
}

/**
 * 这次失败可能和这段内容本身有关，才计入这个窗口的失败次数（连续三次后跳过它）：
 * 超时、5xx，以及整批窗口都被服务商以 4xx 拒绝。断网、限流、配置问题、存储出错都不算。
 */
function blamesWindow(error) {
  if (!(error instanceof LlmError)) return false
  if (error.code === 'provider_rejected') return true
  return error.kind === 'retryable'
    && (error.code === 'timeout' || (error.code === 'unavailable' && error.httpStatus >= 500))
}

/** 意料之外的异常转成统一的 500，原异常放在 cause 上。 */
function publicError(error) {
  if (error instanceof EngineError || error instanceof LlmError) return error
  console.error('[练习引擎] 处理时出错', error)
  return internal(error)
}

function put(store, key, value) {
  return { type: 'put', store, key, value }
}

function remove(store, key) {
  return { type: 'delete', store, key }
}

function cardView(card, entry, kind) {
  if (
    !isPlainObject(card)
    || !Array.isArray(card.options)
    || !Number.isInteger(card.answer_index)
    || card.answer_index < 0
    || card.answer_index >= card.options.length
    || typeof card.question !== 'string'
  ) {
    return null
  }
  return {
    card_id: card.card_id,
    document_id: card.document_id,
    type: card.type === 'true_false' ? 'true_false' : 'choice',
    question: card.question,
    options: card.options.map(option => String(option)),
    answer_index: card.answer_index,
    explanation: String(card.explanation || ''),
    source: String(card.source || ''),
    page_number: Number.isInteger(card.page_number) ? card.page_number : null,
    kind,
    streak: Math.max(0, toInt(entry.n)),
  }
}

/**
 * storage：存储适配器（createMemoryStorage / createIndexedDbStorage）。
 * llm：{ completeJson({ baseUrl, apiKey, model, messages, signal }) }，见 createFetchLlm。
 * clock：() => 毫秒时间戳或 Date，默认 Date.now。"今天"按设备本地时区算。
 * idFactory：() => 随机的十六进制串（至少 24 位更好），用于题卡、组、材料版本的编号。
 */
export function createEngine({ storage, llm, clock = Date.now, idFactory = defaultIdFactory } = {}) {
  if (!storage || typeof storage.commit !== 'function') {
    throw new TypeError('createEngine 需要一个存储适配器')
  }
  if (!llm || typeof llm.completeJson !== 'function') {
    throw new TypeError('createEngine 需要一个带 completeJson 的模型调用对象')
  }

  let mirror = null
  let tail = Promise.resolve()
  const builds = new Map()
  const running = new Set()
  const listeners = new Set()
  const gate = createGate(BUILD_BATCH_WINDOWS)

  // ── 基础设施 ──────────────────────────────────────────────────────────────
  function nowMs() {
    const value = clock()
    return value instanceof Date ? value.getTime() : Number(value)
  }

  function nowIso() {
    return new Date(nowMs()).toISOString()
  }

  function deviceToday() {
    return localDateString(new Date(nowMs()))
  }

  function newHex(length) {
    let hex = ''
    while (hex.length < length) {
      const part = String(idFactory()).toLowerCase()
      if (!/^[0-9a-f]+$/.test(part)) throw new TypeError('idFactory 必须返回十六进制字符串')
      hex += part
    }
    return hex.slice(hex.length - length)
  }

  function serial(task) {
    const run = tail.then(task)
    tail = run.catch(() => {})
    return run
  }

  async function ensureLoaded() {
    if (mirror) return
    const loaded = {}
    try {
      for (const name of MIRRORED_STORES) loaded[name] = new Map(await storage.getAll(name))
    } catch (error) {
      throw storageError(error)
    }
    mirror = loaded
  }

  /** 排进队列执行；执行前确保内存副本可用。 */
  function locked(task) {
    return serial(async () => {
      await ensureLoaded()
      return task()
    })
  }

  async function commit(ops, failureMessage = STORAGE_UNAVAILABLE_MESSAGE) {
    if (ops.length === 0) return
    try {
      await storage.commit(ops)
    } catch (error) {
      // 不确定写进去了多少：丢掉内存副本，下次以存储里的为准。
      // 这样同一个 review_id 重发时，写进去了就不重复计分，没写进去就补上。
      mirror = null
      throw storageError(error, failureMessage)
    }
    for (const op of ops) {
      const target = mirror[op.store]
      if (!target) continue
      if (op.type === 'put') target.set(op.key, op.value)
      else if (op.type === 'delete') target.delete(op.key)
      else if (op.type === 'clear') target.clear()
    }
  }

  async function readStore(read) {
    try {
      return await read()
    } catch (error) {
      throw storageError(error)
    }
  }

  function notify() {
    for (const listener of [...listeners]) {
      try {
        listener()
      } catch {
        // 订阅方自己的错误不影响引擎。
      }
    }
  }

  // ── 读状态（只在队列里调用）────────────────────────────────────────────────
  function metaState() {
    const stored = mirror.meta.get(STATE_KEY)
    const state = isPlainObject(stored) ? stored : {}
    return {
      days: isPlainObject(state.days) ? { ...state.days } : {},
      applied: Array.isArray(state.applied) ? state.applied.filter(id => typeof id === 'string') : [],
      last_document_id: typeof state.last_document_id === 'string' ? state.last_document_id : null,
      // 见过的最晚日期（设备时钟），用来发现手机时间被拨乱。
      max_seen_date: isIsoDate(state.max_seen_date) ? state.max_seen_date : null,
    }
  }

  /** 把设备的今天记进 max_seen_date（只往后记）；返回是否有变化。 */
  function noteSeenDate(meta, deviceDay) {
    if (meta.max_seen_date !== null && meta.max_seen_date >= deviceDay) return false
    meta.max_seen_date = deviceDay
    return true
  }

  function currentSettings() {
    return readSettings(mirror.meta.get(SETTINGS_KEY))
  }

  function orderedMaterials() {
    return [...mirror.materials.values()].sort((a, b) => toInt(a.seq) - toInt(b.seq))
  }

  function documentIds() {
    return orderedMaterials().map(material => material.document_id)
  }

  /** 当前有效的排期条目：[card_id, entry]，材料还在。 */
  function liveEntries() {
    const entries = []
    for (const [cardId, entry] of mirror.schedule) {
      if (isPlainObject(entry) && mirror.materials.has(entry.doc)) entries.push([cardId, entry])
    }
    return entries
  }

  function entriesOf(documentId) {
    return liveEntries().filter(([, entry]) => entry.doc === documentId)
  }

  function todayProgress(meta, today) {
    const record = isPlainObject(meta.days[today]) ? meta.days[today] : {}
    return {
      answered: toInt(record.answered),
      correct: toInt(record.correct),
      daily_goal: currentSettings().daily_goal,
      streak_days: streakDays(meta.days, today),
    }
  }

  function deckView(documentId, today) {
    const deviceDay = deviceToday()
    const entries = entriesOf(documentId).map(([, entry]) => entry)
    const deck = mirror.decks.get(documentId) ?? {}
    let status
    if (builds.has(documentId)) status = 'building'
    else if (['ready', 'complete', 'failed'].includes(deck.status)) status = deck.status
    else status = entries.length ? 'ready' : 'not_started'
    const totalChunks = Math.max(0, toInt(deck.total_chunks))
    const covered = Math.min(Math.max(0, toInt(deck.next_chunk)), totalChunks)
    return {
      document_id: documentId,
      total: entries.length,
      new: entries.filter(isNew).length,
      due: entries.filter(entry => dueNow(entry, today, deviceDay)).length,
      mastered: entries.filter(
        entry => entry.seen && toInt(entry.interval) >= MASTERED_INTERVAL_DAYS,
      ).length,
      build: {
        status,
        covered_chunks: covered,
        total_chunks: totalChunks,
        error: status === 'failed' ? (deck.error || BUILD_FAILED_MESSAGE) : null,
        // 内容出不了题或反复失败而跳过的窗口数，界面显示"有 N 段内容没能出题"。
        skipped_windows: Math.max(0, toInt(deck.skipped_windows)),
      },
    }
  }

  /** 下一组新题从哪份材料出：优先上次练的那份，其次按导入顺序找有新题的。 */
  function suggestDocument(meta, live, documents, today) {
    const deviceDay = deviceToday()
    const withNew = new Set(live.filter(([, entry]) => isNew(entry)).map(([, entry]) => entry.doc))
    const last = meta.last_document_id
    if (last !== null && withNew.has(last)) return last
    for (const documentId of documents) if (withNew.has(documentId)) return documentId
    const withDue = new Set(
      live.filter(([, entry]) => dueNow(entry, today, deviceDay)).map(([, entry]) => entry.doc),
    )
    if (last !== null && documents.includes(last) && (withDue.has(last) || withDue.size === 0)) {
      return last
    }
    for (const documentId of documents) if (withDue.has(documentId)) return documentId
    return documents[0] ?? null
  }

  // ── 题卡生成 ──────────────────────────────────────────────────────────────
  function assertCurrent(documentId, job) {
    const material = mirror.materials.get(documentId)
    if (!material || material.version !== job.version || job.signal.aborted) {
      throw new StaleBuildError()
    }
  }

  /** 在后台生成下一批题卡。同一份材料同时只跑一个任务；已在跑则返回 false。只在队列里调用。 */
  function scheduleBuild(documentId) {
    if (builds.has(documentId)) return false
    const material = mirror.materials.get(documentId)
    if (!material) return false
    const controller = new AbortController()
    const job = { version: material.version, controller, signal: controller.signal }
    builds.set(documentId, job)
    const task = runBuild(documentId, job).finally(() => {
      running.delete(task)
      if (builds.get(documentId) === job) builds.delete(documentId)
      notify()
    })
    running.add(task)
    notify()
    return true
  }

  /** 材料被删除或替换时停掉它的生成任务。只在队列里调用。 */
  function abortBuild(documentId) {
    const job = builds.get(documentId)
    if (!job) return
    builds.delete(documentId)
    job.controller.abort()
    notify()
  }

  async function runBuild(documentId, job) {
    try {
      await buildDeckBatch(documentId, job)
    } catch (error) {
      if (job.signal.aborted || error instanceof StaleBuildError) return
      // 后台任务没有请求可以回错，失败原因写进题卡状态，由界面显示并允许重试。
      // 模型调用和存储的错误都带着能直接给用户看的中文说明；只有可能和这段内容本身
      // 有关的失败才算在这个窗口头上（见 blamesWindow）。
      const known = error instanceof LlmError || error instanceof EngineError
      if (!known) console.error('[练习引擎] 生成题卡时出错', error)
      const message = known && error.message ? error.message : BUILD_FAILED_MESSAGE
      try {
        await locked(() => markBuildFailed(documentId, job, message, { countWindow: blamesWindow(error) }))
      } catch {
        // 失败状态也没写进去：界面上仍显示之前的状态，学习者可以再点一次。
      }
    }
  }

  /** 把失败写进题卡状态。countWindow：这次是在 next_chunk 那个窗口上被中止的。 */
  async function markBuildFailed(documentId, job, message, { countWindow = false } = {}) {
    assertCurrent(documentId, job)
    const deck = { ...(mirror.decks.get(documentId) ?? {}) }
    deck.status = 'failed'
    deck.error = message
    deck.updated_at = nowIso()
    if (countWindow) {
      // 已经落盘的进度就是失败窗口的起点：它前面的窗口都提交过了。
      const failedAt = toInt(deck.next_chunk)
      deck.fail_count = deck.fail_at === failedAt ? toInt(deck.fail_count) + 1 : 1
      deck.fail_at = failedAt
    }
    await commit([put('decks', documentId, deck)])
    notify()
  }

  /**
   * 为一个窗口出题，返回 { cards, error }：
   *   cards 为题卡数组（[] 表示太短、没调用模型）；
   *   cards 为 null 表示这段内容出不了题、要跳过，error 是服务商的拒绝原因（返回的 JSON
   *   里没有题目列表时为 null）。
   * 模型服务的其他问题直接抛出，由调用方中止这一批。
   */
  async function generateWindowCards(documentId, window, windowNumber, settings, signal) {
    const texts = window
      .map(chunk => chunk.text)
      .filter(text => typeof text === 'string' && text.trim())
    if (texts.reduce((sum, text) => sum + charLength(text), 0) < MIN_WINDOW_CHARS) return { cards: [], error: null }
    // 每三个窗口出一组判断题，其余是选择题。
    const questionType = windowNumber % 3 === 2 ? 'true_false' : 'choice'
    let payload
    try {
      payload = await gate(() => llm.completeJson({
        baseUrl: settings.base_url,
        apiKey: settings.api_key,
        model: settings.model,
        messages: buildQuestionMessages(texts, QUESTIONS_PER_WINDOW, questionType),
        signal,
      }))
    } catch (error) {
      if (shouldRetryGeneration(error)) throw error
      return { cards: null, error }
    }
    // 返回的 JSON 里没有题目列表，和内容出不了题一样跳过。
    if (!isPlainObject(payload) || !Array.isArray(payload.questions)) return { cards: null, error: null }
    const pageNumber = window.find(chunk => Number.isInteger(chunk.page_number))?.page_number ?? null
    const firstChunk = toInt(window[0].chunk_index)
    const cards = []
    // 模型多给的题只收前 MAX_QUESTIONS_PER_WINDOW 道，顺序号不会和后面的窗口撞上。
    payload.questions.slice(0, MAX_QUESTIONS_PER_WINDOW).forEach((question, position) => {
      const body = cardFromQuestion(question, questionType, documentId, {
        order: firstChunk * ORDER_STRIDE + position,
        pageNumber,
      })
      // 模型常把正确答案放在固定位置，入库前打乱选项顺序。
      if (body) {
        cards.push({ card_id: `pc_${newHex(24)}`, ...shuffleCardOptions(body), created_at: nowIso() })
      }
    })
    return { cards, error: null }
  }

  /**
   * 写入一个窗口的题卡并推进进度；返回 [本次新增数, 这份材料的题卡总数]。
   * cards 为 null 表示这个窗口被跳过了（内容出不了题，或反复失败）。
   * 题卡正文、排期和进度在一次提交里写入。
   */
  function commitWindow(documentId, job, cards, nextChunk, totalChunks) {
    return locked(async () => {
      assertCurrent(documentId, job)
      const known = new Set(entriesOf(documentId).map(([, entry]) => entry.hash))
      const fresh = []
      for (const card of cards ?? []) {
        if (known.has(card.hash)) continue
        known.add(card.hash)
        fresh.push(card)
      }
      const deck = {
        ...(mirror.decks.get(documentId) ?? {}),
        status: nextChunk >= totalChunks ? 'complete' : 'ready',
        next_chunk: nextChunk,
        total_chunks: totalChunks,
        error: null,
        updated_at: nowIso(),
      }
      // 进度往前走了，之前记下的"卡在哪个窗口"不再适用。
      delete deck.fail_at
      delete deck.fail_count
      if (cards === null) deck.skipped_windows = toInt(deck.skipped_windows) + 1
      const ops = []
      for (const card of fresh) {
        ops.push(put('cards', card.card_id, card))
        ops.push(put('schedule', card.card_id, newEntry(documentId, card.order, card.hash)))
      }
      ops.push(put('decks', documentId, deck))
      await commit(ops)
      notify()
      return [fresh.length, entriesOf(documentId).length]
    })
  }

  /**
   * 从上次停下的位置往后生成一批题卡，返回新增题卡数。
   * 一批里的几个窗口并发出题，再按材料顺序逐个落盘。某个窗口因为模型服务的问题失败时，
   * 它前面的窗口已经落盘，下次从失败的那个窗口重试；同一个窗口连续失败
   * MAX_WINDOW_FAILURES 次后跳过它，后面的内容照常出题。
   */
  async function buildDeckBatch(documentId, job, windows = BUILD_BATCH_WINDOWS) {
    const start = await locked(async () => {
      assertCurrent(documentId, job)
      const record = await readStore(() => storage.get('chunks', documentId))
      if (!isPlainObject(record) || record.version !== job.version || !Array.isArray(record.chunks)) {
        throw new Error('材料的片段读不出来')
      }
      return {
        deck: mirror.decks.get(documentId) ?? {},
        settings: currentSettings(),
        chunks: record.chunks,
      }
    })
    // 没有 Key 就不调用模型。
    if (!start.settings.api_key) {
      throw new LlmError(NO_API_KEY_MESSAGE, { kind: 'config', code: 'missing_key' })
    }
    const { chunks, deck, settings } = start
    const totalChunks = chunks.length
    let nextChunk = Math.min(Math.max(0, toInt(deck.next_chunk)), totalChunks)

    let created = 0
    let deckTotal = 0
    let processed = 0
    let committed = false
    const stuck = deck.fail_at === nextChunk && toInt(deck.fail_count) >= MAX_WINDOW_FAILURES
    if (nextChunk < totalChunks && stuck) {
      nextChunk = Math.min(nextChunk + WINDOW_CHUNKS, totalChunks)
      ;[, deckTotal] = await commitWindow(documentId, job, null, nextChunk, totalChunks)
      committed = true
    }
    while (nextChunk < totalChunks) {
      if (processed >= windows && (deckTotal > 0 || processed >= MAX_EMPTY_WINDOWS)) break
      const starts = []
      for (let at = nextChunk; at < totalChunks && starts.length < Math.max(1, windows); at += WINDOW_CHUNKS) {
        starts.push(at)
      }
      const batch = starts.map(at => chunks.slice(at, at + WINDOW_CHUNKS))
      const results = await Promise.allSettled(batch.map((window, index) => generateWindowCards(
        documentId,
        window,
        Math.floor(starts[index] / WINDOW_CHUNKS),
        settings,
        job.signal,
      )))
      if (job.signal.aborted) throw new StaleBuildError()
      // 一批里每个窗口都被服务商以 4xx 拒绝：多半是模型或请求本身的问题（关键词没认出来），
      // 而不是这几段内容都出不了题。不跳过，中止这一批，把服务商的原话给用户看。
      const rejectedEverywhere = results.every(result => (
        result.status === 'fulfilled' && result.value.cards === null && isHttpRejection(result.value.error)
      ))
      if (rejectedEverywhere) {
        const reason = results[0].value.error
        const said = reason.detail && !reason.detail.startsWith('<') ? reason.detail : reason.message
        throw new LlmError(`模型服务拒绝了这一批的全部请求（HTTP ${reason.httpStatus}）：${said}`, {
          kind: 'config',
          code: 'provider_rejected',
          httpStatus: reason.httpStatus,
          detail: reason.detail,
          cause: reason,
        })
      }
      for (let index = 0; index < batch.length; index += 1) {
        const result = results[index]
        // 一个窗口失败：它后面的窗口即使出了题，也要等它重试成功后再按顺序写入。
        if (result.status === 'rejected') throw result.reason
        nextChunk += batch[index].length
        const [added, total] = await commitWindow(documentId, job, result.value.cards, nextChunk, totalChunks)
        deckTotal = total
        committed = true
        created += added
        processed += 1
      }
    }

    if (!committed) {
      // 没有可处理的片段（已经全部出完）：只同步一次进度。
      ;[, deckTotal] = await commitWindow(documentId, job, [], nextChunk, totalChunks)
    }
    if (deckTotal === 0) {
      await locked(() => markBuildFailed(
        documentId,
        job,
        nextChunk >= totalChunks ? NO_CARDS_MESSAGE : NO_CARDS_YET_MESSAGE,
      ))
    }
    return created
  }

  // ── 材料 ──────────────────────────────────────────────────────────────────
  /** 删除一份材料的题卡、排期和出题进度的写操作。 */
  function retireDeckOps(documentId) {
    const cardIds = new Set()
    for (const [cardId, card] of mirror.cards) {
      if (isPlainObject(card) && card.document_id === documentId) cardIds.add(cardId)
    }
    for (const [cardId, entry] of mirror.schedule) {
      if (isPlainObject(entry) && entry.doc === documentId) cardIds.add(cardId)
    }
    const ops = []
    for (const cardId of cardIds) ops.push(remove('cards', cardId), remove('schedule', cardId))
    ops.push(remove('decks', documentId))
    return ops
  }

  async function addMaterial({ name, sections, replace = false } = {}) {
    const documentId = typeof name === 'string' ? name.trim() : ''
    if (!documentId) throw invalid('材料名称不能为空')
    if (charLength(documentId) > MAX_NAME_CHARS) throw invalid(`材料名称太长（最多 ${MAX_NAME_CHARS} 个字）`)
    if (!Array.isArray(sections)) throw invalid('材料内容的格式不对')
    const chunks = chunkSections(sections)
    if (chunks.length === 0) throw invalid('这份材料里没有可以出题的文字内容')

    return locked(async () => {
      const existing = mirror.materials.get(documentId)
      if (existing && replace !== true) {
        // 不静默替换：界面问过用户、带着 replace: true 再来。
        throw new EngineError(MATERIAL_EXISTS_MESSAGE, 409, {
          code: 'material_exists',
          existing: {
            document_id: documentId,
            chunk_count: toInt(existing.chunk_count),
            char_count: toInt(existing.char_count),
            added_at: existing.added_at,
            has_progress: entriesOf(documentId).length > 0,
          },
        })
      }
      const seq = orderedMaterials().reduce((max, material) => Math.max(max, toInt(material.seq)), 0) + 1
      const version = newHex(16)
      const material = {
        document_id: documentId,
        version,
        chunk_count: chunks.length,
        char_count: chunks.reduce((sum, chunk) => sum + charLength(chunk.text), 0),
        added_at: nowIso(),
        seq,
      }
      const ops = []
      if (existing) {
        const practised = mirror.decks.has(documentId)
        ops.push(...retireDeckOps(documentId))
        if (practised) {
          // 这份材料练过，只是换了内容：留一个空进度，下次取题时自动为新内容备题。
          ops.push(put('decks', documentId, { next_chunk: 0, total_chunks: 0, updated_at: nowIso() }))
        }
      }
      ops.push(put('materials', documentId, material))
      ops.push(put('chunks', documentId, { document_id: documentId, version, chunks }))
      await commit(ops)
      if (existing) abortBuild(documentId)
      return { document_id: documentId, chunk_count: chunks.length, replaced: Boolean(existing) }
    })
  }

  function listMaterials() {
    return locked(() => orderedMaterials().map(material => ({
      document_id: material.document_id,
      chunk_count: toInt(material.chunk_count),
      char_count: toInt(material.char_count),
      added_at: material.added_at,
    })))
  }

  function deleteMaterial(documentId) {
    return locked(async () => {
      if (typeof documentId !== 'string' || !mirror.materials.has(documentId)) {
        return { document_id: documentId, deleted: false }
      }
      await commit([
        ...retireDeckOps(documentId),
        remove('materials', documentId),
        remove('chunks', documentId),
      ])
      abortBuild(documentId)
      return { document_id: documentId, deleted: true }
    })
  }

  // ── 今日概览、生成题卡、取题 ──────────────────────────────────────────────
  function getToday({ localDate } = {}) {
    return locked(async () => {
      const deviceDay = deviceToday()
      const today = resolveToday(localDate, deviceDay)
      const documents = documentIds()
      const live = liveEntries()
      const meta = metaState()
      const progress = todayProgress(meta, today)
      const clockSuspect = meta.max_seen_date !== null
        && daysBetween(meta.max_seen_date, deviceDay) >= CLOCK_SUSPECT_DAYS
      const view = {
        date: today,
        due_count: live.filter(([, entry]) => dueNow(entry, today, deviceDay)).length,
        new_count: live.filter(([, entry]) => isNew(entry)).length,
        answered_today: progress.answered,
        correct_today: progress.correct,
        daily_goal: progress.daily_goal,
        streak_days: progress.streak_days,
        suggested_document_id: suggestDocument(meta, live, documents, today),
        decks: documents.map(documentId => deckView(documentId, today)),
        // 设备的今天比见过的最晚日期早 CLOCK_SUSPECT_DAYS 天以上：手机时间可能不对。
        clock_suspect: clockSuspect,
      }
      if (noteSeenDate(meta, deviceDay)) {
        try {
          await commit([put('meta', STATE_KEY, meta)])
        } catch {
          // 只是记一下见过的日期，写不进去不影响今天的概览，下次再记。
        }
      }
      return view
    })
  }

  /** 界面上的"生成题卡 / 重试"：启动后台生成并立即返回这份材料当前的题卡状态。 */
  function buildDeck({ documentId, localDate } = {}) {
    return locked(async () => {
      const today = resolveToday(localDate, deviceToday())
      if (typeof documentId !== 'string' || !mirror.materials.has(documentId)) {
        throw notFound(DOCUMENT_NOT_FOUND_MESSAGE)
      }
      const deck = mirror.decks.get(documentId)
      const hasCards = entriesOf(documentId).length > 0
      const totalChunks = toInt(deck?.total_chunks)
      const exhausted = totalChunks > 0 && toInt(deck?.next_chunk) >= totalChunks
      if (deck && !hasCards && exhausted && !builds.has(documentId)) {
        // 整份材料走过一遍却一张卡都没有：重试要从头再来，否则无事可做。
        const reset = { ...deck, next_chunk: 0, status: 'ready', error: null, updated_at: nowIso() }
        delete reset.fail_at
        delete reset.fail_count
        await commit([put('decks', documentId, reset)])
      }
      const finished = mirror.decks.get(documentId)?.status === 'complete' && hasCards
      if (!finished) scheduleBuild(documentId)
      return { deck: deckView(documentId, today) }
    })
  }

  /**
   * 取一组题卡：到期复习在前，不够再补新题。不调用模型，立即返回。
   * 取题本身不改变任何复习安排；它会做的两件事都不影响排期：记住新题来自哪份材料；
   * 某份已经开始出题的材料新题快用完时，在后台续出下一批。
   */
  function startSession({ count = 5, documentId = null, localDate } = {}) {
    return locked(async () => {
      if (!Number.isInteger(count) || count < MIN_SESSION_CARDS || count > MAX_SESSION_CARDS) {
        throw invalid(`每组题数必须是 ${MIN_SESSION_CARDS} 到 ${MAX_SESSION_CARDS} 之间的整数`)
      }
      const scope = typeof documentId === 'string' ? documentId.trim() || null : null
      const today = resolveToday(localDate, deviceToday())
      const documents = documentIds()
      if (scope !== null && !mirror.materials.has(scope)) {
        throw notFound(DOCUMENT_NOT_FOUND_MESSAGE)
      }
      const meta = metaState()
      const live = liveEntries()
      const scoped = scope === null ? live : live.filter(([, entry]) => entry.doc === scope)
      const byOrder = ([idA, a], [idB, b]) => toInt(a.order) - toInt(b.order) || compareText(idA, idB)

      const deviceDay = deviceToday()
      const due = scoped
        .filter(([, entry]) => dueNow(entry, today, deviceDay))
        .sort((a, b) => compareText(a[1].due, b[1].due) || byOrder(a, b))
      const newDocument = scope ?? suggestDocument(meta, live, documents, today)
      const fresh = scoped
        .filter(([, entry]) => isNew(entry) && entry.doc === newDocument)
        .sort(byOrder)

      // 复习优先。但积压很多时如果一道新题都不给，学习者永远学不到后面的内容，
      // 所以一组不少于 5 题时留一题给新内容。
      const reserveNew = count >= 5 && fresh.length > 0 && due.length >= count ? 1 : 0
      const pickedDue = due.slice(0, count - reserveNew)
      const pickedNew = fresh.slice(0, count - pickedDue.length)
      const cards = [
        ...pickedDue.map(([cardId, entry]) => cardView(mirror.cards.get(cardId), entry, 'review')),
        ...pickedNew.map(([cardId, entry]) => cardView(mirror.cards.get(cardId), entry, 'new')),
      ].filter(Boolean)
      const allNew = scoped.filter(([, entry]) => isNew(entry)).length

      // 新题快用完就在后台续出下一批。只续已经开始出题的材料：从没生成过题卡的材料
      // 要由学习者自己点"生成题卡"，不在取题时悄悄花模型费用。
      const deck = newDocument !== null ? mirror.decks.get(newDocument) : undefined
      if (deck && !builds.has(newDocument)) {
        const newLeft = fresh.length - pickedNew.length
        if (deck.status !== 'complete' && deck.status !== 'failed' && newLeft < TOPUP_THRESHOLD) {
          scheduleBuild(newDocument)
        }
      }

      if (newDocument !== null && pickedNew.length > 0 && meta.last_document_id !== newDocument) {
        await commit([put('meta', STATE_KEY, { ...meta, last_document_id: newDocument })])
      }

      return {
        session_id: `ps_${newHex(16)}`,
        date: today,
        cards,
        remaining_due: due.length - pickedDue.length,
        remaining_new: allNew - pickedNew.length,
        deck: newDocument !== null ? deckView(newDocument, today) : null,
      }
    })
  }

  // ── 作答 ──────────────────────────────────────────────────────────────────
  /**
   * 记录一次作答并更新这张卡的复习安排。
   * 同一个 reviewId 重发不会重复计分。只有新题和已到期的题才推进排期：还没到期又做到
   * 同一张卡时，答对不会把间隔继续拉长，答错则重置。迟到的作答（离线时答的、之后才送达）
   * 算在作答当天；如果这张卡在那之后已经又复习过，迟到的这次不再改动它的安排。
   * 存储没写成功时抛 status 503：用同一个 reviewId 重发即可。
   */
  function submitReview({ reviewId, cardId, selectedIndex, retry = false, localDate } = {}) {
    return locked(async () => {
      if (typeof reviewId !== 'string' || !REVIEW_ID_PATTERN.test(reviewId)) {
        throw invalid('作答编号不对')
      }
      const today = resolveToday(localDate, deviceToday(), MAX_LATE_REVIEW_DAYS)
      const card = typeof cardId === 'string' ? mirror.cards.get(cardId) : undefined
      if (!isPlainObject(card) || !Number.isInteger(card.answer_index)) {
        throw notFound(CARD_NOT_FOUND_MESSAGE)
      }
      const options = Array.isArray(card.options) ? card.options : []
      if (!Number.isInteger(selectedIndex) || selectedIndex < 0 || selectedIndex >= options.length) {
        throw new EngineError(INVALID_CHOICE_MESSAGE, 422, { code: 'invalid' })
      }
      const stored = mirror.schedule.get(cardId)
      if (!isPlainObject(stored) || !mirror.materials.has(stored.doc)) {
        throw notFound(CARD_NOT_FOUND_MESSAGE)
      }
      const answerIndex = card.answer_index
      const correct = selectedIndex === answerIndex
      const entry = { ...stored }
      const meta = metaState()

      const deviceDay = deviceToday()

      const replay = meta.applied.includes(reviewId)
      if (!replay) {
        meta.applied = [...meta.applied, reviewId].slice(-MAX_APPLIED_REVIEWS)
        noteSeenDate(meta, deviceDay)
      }

      let applied = false
      // 这张卡的上次作答比设备今天还晚：手机时钟曾被拨到将来。不当成"之后已经复习过"，
      // 照常按今天推进，否则这张卡要等到那个将来的日子才会再出现。
      const skewed = clockSkewed(entry, deviceDay)
      const last = typeof entry.last === 'string' ? entry.last : ''
      const superseded = !skewed && last > today
      if (!replay && !retry && !superseded) {
        if (isNew(entry) || isDue(entry, today) || skewed) {
          applyReview(entry, correct, today)
          entry.seen = toInt(entry.seen) + 1
          const record = isPlainObject(meta.days[today]) ? meta.days[today] : {}
          meta.days[today] = {
            answered: toInt(record.answered) + 1,
            correct: toInt(record.correct) + (correct ? 1 : 0),
          }
          pruneDays(meta.days, today)
          applied = true
        } else if (!correct && toInt(entry.n) > 0) {
          // 还没到期又做到这张卡，这次答错了：说明没记住，明天再来。
          // 不重复计入已答数——这张卡这一轮已经计过了。
          applyReview(entry, false, today)
          applied = true
        }
        if (applied && !correct) {
          entry.lapses = toInt(entry.lapses) + 1
          entry.wrong_open = true
          entry.last_wrong_on = today
          entry.last_wrong_at = nowIso()
        } else if (applied) {
          entry.wrong_open = false
        }
      }

      // 排期、每日统计、已处理的 reviewId 在一次提交里落盘。重放时什么都没变，不用写。
      const ops = []
      if (!replay) ops.push(put('meta', STATE_KEY, meta))
      if (applied) ops.push(put('schedule', cardId, entry))
      await commit(ops, REVIEW_NOT_SAVED_MESSAGE)

      return {
        review_id: reviewId,
        card_id: cardId,
        correct,
        answer_index: answerIndex,
        applied,
        next_due: typeof entry.due === 'string' ? entry.due : null,
        interval_days: entry.due ? toInt(entry.interval) : null,
        today: todayProgress(meta, today),
      }
    })
  }

  // ── 错题 ──────────────────────────────────────────────────────────────────
  /** 当前有未解决错误的题卡，最近答错的在前。 */
  function listMistakes() {
    return locked(() => {
      const rows = []
      for (const [cardId, entry] of liveEntries()) {
        if (entry.wrong_open !== true) continue
        const view = cardView(mirror.cards.get(cardId), entry, 'review')
        if (!view) continue
        rows.push({
          row: {
            card_id: view.card_id,
            document_id: view.document_id,
            type: view.type,
            question: view.question,
            options: view.options,
            answer_index: view.answer_index,
            explanation: view.explanation,
            source: view.source,
            page_number: view.page_number,
            lapses: toInt(entry.lapses),
            last_wrong_on: typeof entry.last_wrong_on === 'string' ? entry.last_wrong_on : null,
          },
          at: typeof entry.last_wrong_at === 'string' ? entry.last_wrong_at : '',
        })
      }
      rows.sort((a, b) => compareText(b.row.last_wrong_on ?? '', a.row.last_wrong_on ?? '')
        || compareText(b.at, a.at)
        || compareText(a.row.card_id, b.row.card_id))
      return rows.map(({ row }) => row)
    })
  }

  // ── 设置 ──────────────────────────────────────────────────────────────────
  function getSettings() {
    return locked(() => currentSettings())
  }

  function saveSettings(patch) {
    return locked(async () => {
      const merged = { ...currentSettings(), ...validateSettingsPatch(patch) }
      await commit([put('meta', SETTINGS_KEY, merged)])
      return { ...merged }
    })
  }

  /** 用当前设置发一次最小的模型请求。成功返回 { ok: true }，失败抛出带中文说明的 LlmError。 */
  async function testConnection() {
    const settings = await locked(() => currentSettings())
    if (!settings.api_key) {
      throw new LlmError(NO_API_KEY_MESSAGE, { kind: 'config', code: 'missing_key' })
    }
    await llm.completeJson({
      baseUrl: settings.base_url,
      apiKey: settings.api_key,
      model: settings.model,
      messages: CONNECTION_TEST_MESSAGES.map(message => ({ ...message })),
      timeoutMs: CONNECTION_TEST_TIMEOUT_MS,
      retries: 0,
    })
    return { ok: true }
  }

  // ── 备份 ──────────────────────────────────────────────────────────────────
  /** 导出全部材料片段、题卡、排期和每日统计。不包含设置（也就不含 API Key）。 */
  function exportBackup() {
    return locked(async () => {
      const chunkRecords = new Map(await readStore(() => storage.getAll('chunks')))
      const meta = metaState()
      const backup = {
        format: BACKUP_FORMAT,
        version: BACKUP_VERSION,
        exported_at: nowIso(),
        materials: orderedMaterials().map(material => ({
          document_id: material.document_id,
          added_at: material.added_at,
          chunk_count: toInt(material.chunk_count),
          char_count: toInt(material.char_count),
          chunks: chunkRecords.get(material.document_id)?.chunks ?? [],
        })),
        cards: [...mirror.cards.values()],
        schedule: [...mirror.schedule].map(([cardId, entry]) => ({ card_id: cardId, ...entry })),
        decks: [...mirror.decks].map(([documentId, deck]) => ({ document_id: documentId, ...deck })),
        days: meta.days,
        applied: meta.applied,
        last_document_id: meta.last_document_id,
        max_seen_date: meta.max_seen_date,
      }
      // 返回独立的副本，调用方怎么改都不影响引擎里的数据。
      const copy = JSON.parse(JSON.stringify(backup))
      // 导出前先按导入的规则检查一遍，免得用户到要恢复时才发现备份导不进去。
      try {
        parseBackup(copy)
      } catch (error) {
        console.error('[练习引擎] 导出的备份没有通过自检', error)
        throw internal(error, `备份没有通过自检，没有导出（${error.message}）。请联系开发者`)
      }
      return copy
    })
  }

  /** 用备份替换全部练习数据（设置保留不动）。先完整校验，有问题就抛错且不改动现有数据。 */
  async function importBackup(data) {
    const parsed = parseBackup(data)
    return locked(async () => {
      const ops = ['materials', 'chunks', 'cards', 'schedule', 'decks'].map(store => ({ type: 'clear', store }))
      parsed.materials.forEach((material, index) => {
        const version = newHex(16)
        ops.push(put('materials', material.document_id, {
          document_id: material.document_id,
          version,
          chunk_count: material.chunks.length,
          char_count: material.chunks.reduce((sum, chunk) => sum + charLength(chunk.text), 0),
          added_at: material.added_at,
          seq: index + 1,
        }))
        ops.push(put('chunks', material.document_id, {
          document_id: material.document_id,
          version,
          chunks: material.chunks,
        }))
      })
      for (const card of parsed.cards) ops.push(put('cards', card.card_id, card))
      for (const [cardId, entry] of parsed.schedule) ops.push(put('schedule', cardId, entry))
      for (const [documentId, deck] of parsed.decks) ops.push(put('decks', documentId, deck))
      ops.push(put('meta', STATE_KEY, parsed.meta))
      await commit(ops)
      for (const documentId of [...builds.keys()]) abortBuild(documentId)
      return { materials: parsed.materials.length, cards: parsed.cards.length }
    })
  }

  // ── 订阅与等待 ────────────────────────────────────────────────────────────
  /** 题卡生成有进展（开始、写入一个窗口、结束、失败）时调用 listener()。返回取消订阅的函数。 */
  function subscribe(listener) {
    if (typeof listener !== 'function') throw invalid('subscribe 需要一个函数')
    listeners.add(listener)
    return () => {
      listeners.delete(listener)
    }
  }

  /** 等后台生成全部结束、队列里的操作全部执行完。 */
  async function whenIdle() {
    while (running.size > 0) await Promise.allSettled([...running])
    await serial(() => undefined)
  }

  /** 对外的方法：意料之外的异常转成 500，不让它以奇怪的形状漏出去。 */
  function exposed(method) {
    return async (...args) => {
      try {
        return await method(...args)
      } catch (error) {
        throw publicError(error)
      }
    }
  }

  return {
    getToday: exposed(getToday),
    buildDeck: exposed(buildDeck),
    startSession: exposed(startSession),
    submitReview: exposed(submitReview),
    addMaterial: exposed(addMaterial),
    listMaterials: exposed(listMaterials),
    deleteMaterial: exposed(deleteMaterial),
    listMistakes: exposed(listMistakes),
    getSettings: exposed(getSettings),
    saveSettings: exposed(saveSettings),
    testConnection: exposed(testConnection),
    exportBackup: exposed(exportBackup),
    importBackup: exposed(importBackup),
    subscribe,
    whenIdle: exposed(whenIdle),
  }
}
