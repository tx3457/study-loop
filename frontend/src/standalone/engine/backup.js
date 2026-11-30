// 备份文件的校验。先把整份备份检查完、整理好，引擎再一次性替换全部数据；
// 有任何一处不对就抛错，现有数据保持不动。

import {
  BACKUP_FORMAT,
  BACKUP_VERSION,
  MAX_APPLIED_REVIEWS,
  MAX_COUNTER,
  MAX_EF,
  MAX_INTERVAL_DAYS,
  MIN_EF,
} from './constants.js'
import { isIsoDate } from './dates.js'
import { invalid } from './errors.js'
import { newEntry } from './schedule.js'
import { isNonNegativeInteger, isPlainObject } from './util.js'

const CARD_ID = /^pc_[0-9a-f]{24}$/
const DECK_STATUSES = new Set(['ready', 'complete', 'failed'])
const DECK_COUNTERS = ['next_chunk', 'total_chunks', 'fail_at', 'fail_count', 'skipped_windows']

function fail(detail) {
  throw invalid(`备份文件格式不对：${detail}`)
}

function isOptional(value, check) {
  return value === null || value === undefined || check(value)
}

function parseMaterials(list) {
  const materials = []
  const seen = new Set()
  list.forEach((material, index) => {
    if (!isPlainObject(material)) fail(`第 ${index + 1} 份材料不是对象`)
    const id = material.document_id
    if (typeof id !== 'string' || !id.trim() || id !== id.trim()) fail(`第 ${index + 1} 份材料缺少名称`)
    if (seen.has(id)) fail(`材料“${id}”重复`)
    if (!Array.isArray(material.chunks) || material.chunks.length === 0) fail(`材料“${id}”没有片段`)
    const chunks = material.chunks.map((chunk, position) => {
      if (
        !isPlainObject(chunk)
        || chunk.chunk_index !== position
        || typeof chunk.text !== 'string'
        || !chunk.text.trim()
        || !isOptional(chunk.page_number, Number.isInteger)
      ) {
        fail(`材料“${id}”的第 ${position + 1} 个片段格式不对`)
      }
      return {
        chunk_index: position,
        text: chunk.text,
        page_number: Number.isInteger(chunk.page_number) ? chunk.page_number : null,
      }
    })
    if (typeof material.added_at !== 'string') fail(`材料“${id}”缺少导入时间`)
    seen.add(id)
    materials.push({ document_id: id, added_at: material.added_at, chunks })
  })
  return materials
}

function parseCards(list, documentIds) {
  const cards = new Map()
  list.forEach((card, index) => {
    if (!isPlainObject(card) || typeof card.card_id !== 'string' || !CARD_ID.test(card.card_id)) {
      fail(`第 ${index + 1} 张题卡的编号不对`)
    }
    const where = `题卡 ${card.card_id}`
    if (cards.has(card.card_id)) fail(`${where}重复`)
    if (!documentIds.has(card.document_id)) fail(`${where}所属的材料不在备份里`)
    if (card.type !== 'choice' && card.type !== 'true_false') fail(`${where}的题型不对`)
    if (typeof card.question !== 'string' || !card.question.trim()) fail(`${where}没有题干`)
    if (
      !Array.isArray(card.options)
      || card.options.length < 2
      || card.options.length > 6
      || card.options.some(option => typeof option !== 'string')
    ) {
      fail(`${where}的选项不对`)
    }
    if (!isNonNegativeInteger(card.answer_index) || card.answer_index >= card.options.length) {
      fail(`${where}的答案不对`)
    }
    if (typeof card.explanation !== 'string' || typeof card.source !== 'string') {
      fail(`${where}的解析或出处不对`)
    }
    if (!isOptional(card.page_number, Number.isInteger)) fail(`${where}的页码不对`)
    if (!isNonNegativeInteger(card.order)) fail(`${where}的顺序号不对`)
    if (typeof card.hash !== 'string' || !card.hash) fail(`${where}缺少指纹`)
    cards.set(card.card_id, {
      card_id: card.card_id,
      document_id: card.document_id,
      type: card.type,
      question: card.question,
      options: [...card.options],
      answer_index: card.answer_index,
      explanation: card.explanation,
      source: card.source,
      page_number: Number.isInteger(card.page_number) ? card.page_number : null,
      order: card.order,
      hash: card.hash,
      created_at: typeof card.created_at === 'string' ? card.created_at : null,
    })
  })
  return cards
}

function parseSchedule(list, cards) {
  const schedule = new Map()
  list.forEach((entry, index) => {
    if (!isPlainObject(entry) || !cards.has(entry.card_id)) fail(`第 ${index + 1} 条排期指向不存在的题卡`)
    const where = `题卡 ${entry.card_id} 的排期`
    if (schedule.has(entry.card_id)) fail(`${where}重复`)
    const card = cards.get(entry.card_id)
    if (entry.doc !== card.document_id) fail(`${where}和题卡不属于同一份材料`)
    for (const field of ['n', 'seen', 'lapses']) {
      if (!isNonNegativeInteger(entry[field]) || entry[field] > MAX_COUNTER) fail(`${where}的 ${field} 不对`)
    }
    if (!isNonNegativeInteger(entry.interval) || entry.interval > MAX_INTERVAL_DAYS) {
      fail(`${where}的 interval 不对`)
    }
    if (typeof entry.ef !== 'number' || !Number.isFinite(entry.ef) || entry.ef < MIN_EF || entry.ef > MAX_EF) {
      fail(`${where}的 ef 不对`)
    }
    for (const field of ['due', 'last', 'last_wrong_on']) {
      if (!isOptional(entry[field], isIsoDate)) fail(`${where}的 ${field} 不是日期`)
    }
    // 做过的题必须有上次作答和下次到期的日期，否则它既不是新题也永远不会到期。
    if (entry.seen > 0 && (!isIsoDate(entry.due) || !isIsoDate(entry.last) || entry.due < entry.last)) {
      fail(`${where}缺少作答日期或到期日期`)
    }
    if (!isOptional(entry.wrong_open, value => typeof value === 'boolean')) fail(`${where}的错题标记不对`)
    if (!isOptional(entry.last_wrong_at, value => typeof value === 'string')) fail(`${where}的答错时间不对`)
    schedule.set(entry.card_id, {
      ...newEntry(card.document_id, card.order, card.hash),
      n: entry.n,
      ef: entry.ef,
      interval: entry.interval,
      due: entry.due ?? null,
      last: entry.last ?? null,
      seen: entry.seen,
      lapses: entry.lapses,
      wrong_open: entry.wrong_open === true,
      last_wrong_on: entry.last_wrong_on ?? null,
      last_wrong_at: entry.last_wrong_at ?? null,
    })
  })
  // 没有排期的题卡按新题处理。
  for (const [cardId, card] of cards) {
    if (!schedule.has(cardId)) schedule.set(cardId, newEntry(card.document_id, card.order, card.hash))
  }
  return schedule
}

function parseDecks(list, documentIds) {
  const decks = new Map()
  list.forEach((deck, index) => {
    if (!isPlainObject(deck) || !documentIds.has(deck.document_id)) {
      fail(`第 ${index + 1} 条出题进度指向不存在的材料`)
    }
    const where = `材料“${deck.document_id}”的出题进度`
    if (decks.has(deck.document_id)) fail(`${where}重复`)
    const parsed = {}
    if (deck.status !== undefined && deck.status !== null) {
      if (!DECK_STATUSES.has(deck.status)) fail(`${where}的状态不对`)
      parsed.status = deck.status
    }
    for (const field of DECK_COUNTERS) {
      if (deck[field] === undefined || deck[field] === null) continue
      if (!isNonNegativeInteger(deck[field])) fail(`${where}的 ${field} 不对`)
      parsed[field] = deck[field]
    }
    if (!isOptional(deck.error, value => typeof value === 'string')) fail(`${where}的错误说明不对`)
    parsed.error = deck.error ?? null
    if (typeof deck.updated_at === 'string') parsed.updated_at = deck.updated_at
    decks.set(deck.document_id, parsed)
  })
  return decks
}

function parseDays(days) {
  const parsed = {}
  for (const [day, record] of Object.entries(days)) {
    if (
      !isIsoDate(day)
      || !isPlainObject(record)
      || !isNonNegativeInteger(record.answered)
      || !isNonNegativeInteger(record.correct)
      || record.correct > record.answered
    ) {
      fail(`${day} 的每日统计不对`)
    }
    parsed[day] = { answered: record.answered, correct: record.correct }
  }
  return parsed
}

/**
 * 校验并整理一份备份。返回
 * { materials: [{document_id, added_at, chunks}], cards: [card], schedule: [[card_id, entry]],
 *   decks: [[document_id, deck]], meta: { days, applied, last_document_id, max_seen_date } }
 */
export function parseBackup(input) {
  let data = input
  if (typeof input === 'string') {
    try {
      data = JSON.parse(input)
    } catch {
      fail('不是有效的 JSON')
    }
  }
  if (!isPlainObject(data)) fail('内容不是一个对象')
  if (data.format !== BACKUP_FORMAT) fail('这不是 StudyLoop 练习的备份')
  if (data.version !== BACKUP_VERSION) fail(`不支持的备份版本（${String(data.version)}）`)
  for (const field of ['materials', 'cards', 'schedule', 'decks']) {
    if (!Array.isArray(data[field])) fail(`缺少 ${field} 列表`)
  }
  if (!isPlainObject(data.days)) fail('缺少每日统计')
  const applied = data.applied ?? []
  if (!Array.isArray(applied) || applied.some(id => typeof id !== 'string')) fail('已处理作答的列表不对')

  const materials = parseMaterials(data.materials)
  const documentIds = new Set(materials.map(material => material.document_id))
  const cards = parseCards(data.cards, documentIds)
  const schedule = parseSchedule(data.schedule, cards)
  const decks = parseDecks(data.decks, documentIds)
  const days = parseDays(data.days)
  const last = data.last_document_id
  if (!isOptional(data.max_seen_date, isIsoDate)) fail('记录的最晚日期不对')

  return {
    materials,
    cards: [...cards.values()],
    schedule: [...schedule],
    decks: [...decks],
    meta: {
      days,
      applied: applied.slice(-MAX_APPLIED_REVIEWS),
      last_document_id: typeof last === 'string' && documentIds.has(last) ? last : null,
      max_seen_date: data.max_seen_date ?? null,
    },
  }
}
