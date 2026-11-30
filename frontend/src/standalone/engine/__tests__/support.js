// 引擎单元测试的公共工具：内存存储、可拨动的时钟、假的模型调用。

import { createEngine } from '../engine.js'
import { createMemoryStorage } from '../storage-memory.js'
import { LlmError } from '../llm.js'
import { addDays } from '../dates.js'

export const DAY0 = '2026-11-30'

export function day(offset) {
  return addDays(DAY0, offset)
}

/** 本地时区 DAY0 中午；setDay 往后拨若干天。 */
export function createClock() {
  const base = new Date(2026, 10, 30, 12, 0, 0).getTime()
  let offset = 0
  let tick = 0
  return {
    // 每次读取多走 1 毫秒，"最近答错"之类按时间排序的结果才稳定。
    now: () => base + offset * 86400000 + (tick += 1),
    setDay(days) {
      offset = days
    },
  }
}

export function sections(count, { from = 0 } = {}) {
  return Array.from({ length: count }, (_, index) => ({
    text: `第 ${from + index} 段。` + '反向传播通过链式法则逐层计算梯度。'.repeat(6),
    page_number: from + index + 1,
  }))
}

/** 模型返回的一道题（JSON 形状）。 */
export function question(text, type = 'choice', answer = 'B') {
  if (type === 'true_false') {
    return {
      question: text,
      options: ['正确', '错误'],
      answer: '错误',
      explanation: '原文说的是相反的情况。',
      source: '原文片段',
    }
  }
  return {
    question: text,
    options: ['A. 甲', 'B. 乙', 'C. 丙', 'D. 丁'],
    answer,
    explanation: '因为原文这样写。',
    source: '原文片段',
  }
}

export function retryableError(message = '模型服务暂时不可用') {
  return new LlmError(message, { kind: 'retryable', code: 'unavailable', httpStatus: 503 })
}

export function contentError(message = '内容被拦下') {
  return new LlmError(message, { kind: 'content', code: 'rejected', httpStatus: 400 })
}

/**
 * 假的模型调用：记录每次请求（题型、原文开头），默认每次返回 count 道互不相同的题。
 * handler(call, number) 可以替换返回内容或抛错；fail / unusable 计数器模拟常见情况。
 */
export function createFakeLlm(handler) {
  const calls = []
  const llm = {
    calls,
    failNext: 0,
    unusable: 0,
    async completeJson(request) {
      const user = request.messages.find(message => message.role === 'user')?.content ?? ''
      const type = /数量：\d+ 道 (\w+) 题/.exec(user)?.[1] ?? null
      const count = Number(/数量：(\d+) 道/.exec(user)?.[1] ?? 0)
      const text = user.split('原文段落：\n')[1]?.split('\n\n出题要求：')[0] ?? ''
      const call = { ...request, type, count, text }
      calls.push(call)
      const number = calls.length
      if (handler) return handler(call, number)
      if (llm.failNext > 0) {
        llm.failNext -= 1
        throw retryableError()
      }
      if (llm.unusable > 0) {
        llm.unusable -= 1
        // 答案不属于任何选项：整批都不合格。
        return { questions: Array.from({ length: count }, (_, i) => question(`坏题 ${number}-${i}`, 'choice', 'Z')) }
      }
      return { questions: Array.from({ length: count }, (_, i) => question(`题 ${number}-${i}`, type)) }
    },
  }
  return llm
}

let reviewCounter = 0

export function reviewId() {
  reviewCounter += 1
  return `review-${String(reviewCounter).padStart(6, '0')}`
}

/** 建一个引擎：内存存储、填好 Key，默认导入一份 20 个片段的 notes.md。 */
export async function setup({ handler, chunkCount = 20, apiKey = 'sk-test', storage } = {}) {
  const store = storage ?? createMemoryStorage()
  const clock = createClock()
  const llm = createFakeLlm(handler)
  const engine = createEngine({ storage: store, llm, clock: clock.now })
  if (apiKey) await engine.saveSettings({ api_key: apiKey })
  if (chunkCount) await engine.addMaterial({ name: 'notes.md', sections: sections(chunkCount) })
  return { engine, storage: store, clock, llm }
}

export async function build(engine, documentId = 'notes.md') {
  const result = await engine.buildDeck({ documentId })
  await engine.whenIdle()
  return result
}

export function answer(engine, card, { correct, retry = false, id, localDate } = {}) {
  const selectedIndex = correct ? card.answer_index : (card.answer_index + 1) % card.options.length
  return engine.submitReview({
    reviewId: id ?? reviewId(),
    sessionId: 'ps_test',
    cardId: card.card_id,
    selectedIndex,
    retry,
    localDate,
  })
}

export async function deckRecord(storage, documentId = 'notes.md') {
  return storage.get('decks', documentId)
}

export async function scheduleOf(storage) {
  return Object.fromEntries(await storage.getAll('schedule'))
}

export async function metaState(storage) {
  return (await storage.get('meta', 'state')) ?? {}
}

/** 存储里全部数据的快照，用来断言"什么都没变"。 */
export async function snapshot(storage) {
  const result = {}
  for (const name of ['materials', 'chunks', 'cards', 'schedule', 'decks', 'meta']) {
    result[name] = await storage.getAll(name)
  }
  return result
}

/** 一个可以手动放行的闸门，用来让模型调用停在半路。 */
export function createLatch() {
  let open
  const promise = new Promise(resolve => {
    open = resolve
  })
  return { wait: () => promise, open }
}
