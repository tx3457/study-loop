// 把模型出的一道题变成题卡。规则移植自 services/practice.py 的 card_from_question，
// 答案与选项的对应移植自 services/session.py 的 answers_match / _option_label。

import {
  MAX_EXPLANATION_CHARS,
  MAX_OPTION_CHARS,
  MAX_QUESTION_CHARS,
  MAX_SOURCE_CHARS,
} from './constants.js'
import { charLength, sliceChars } from './util.js'

const TRUE_WORDS = new Set(['正确', '对', '是', 'true', 't', 'yes', '√'])
const FALSE_WORDS = new Set(['错误', '错', '否', 'false', 'f', 'no', '×'])
const TRUE_FALSE_OPTIONS = ['正确', '错误']

// 答题链路识别 "C"、"C. 内容" 这类写法用的前缀（session.py 的 _OPTION_PREFIX）。
const OPTION_PREFIX = /^\s*([A-Z])(?:\s*[.．、:：)）]\s*|\s+)(.+?)\s*$/i
// 去掉模型自带的 "A." "（B）" 前缀用的规则（practice.py 的 _OPTION_LABEL）。
const OPTION_LABEL = /^[(（]?([A-Za-z])[)）.．、:：]\s*([\s\S]+)$/

function normalizedText(value) {
  return value.trim().toLowerCase().split(/\s+/).filter(Boolean).join(' ')
}

function labelAt(index) {
  return String.fromCharCode(97 + index)
}

/** 从 "C"、"C. 内容" 或选项原文认出是第几个选项的字母；认不出返回 null。 */
export function optionLabel(value, options) {
  const normalized = normalizedText(value)
  const validLabels = new Set(options.map((_, index) => labelAt(index)))
  if (validLabels.has(normalized)) return normalized

  const prefixed = OPTION_PREFIX.exec(value)
  if (prefixed && validLabels.has(prefixed[1].toLowerCase())) return prefixed[1].toLowerCase()

  for (let index = 0; index < options.length; index += 1) {
    const option = options[index]
    const optionMatch = OPTION_PREFIX.exec(option)
    const label = optionMatch ? optionMatch[1].toLowerCase() : labelAt(index)
    if (normalized === normalizedText(option)) return label
    if (optionMatch && normalized === normalizedText(optionMatch[2])) return label
  }
  return null
}

/** 用户的回答是否等于标准答案：原文相同，或指向同一个选项。 */
export function answersMatch({ answer, options, type }, userAnswer) {
  if (normalizedText(userAnswer) === normalizedText(answer)) return true
  if (type === 'short_answer' || !options || options.length === 0) return false
  const expected = optionLabel(answer, options)
  const submitted = optionLabel(userAnswer, options)
  return expected !== null && expected === submitted
}

/** 去空白、转小写后的题干指纹，用来去掉同一份材料里重复的题。 */
export function questionHash(text) {
  const normalized = String(text).replace(/\s+/g, '').toLowerCase()
  let h1 = 0xdeadbeef
  let h2 = 0x41c6ce57
  for (let index = 0; index < normalized.length; index += 1) {
    const code = normalized.charCodeAt(index)
    h1 = Math.imul(h1 ^ code, 2654435761)
    h2 = Math.imul(h2 ^ code, 1597334677)
  }
  h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909)
  h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909)
  return (h2 >>> 0).toString(16).padStart(8, '0') + (h1 >>> 0).toString(16).padStart(8, '0')
}

function trueFalseIndex(answer) {
  const normalized = answer.replace(/\s+/g, '').toLowerCase().replace(/[。.]+$/, '')
  if (TRUE_WORDS.has(normalized)) return 0
  if (FALSE_WORDS.has(normalized)) return 1
  return null
}

/**
 * 去掉模型自带的 "A." "B、" 前缀，界面按位置统一标 A/B/C/D。
 * 只有每一项都带着与位置一致的字母时才去，顺序不变；去掉后出现空项或重复项就保持原样。
 */
export function stripOptionLabels(options) {
  const bodies = []
  for (let index = 0; index < options.length; index += 1) {
    const match = OPTION_LABEL.exec(options[index])
    if (!match || match[1].toUpperCase() !== labelAt(index).toUpperCase()) return options
    bodies.push(match[2].trim())
  }
  if (bodies.some(body => !body) || new Set(bodies).size !== bodies.length) return options
  return bodies
}

// 打乱选项前的检查：宁可多跳过，以下任何一条成立就保持模型给的顺序。
// 拉丁字母和数字（含全角）算"词内字符"，前后都不是它们的 A–F 才算独立的字母。
const WORD_CHAR = '[A-Za-z0-9Ａ-Ｚａ-ｚ０-９]'
// 1. 解析或题干里有独立的大写 A–F（含全角）："B正确，A、C、D错误""Option B"。
//    "维生素A""A 类地址"也会命中，只是少打乱一些，没有坏处；TCP、HTTP 这类缩写不算。
//    小写只在跟着"选项""答案""选"时才算（"选项b"），否则英文解析里的冠词 a 会让
//    几乎所有英文题都不打乱，正确答案又回到模型偏爱的位置。
const STANDALONE_LETTER = new RegExp(`(?<!${WORD_CHAR})[A-FＡ-Ｆ](?!${WORD_CHAR})`)
const LOWERCASE_REFERENCE = new RegExp(`(?:选项|答案|选)\\s*[:：是为]?\\s*[a-fａ-ｆ](?!${WORD_CHAR})`)
// 2. 按位置称呼选项："第二项""第二个选项""最后一项""前两项""前者"。
const ORDINAL_REFERENCE = /第[一二三四五六1-6１-６]个?选?项|最后一[个项]|[前后][两二三]项|前者|后者/
// 3. 英文写法："option B""answer is B""choice B"。
const ENGLISH_REFERENCE = /option\s*[A-F]|answer\s*(?:is|:)\s*[A-F]|choice\s*[A-F]/i
// 4. 选项本身以字母标号开头，包括只用空格分隔（"A 甲方承担"）和全角（"Ａ．甲"）。
const OPTION_LABEL_PREFIX = /^\s*[(（]?[A-Fa-fＡ-Ｆａ-ｆ](?:\s*[)）.．、:：,，]|\s)/
// 5. 选项整个由字母组成（"AC""ABD""A、C"）。
const LETTERS_ONLY_OPTION = /^[A-Fa-fＡ-Ｆａ-ｆ]+$/
const LETTER_SEPARATORS = /[\s、,，和与及+&/]/g
// 6. 选项的说法依赖其他选项："以上都对""全部正确""三者都不是""A 和 B""None of these"。
const POSITIONAL_OPTION = /以上|上述|其他选项|其余选项|都对|都正确|都不对|都不正确|都不是|都是|均正确|均不|均是|皆|全部|三者|两者|[A-F]\s*[和与、及]\s*[A-F]|all of|none of|neither|both/i

function refersToOptionPositions(text) {
  return STANDALONE_LETTER.test(text)
    || LOWERCASE_REFERENCE.test(text)
    || ORDINAL_REFERENCE.test(text)
    || ENGLISH_REFERENCE.test(text)
}

function optionDependsOnPosition(option) {
  return OPTION_LABEL_PREFIX.test(option)
    || LETTERS_ONLY_OPTION.test(option.replace(LETTER_SEPARATORS, ''))
    || POSITIONAL_OPTION.test(option)
}

function seededRandom(seedHex) {
  // mulberry32：只要同一道题每次得到同一个顺序即可，不需要密码学强度。
  let state = (Number.parseInt(seedHex.slice(0, 8), 16) || 0x9e3779b9) >>> 0
  return () => {
    state = (state + 0x6d2b79f5) >>> 0
    let value = Math.imul(state ^ (state >>> 15), 1 | state)
    value = (value + Math.imul(value ^ (value >>> 7), 61 | value)) ^ value
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296
  }
}

/**
 * 打乱选择题的选项顺序，并相应更新 answer_index。
 *
 * 模型很容易把正确答案固定放在某个位置（实测一批九道题全在第一项），不打乱的话
 * 学习者很快就不用读题了。顺序由题干指纹决定，所以同一道题每次打乱的结果相同。
 * 判断题，以及解析、题干或选项可能按位置指代选项的题（规则见上），原样返回。
 */
export function shuffleCardOptions(card) {
  if (!card || card.type !== 'choice' || card.options.length < 3) return card
  if (refersToOptionPositions(card.explanation) || refersToOptionPositions(card.question)) return card
  if (card.options.some(optionDependsOnPosition)) return card

  const random = seededRandom(card.hash)
  const order = card.options.map((_, index) => index)
  for (let index = order.length - 1; index > 0; index -= 1) {
    const swap = Math.floor(random() * (index + 1))
    ;[order[index], order[swap]] = [order[swap], order[index]]
  }
  return {
    ...card,
    options: order.map(index => card.options[index]),
    answer_index: order.indexOf(card.answer_index),
  }
}

function choiceAnswerIndex(text, options, answer) {
  const probe = { question: text, options, answer, type: 'choice' }
  const matches = []
  options.forEach((option, index) => {
    if (answersMatch(probe, option)) matches.push(index)
  })
  return matches.length === 1 ? matches[0] : null
}

function textField(value) {
  if (typeof value === 'string') return value
  if (typeof value === 'number' && Number.isFinite(value)) return String(value)
  return ''
}

/**
 * 把模型返回的一道题变成题卡正文（不含 card_id 和 created_at，由引擎补上）；
 * 格式不合格（答案对不上选项等）返回 null。
 * 题卡要在手机上一屏显示、点一下判对错，所以不合格的题直接丢掉，而不是让整批失败。
 */
export function cardFromQuestion(question, questionType, documentId, { order, pageNumber }) {
  if (!question || typeof question !== 'object') return null
  const text = textField(question.question).trim()
  const answer = textField(question.answer).trim()
  if (!text || !answer || charLength(text) > MAX_QUESTION_CHARS) return null

  let options
  let answerIndex
  if (questionType === 'true_false') {
    options = [...TRUE_FALSE_OPTIONS]
    answerIndex = trueFalseIndex(answer)
  } else {
    const raw = Array.isArray(question.options) ? question.options : []
    options = raw.map(option => textField(option).trim()).filter(Boolean)
    if (options.length < 2 || options.length > 6 || new Set(options).size !== options.length) {
      return null
    }
    if (options.some(option => charLength(option) > MAX_OPTION_CHARS)) return null
    answerIndex = choiceAnswerIndex(text, options, answer)
    options = stripOptionLabels(options)
  }
  if (answerIndex === null) return null

  return {
    document_id: documentId,
    type: questionType === 'true_false' ? 'true_false' : 'choice',
    question: text,
    options,
    answer_index: answerIndex,
    explanation: sliceChars(textField(question.explanation).trim(), MAX_EXPLANATION_CHARS),
    source: sliceChars(textField(question.source).trim(), MAX_SOURCE_CHARS),
    page_number: Number.isInteger(pageNumber) ? pageNumber : null,
    order,
    hash: questionHash(text),
  }
}
