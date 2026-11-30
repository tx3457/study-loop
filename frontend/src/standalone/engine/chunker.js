// 材料切片，移植自 services/chunker.py 的 AdaptiveChunker._semantic_split：
//   L1 段落：按空行切；相邻段落合起来不超过 chunk_size 就放在同一片
//   L2 句子：单段超长时按 。！？；及英文句末标点切
//   L3 标点：单句还超长时按 ，、：等次级标点继续切
//   L4 硬切：标点也救不了的极长字符串，按 chunk_size 直接切
// 最后把短于 min_chunk_size 的片段并到下一片。
// Python 版本对 PDF 另走一套带 50 字重叠的切法；这里每一页（section）都走上面这套，不做重叠。

import { CHUNK_SIZE, MIN_CHUNK_SIZE } from './constants.js'
import { charLength, isPlainObject } from './util.js'

const PARAGRAPH_SEP = /\n\s*\n/
const SENTENCE_SEP = /(?<=[。！？；])|(?<=[.!?;]\s)/
const PUNCT_SEP = /(?<=[，、：:,])/

function normalize(text) {
  return text
    .replaceAll('\r\n', '\n')
    .replaceAll('　', ' ')
    .replace(/[ \t]+/g, ' ')
    .trim()
}

function splitParagraphs(text) {
  return text.split(PARAGRAPH_SEP).map(part => part.trim()).filter(Boolean)
}

function splitByPunct(text, size) {
  const chunks = []
  let buf = ''
  for (const piece of text.split(PUNCT_SEP)) {
    if (!piece) continue
    if (charLength(buf) + charLength(piece) > size) {
      if (buf) chunks.push(buf)
      if (charLength(piece) > size) {
        // L4 硬切：这一段自己就超长，按 size 直接截断。
        const chars = Array.from(piece)
        for (let start = 0; start < chars.length; start += size) {
          chunks.push(chars.slice(start, start + size).join(''))
        }
        buf = ''
      } else {
        buf = piece
      }
    } else {
      buf += piece
    }
  }
  if (buf) chunks.push(buf)
  return chunks
}

function splitLong(paragraph, size) {
  const chunks = []
  let buf = ''
  for (const raw of paragraph.split(SENTENCE_SEP)) {
    const sentence = raw.trim()
    if (!sentence) continue
    if (charLength(sentence) > size) {
      if (buf) {
        chunks.push(buf)
        buf = ''
      }
      chunks.push(...splitByPunct(sentence, size))
      continue
    }
    if (charLength(buf) + charLength(sentence) > size) {
      if (buf) chunks.push(buf)
      buf = sentence
    } else {
      buf += sentence
    }
  }
  if (buf) chunks.push(buf)
  return chunks
}

function mergeTiny(chunks, minSize) {
  if (chunks.length === 0) return []
  const merged = []
  let current = chunks[0]
  for (const next of chunks.slice(1)) {
    if (charLength(current) < minSize) {
      current = `${current}\n\n${next}`
    } else {
      merged.push(current)
      current = next
    }
  }
  merged.push(current)
  return merged
}

/** 把一段文字切成若干片。 */
export function splitText(text, { chunkSize = CHUNK_SIZE, minChunkSize = MIN_CHUNK_SIZE } = {}) {
  const normalized = normalize(String(text ?? ''))
  if (!normalized) return []
  const chunks = []
  let buf = ''
  for (const paragraph of splitParagraphs(normalized)) {
    const length = charLength(paragraph)
    if (length > chunkSize) {
      if (buf) {
        chunks.push(buf)
        buf = ''
      }
      chunks.push(...splitLong(paragraph, chunkSize))
      continue
    }
    if (charLength(buf) + length + 2 > chunkSize) {
      if (buf) chunks.push(buf)
      buf = paragraph
    } else {
      buf = buf ? `${buf}\n\n${paragraph}` : paragraph
    }
  }
  if (buf) chunks.push(buf)
  return mergeTiny(chunks, minChunkSize)
}

/**
 * 把材料的各个部分（通常一页一个）切片，片段编号在整份材料里连续。
 * sections: [{ text, page_number }]；page_number 不是整数时记为 null。
 */
export function chunkSections(sections) {
  const chunks = []
  for (const section of sections) {
    if (!isPlainObject(section) || typeof section.text !== 'string') continue
    const pageNumber = Number.isInteger(section.page_number) ? section.page_number : null
    for (const piece of splitText(section.text)) {
      if (!piece.trim()) continue
      chunks.push({ chunk_index: chunks.length, text: piece, page_number: pageNumber })
    }
  }
  return chunks
}
