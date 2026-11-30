// 切片规则（services/chunker.py 的语义切分）。

import { describe, test } from 'node:test'
import assert from 'node:assert/strict'

import { chunkSections, splitText } from '../chunker.js'
import { charLength } from '../util.js'

const SENTENCE = '反向传播通过链式法则逐层计算梯度。' // 17 字

describe('splitText', () => {
  test('短段落合在同一片里，用空行连接', () => {
    const a = '甲'.repeat(150)
    const b = '乙'.repeat(150)
    assert.deepEqual(splitText(`${a}\n\n${b}`), [`${a}\n\n${b}`])
  })

  test('合起来超过 500 字时按段落分片', () => {
    const a = '甲'.repeat(300)
    const b = '乙'.repeat(300)
    assert.deepEqual(splitText(`${a}\n\n${b}`), [a, b])
  })

  test('超长段落按句子切，每片不超过 500 字', () => {
    const paragraph = SENTENCE.repeat(70) // 1190 字
    const pieces = splitText(paragraph)
    assert.ok(pieces.length >= 3)
    for (const piece of pieces) {
      assert.ok(charLength(piece) <= 500)
      assert.ok(piece.endsWith('。'))
    }
    assert.equal(pieces.join(''), paragraph)
  })

  test('超长句子按逗号等次级标点切', () => {
    const sentence = '这是一个从句，'.repeat(100) + '结束。' // 703 字
    const pieces = splitText(sentence)
    assert.ok(pieces.length >= 2)
    for (const piece of pieces) assert.ok(charLength(piece) <= 500)
    assert.ok(pieces[0].endsWith('，'))
    assert.equal(pieces.join(''), sentence)
  })

  test('没有标点的超长字符串按 500 字硬切', () => {
    const text = '字'.repeat(1200)
    assert.deepEqual(splitText(text).map(charLength), [500, 500, 200])
  })

  test('硬切按字符而不是 UTF-16 单元，不会把 emoji 切成两半', () => {
    const text = '😀'.repeat(600)
    const pieces = splitText(text)
    assert.deepEqual(pieces.map(charLength), [500, 100])
    assert.equal(pieces.join(''), text)
  })

  test('短于 100 字的片段并到下一片', () => {
    const short = '前言很短。'
    const long = SENTENCE.repeat(40) // 680 字，单独走句子切分
    const pieces = splitText(`${short}\n\n${long}`)
    assert.ok(pieces[0].startsWith(`${short}\n\n`))
    assert.equal(pieces.join('').replace('\n\n', ''), short + long)
  })

  test('统一换行和空白', () => {
    assert.deepEqual(splitText('第一行\r\n\r\n第二行　　有  空格\t制表'), ['第一行\n\n第二行 有 空格 制表'])
    assert.deepEqual(splitText('  \n\n  '), [])
  })
})

describe('chunkSections', () => {
  test('片段编号在整份材料里连续，页码跟着所在部分', () => {
    const chunks = chunkSections([
      { text: '甲'.repeat(300) + '\n\n' + '乙'.repeat(300), page_number: 1 },
      { text: '   ', page_number: 2 },
      { text: '丙'.repeat(120), page_number: null },
      { text: '丁'.repeat(120), page_number: '4' },
      { text: 42, page_number: 5 },
    ])
    assert.deepEqual(chunks.map(chunk => [chunk.chunk_index, chunk.page_number, chunk.text[0]]), [
      [0, 1, '甲'],
      [1, 1, '乙'],
      [2, null, '丙'],
      [3, null, '丁'],
    ])
  })
})
