// 题卡校验与选项字母前缀（对应 tests/test_practice.py 的 TestCardFromQuestion）。

import { describe, test } from 'node:test'
import assert from 'node:assert/strict'

import { answersMatch, cardFromQuestion, questionHash, shuffleCardOptions } from '../cards.js'
import { question } from './support.js'

function card(raw, type = 'choice') {
  return cardFromQuestion(raw, type, 'notes.md', { order: 0, pageNumber: 3 })
}

describe('cardFromQuestion', () => {
  test('字母答案对应到它的选项', () => {
    const result = card(question('哪一个？', 'choice', 'C'))
    assert.equal(result.answer_index, 2)
    assert.equal(result.type, 'choice')
    assert.equal(result.page_number, 3)
    assert.equal(result.document_id, 'notes.md')
    assert.equal(result.order, 0)
  })

  test('模型自带的选项字母被去掉，顺序不变', () => {
    const result = card(question('哪一个？', 'choice', 'C'))
    assert.deepEqual(result.options, ['甲', '乙', '丙', '丁'])
    assert.equal(result.answer_index, 2)

    const mixed = { question: '哪一个？', options: ['A、甲', '（B）乙', 'C: 丙', 'D．丁'], answer: 'D', explanation: '', source: '' }
    assert.deepEqual(card(mixed).options, ['甲', '乙', '丙', '丁'])
    assert.equal(card(mixed).answer_index, 3)
  })

  test('字母不是按位置标的选项保留原文', () => {
    for (const options of [
      ['B. 甲', 'A. 乙', 'C. 丙', 'D. 丁'], // 字母和位置对不上
      ['A. 甲', '乙', 'C. 丙', 'D. 丁'], // 不是每一项都带字母
      ['A. 相同', 'B. 相同', 'C. 丙', 'D. 丁'], // 去掉后会重复
      ['A/B 测试', '灰度发布', '回滚', '压测'], // 开头的字母是正文
    ]) {
      const result = card({ question: '哪一个？', options, answer: options[2], explanation: '', source: '' })
      assert.deepEqual(result.options, options)
      assert.equal(result.answer_index, 2)
    }
  })

  test('答案给的是选项原文', () => {
    const result = card({
      question: 'RRF 做什么？',
      options: ['融合多路排序', '存储向量', '切分文档', '生成答案'],
      answer: '融合多路排序',
      explanation: '',
      source: '',
    })
    assert.equal(result.answer_index, 0)
  })

  test('答案不在选项里的题被丢弃', () => {
    assert.equal(card(question('哪一个？', 'choice', 'Z')), null)
  })

  test('选项重复的题被丢弃', () => {
    assert.equal(card({ question: '哪一个？', options: ['甲', '甲', '乙', '丙'], answer: '乙', explanation: '', source: '' }), null)
  })

  test('选项太少、太多或太长的题被丢弃', () => {
    assert.equal(card({ question: '哪一个？', options: ['甲'], answer: '甲', explanation: '', source: '' }), null)
    const seven = ['1', '2', '3', '4', '5', '6', '7']
    assert.equal(card({ question: '哪一个？', options: seven, answer: '1', explanation: '', source: '' }), null)
    const long = ['长'.repeat(241), '乙', '丙', '丁']
    assert.equal(card({ question: '哪一个？', options: long, answer: '乙', explanation: '', source: '' }), null)
  })

  test('判断题用固定选项', () => {
    const result = card({ question: '学习率越大越好。', options: ['对', '错'], answer: '错', explanation: '', source: '' }, 'true_false')
    assert.deepEqual(result.options, ['正确', '错误'])
    assert.equal(result.answer_index, 1)
    assert.equal(result.type, 'true_false')
    const yes = card({ question: '梯度下降沿负梯度方向。', answer: '正确。', explanation: '', source: '' }, 'true_false')
    assert.equal(yes.answer_index, 0)
  })

  test('判断题答案认不出时丢弃', () => {
    assert.equal(card({ question: '学习率越大越好。', options: ['对', '错'], answer: '视情况而定', explanation: '', source: '' }, 'true_false'), null)
  })

  test('题干过长或为空的题被丢弃', () => {
    assert.equal(card(question('长'.repeat(2000))), null)
    assert.equal(card(question('   ')), null)
    assert.equal(card(null), null)
    assert.equal(card({ question: '哪一个？', options: ['甲', '乙'], answer: null }), null)
  })

  test('解析和出处按上限截断', () => {
    const result = card({ ...question('哪一个？'), explanation: '解'.repeat(1300), source: '源'.repeat(900) })
    assert.equal(result.explanation.length, 1200)
    assert.equal(result.source.length, 800)
  })
})

describe('answersMatch 与题干指纹', () => {
  test('字母、带字母的原文、选项原文都能对上', () => {
    const probe = { answer: 'B', options: ['A. 甲', 'B. 乙', 'C. 丙'], type: 'choice' }
    assert.equal(answersMatch(probe, 'b'), true)
    assert.equal(answersMatch(probe, 'B. 乙'), true)
    assert.equal(answersMatch(probe, '乙'), true)
    assert.equal(answersMatch(probe, '甲'), false)
  })

  test('只差空白和大小写的题干指纹相同', () => {
    assert.equal(questionHash('同一道题'), questionHash('同 一 道 题'))
    assert.equal(questionHash('Hello World'), questionHash('helloworld'))
    assert.notEqual(questionHash('题 1'), questionHash('题 2'))
    assert.match(questionHash('任意'), /^[0-9a-f]{16}$/)
  })
})

describe('shuffleCardOptions', () => {
  function answerFirst(text, extra = {}) {
    // 模型的典型输出：正确答案总在第一项。
    return card({
      question: text,
      options: ['正确的说法', '干扰项一', '干扰项二', '干扰项三'],
      answer: '正确的说法',
      explanation: '原文是这样写的。',
      source: '原文片段',
      ...extra,
    })
  }

  test('打乱后正确答案仍然指向同一项，选项一个不少', () => {
    for (let index = 0; index < 40; index += 1) {
      const original = answerFirst(`第 ${index} 题：哪一项正确？`)
      const shuffled = shuffleCardOptions(original)
      assert.equal(shuffled.options[shuffled.answer_index], '正确的说法')
      assert.deepEqual([...shuffled.options].sort(), [...original.options].sort())
      assert.equal(shuffled.hash, original.hash)
    }
  })

  test('正确答案不再固定在第一项，四个位置都会出现', () => {
    const positions = new Set()
    let first = 0
    for (let index = 0; index < 200; index += 1) {
      const shuffled = shuffleCardOptions(answerFirst(`第 ${index} 题：哪一项正确？`))
      positions.add(shuffled.answer_index)
      if (shuffled.answer_index === 0) first += 1
    }
    assert.deepEqual([...positions].sort(), [0, 1, 2, 3])
    // 均匀的话约 50 道在第一项；留足余量，只防"几乎都在第一项"。
    assert.ok(first < 90, `有 ${first} 道题的正确答案在第一项`)
  })

  test('同一道题每次打乱的结果相同', () => {
    const original = answerFirst('同一道题')
    assert.deepEqual(shuffleCardOptions(original), shuffleCardOptions(original))
  })

  test('解析或题干用字母指代选项时保持原来的顺序', () => {
    for (const explanation of ['原文如此，所以选项 A 正确。', '答案是A。', '因此 A 项正确。', '（A）与原文一致。', '故选 A']) {
      const original = answerFirst('哪一项正确？', { explanation })
      assert.deepEqual(shuffleCardOptions(original), original, explanation)
    }
    const byQuestion = answerFirst('下列说法中，选项 A 与原文的关系是？')
    assert.deepEqual(shuffleCardOptions(byQuestion), byQuestion)
  })

  test('选项的说法依赖其他选项的位置时保持原来的顺序', () => {
    for (const last of ['以上都对', '上述说法都不正确', 'A 和 B', 'All of the above']) {
      const original = card({
        question: '哪一项正确？',
        options: ['说法一', '说法二', '说法三', last],
        answer: last,
        explanation: '三种说法都出自原文。',
        source: '',
      })
      assert.deepEqual(shuffleCardOptions(original), original, last)
    }
  })

  test('正文里的普通英文缩写不算用字母指代选项', () => {
    const original = answerFirst('TCP 和 UDP 哪个面向连接？', {
      explanation: 'TCP 是面向连接的协议（Transmission Control Protocol），选 TCP 这一说法与原文一致。',
    })
    const shuffled = shuffleCardOptions(original)
    assert.equal(shuffled.options[shuffled.answer_index], '正确的说法')
    assert.notDeepEqual(
      Array.from({ length: 30 }, (_, index) => shuffleCardOptions(answerFirst(`TCP 题 ${index}`, {
        explanation: 'TCP 是面向连接的协议，选 TCP 这一说法与原文一致。',
      })).answer_index),
      Array.from({ length: 30 }, () => 0),
    )
  })

  test('判断题和只有两个选项的题不打乱', () => {
    const trueFalse = card(question('学习率越大越好。', 'true_false'), 'true_false')
    assert.deepEqual(shuffleCardOptions(trueFalse), trueFalse)
    const two = card({ question: '是哪一个？', options: ['甲', '乙'], answer: '甲', explanation: '', source: '' })
    assert.deepEqual(shuffleCardOptions(two), two)
  })
})

describe('shuffleCardOptions 的跳过规则（宁可多跳过）', () => {
  const OPTIONS = ['甲方承担', '乙方承担', '双方分担', '由法院裁定']

  // 题干指纹决定打乱结果；挑一个确实会打乱的题干，跳过规则不生效时就能看出来。
  function movingCard(extra = {}) {
    for (let index = 0; index < 50; index += 1) {
      const body = card({
        question: `谁承担费用？（${index}）`,
        options: OPTIONS,
        answer: '乙方承担',
        explanation: '原文如此。',
        source: '',
      })
      if (shuffleCardOptions(body).options.some((option, at) => option !== body.options[at])) {
        return card({
          question: `谁承担费用？（${index}）`,
          options: OPTIONS,
          answer: '乙方承担',
          explanation: '原文如此。',
          source: '',
          ...extra,
        })
      }
    }
    throw new Error('找不到会被打乱的题干')
  }

  test('对照：普通题目会被打乱', () => {
    const original = movingCard()
    assert.notDeepEqual(shuffleCardOptions(original).options, original.options)
  })

  test('解析里用字母、序数、英文指代选项时不打乱', () => {
    for (const explanation of [
      'B正确，A、C、D错误。',
      'A、B 均符合原文，但只有乙方承担是正确的。',
      '第二项与原文一致，其余三项都与原文不符。',
      '第二个选项与原文一致。',
      '最后一项是干扰项。',
      '前两项容易混淆。',
      '前者正确，后者错误。',
      '选项b正确。',
      '选项Ｂ正确。',
      'Option B is correct according to the text.',
      'The answer is B.',
      'Choice C is wrong.',
      'B 说法正确，与原文一致。',
    ]) {
      const original = movingCard({ explanation })
      assert.deepEqual(shuffleCardOptions(original), original, explanation)
    }
  })

  test('题干里有独立的字母时不打乱', () => {
    const original = movingCard({ question: '关于 A 类地址，谁承担费用？' })
    assert.deepEqual(shuffleCardOptions(original), original)
  })

  test('选项带字母标号或整个由字母组成时不打乱', () => {
    for (const [options, answer] of [
      [['甲方承担', '乙方承担', '双方分担', 'AC'], 'AC'],
      [['甲方承担', '乙方承担', '双方分担', 'ABD'], 'ABD'],
      [['A 甲方承担', 'B 乙方承担', 'C 双方分担', 'D 由法院裁定'], 'B'],
      [['Ａ．甲', 'Ｂ．乙', 'Ｃ．丙', 'Ｄ．丁'], 'Ｂ．乙'],
    ]) {
      const original = card({ question: '谁承担费用？', options, answer, explanation: '原文如此。', source: '' })
      assert.ok(original, JSON.stringify(options))
      assert.deepEqual(shuffleCardOptions(original), original, JSON.stringify(options))
    }
  })

  test('选项依赖其他选项时不打乱', () => {
    for (const last of ['全部正确', '以上都不是', '三者都不是', '前三项都对', 'None of these', 'All of these']) {
      const original = card({
        question: '谁承担费用？',
        options: ['甲方承担', '乙方承担', '双方分担', last],
        answer: last,
        explanation: '原文如此。',
        source: '',
      })
      assert.deepEqual(shuffleCardOptions(original), original, last)
    }
  })

  test('英文解析里的冠词 a 不算用字母指代选项，英文题照样打乱', () => {
    function answerFirst(text, extra = {}) {
      return card({
        question: text,
        options: ['正确的说法', '干扰项一', '干扰项二', '干扰项三'],
        answer: '正确的说法',
        explanation: '原文是这样写的。',
        source: '原文片段',
        ...extra,
      })
    }
    const positions = new Set()
    for (let index = 0; index < 60; index += 1) {
      const shuffled = shuffleCardOptions(answerFirst(`Question ${index}: which statement is true?`, {
        explanation: 'TCP is a connection-oriented protocol, so a handshake is required before data transfer.',
      }))
      assert.equal(shuffled.options[shuffled.answer_index], '正确的说法')
      positions.add(shuffled.answer_index)
    }
    assert.deepEqual([...positions].sort(), [0, 1, 2, 3])
    // 小写字母跟在"选项""答案"后面时仍然算。
    for (const explanation of ['答案是b。', '选项 c 与原文一致。', '选d。']) {
      const original = answerFirst('哪一项正确？', { explanation })
      assert.deepEqual(shuffleCardOptions(original), original, explanation)
    }
  })

  test('TCP、HTTP、DNS 这类缩写不算，打乱后的分布仍然大致均匀', () => {
    const counts = [0, 0, 0, 0]
    for (let index = 0; index < 400; index += 1) {
      const original = card({
        question: `第 ${index} 题：HTTP 建立在哪个协议之上？`,
        options: ['TCP', 'UDP', 'ICMP', 'ARP'],
        answer: 'TCP',
        explanation: 'HTTP 通常运行在 TCP 之上，DNS 查询多用 UDP。',
        source: '',
      })
      const shuffled = shuffleCardOptions(original)
      assert.equal(shuffled.options[shuffled.answer_index], 'TCP')
      counts[shuffled.answer_index] += 1
    }
    // 均匀时每个位置约 100 道。
    for (const count of counts) assert.ok(count > 60 && count < 140, JSON.stringify(counts))
  })
})
