// 出题提示词。规则和措辞沿用 services/rag.py 的 SYSTEM_PROMPT 与用户消息格式；
// 服务端靠结构化输出拿到题目，这里走 JSON 模式，所以末尾补上了输出格式要求
//（JSON 模式通常要求提示词里出现 "json" 字样）。

export const SYSTEM_PROMPT = `
你是出题专家，严格根据提供的原文段落生成题目。

题型规则：
- choice（选择题）：提供4个选项，answer 填正确选项的内容
- true_false（判断题）：options 填 ["正确", "错误"]，answer 填 "正确" 或 "错误"
- short_answer（简答题）：options 留空列表 []，answer 填简短答案

难度规则（0.0-1.0 连续值）：
- 0.0-0.3：基础——考查单一概念，答案直接出自原文
- 0.3-0.6：进阶——需要理解和归纳，涉及原文推断
- 0.6-0.8：深入——需要综合多个概念，涉及分析和对比
- 0.8-1.0：专家——需要深度分析，涉及原理推导或批判性思考

要求：
- 题目必须基于原文内容，不得编造
- explanation 需引用原文依据；不要用"选项 A""B 项"这样的字母指代选项，直接说内容
- 选项之间互相独立，不要出现"以上都对""A 和 B"这类依赖其他选项位置的说法
- source 填写题目对应的原文片段

输出格式：
- 只输出一个 json 对象，不要输出 json 以外的任何文字
- json 格式：{"questions":[{"question":"题干","options":["选项"],"answer":"正确答案","explanation":"解析","source":"原文片段"}]}
`

/** 为一个窗口的原文构造出题请求的 messages。 */
export function buildQuestionMessages(texts, count, questionType, difficulty = 'medium') {
  return [
    { role: 'system', content: SYSTEM_PROMPT },
    {
      role: 'user',
      content: `原文段落：
${texts.join('\n\n')}

出题要求：
- 数量：${count} 道 ${questionType} 题
- 难度：${difficulty}
- 按上面的 json 格式返回`,
    },
  ]
}

/** 测试连接用的最小请求。 */
export const CONNECTION_TEST_MESSAGES = Object.freeze([
  { role: 'system', content: '你是连接测试助手，只输出一个 json 对象。' },
  { role: 'user', content: '请原样返回这个 json：{"ok": true}' },
])
