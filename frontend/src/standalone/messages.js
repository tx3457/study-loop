/* 拼接给用户看的提示时用：引擎和浏览器给的说明不一定以句号结尾，
   直接接在"导入失败："后面再接下一句，会变成"…请稍后重试现有的数据没有改动"。 */

const SENTENCE_END = /[。！？.!?…」』）)]$/

/** 错误说明；没有可读的说明时用 fallback。 */
export function messageOf(error, fallback) {
  const message = typeof error?.message === 'string' ? error.message.trim() : ''
  return message || fallback
}

/** 保证以句末标点结尾，后面可以直接接下一句。 */
export function sentence(text) {
  const value = String(text ?? '').trim()
  if (!value) return ''
  return SENTENCE_END.test(value) ? value : `${value}。`
}
