import { ImportError, TOO_LARGE_TO_READ_MESSAGE } from './importError.js'

/* ═══════════════════════════════════════════════════════════════════
   .txt / .md：整份作为一段
   ═══════════════════════════════════════════════════════════════════ */

export const NOT_UTF8_MESSAGE = '文件编码不是 UTF-8，请先另存为 UTF-8 编码再导入。'

/** 按 UTF-8 严格解码；遇到不合法的字节序列时报错，而不是用乱码替换。开头的 BOM 会被去掉。 */
export function decodeUtf8(bytes) {
  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(bytes)
  } catch (error) {
    if (error instanceof RangeError) throw new ImportError(TOO_LARGE_TO_READ_MESSAGE)
    throw new ImportError(NOT_UTF8_MESSAGE)
  }
}

export function textSections(bytes) {
  const text = decodeUtf8(bytes).replace(/\r\n?/g, '\n').trim()
  if (!text) throw new ImportError('这个文件里没有文字。')
  return [{ text, page_number: null }]
}
