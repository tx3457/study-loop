import { docxSections } from './docx.js'
import { ImportError, TOO_LARGE_TO_READ_MESSAGE } from './importError.js'
import { textSections } from './text.js'

/* ═══════════════════════════════════════════════════════════════════
   把用户选的文件变成引擎要的 sections：[{ text, page_number }]

   .txt / .md 整份一段；.pdf 每页一段并带页码；.docx 整份一段。
   PDF 的取字依赖 pdf.js，只在导入 PDF 时才加载。
   上限：文件 30MB；整份材料 300 万字（四种类型都一样）；PDF 2000 页；
   .docx 的正文解压后 50MB。
   ═══════════════════════════════════════════════════════════════════ */

export { ImportError }

export const MAX_FILE_BYTES = 30 * 1024 * 1024
export const MAX_MATERIAL_CHARS = 3_000_000

export function materialTooLargeMessage(chars) {
  return `这份材料太大了（约 ${Math.round(chars / 10_000)} 万字），请拆成几份再导入。`
}

export function isAbortError(error) {
  return error?.name === 'AbortError'
}

function throwIfAborted(signal) {
  if (signal?.aborted) throw new DOMException('已停止读取', 'AbortError')
}

const KINDS = {
  '.txt': 'text',
  '.md': 'text',
  '.pdf': 'pdf',
  '.docx': 'docx',
}

export const SUPPORTED_TYPES_TEXT = '.txt、.md、.pdf（文字版）和 .docx'

// 文件选择框的 accept：扩展名之外再带上 MIME 类型，安卓的文件选择器按 MIME 类型过滤。
export const FILE_ACCEPT = [
  ...Object.keys(KINDS),
  'text/plain',
  'text/markdown',
  'application/pdf',
  'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
].join(',')

export function fileKind(name) {
  const match = /\.[^./\\]+$/.exec(String(name ?? '').toLowerCase())
  return match ? KINDS[match[0]] ?? null : null
}

/**
 * 读取一个文件（File，或带 name、size、arrayBuffer() 的对象）。
 * 返回 { name, sections }；不能导入时抛出 ImportError，message 可以直接显示。
 * signal 中止时抛出 AbortError（PDF 会停止逐页读取）；onProgress({ page, total })
 * 在读 PDF 的每一页之前调用。
 */
export async function readMaterialFile(file, { signal, onProgress } = {}) {
  try {
    const result = await readSections(file, { signal, onProgress })
    throwIfAborted(signal)
    const chars = result.sections.reduce((sum, section) => sum + section.text.length, 0)
    if (chars > MAX_MATERIAL_CHARS) throw new ImportError(materialTooLargeMessage(chars))
    return result
  } catch (error) {
    // 超大文件解码、拼接字符串时浏览器会抛 RangeError。
    if (error instanceof RangeError) throw new ImportError(TOO_LARGE_TO_READ_MESSAGE)
    throw error
  }
}

async function readSections(file, { signal, onProgress }) {
  const name = String(file?.name ?? '').trim()
  const kind = fileKind(name)
  if (!kind) {
    const hint = /\.doc$/i.test(name) ? '旧版 Word（.doc）请先另存为 .docx。' : ''
    throw new ImportError(`不支持这种文件。可以导入 ${SUPPORTED_TYPES_TEXT} 文件。${hint}`)
  }
  if (file.size > MAX_FILE_BYTES) {
    throw new ImportError('文件超过 30MB，请拆分后再导入。')
  }
  if (file.size === 0) throw new ImportError('这个文件是空的。')

  throwIfAborted(signal)
  const bytes = new Uint8Array(await file.arrayBuffer())
  throwIfAborted(signal)
  if (kind === 'text') return { name, sections: textSections(bytes) }
  if (kind === 'docx') return { name, sections: docxSections(bytes) }
  const { readPdfSections } = await import('./pdfReader.js')
  throwIfAborted(signal)
  return { name, sections: await readPdfSections(bytes, { signal, onProgress }) }
}
