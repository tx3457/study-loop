import { unzipSync } from 'fflate'
import { ImportError, TOO_LARGE_TO_READ_MESSAGE } from './importError.js'

/* ═══════════════════════════════════════════════════════════════════
   .docx：解压后读 word/document.xml，按段落取文字

   段落之间空一行。表格整张作为一块：每行一行，同一行的单元格用" | "隔开。
   只取正文的 w:t：修订里删掉的文字（w:delText）、域代码（w:instrText）不取；
   文本框等兼容内容（mc:Fallback）和 mc:Choice 是同一份内容，只取一份。
   不用 DOMParser，这样在 Node 里也能直接测试。
   ═══════════════════════════════════════════════════════════════════ */

const DOCUMENT_PART = 'word/document.xml'
// 正文 XML 解压后的上限：压缩率极高的文件可能解压出几个 GB，先看头信息里的大小。
export const MAX_DOCUMENT_XML_BYTES = 50 * 1024 * 1024
export const DOCUMENT_TOO_LARGE_MESSAGE = '这份 Word 文档解压后太大了（正文超过 50MB），请拆成几份再导入。'
const WORDPROCESSING_NAMESPACES = [
  'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
  'http://purl.oclc.org/ooxml/wordprocessingml/main',
]
const BROKEN_FILE_MESSAGE = '这份 Word 文件打不开，可能已损坏，或者不是 .docx 格式（旧版 .doc 请先另存为 .docx）。'

const ENTITIES = { lt: '<', gt: '>', amp: '&', quot: '"', apos: "'" }

function decodeEntities(text) {
  return text.replace(/&(#x[0-9a-f]+|#\d+|[a-z]+);/gi, (match, entity) => {
    if (entity[0] === '#') {
      const code = entity[1] === 'x' || entity[1] === 'X'
        ? Number.parseInt(entity.slice(2), 16)
        : Number.parseInt(entity.slice(1), 10)
      return Number.isInteger(code) && code >= 0 && code <= 0x10ffff ? String.fromCodePoint(code) : match
    }
    return ENTITIES[entity] ?? match
  })
}

// 正文命名空间在文档里用的前缀，几乎总是 w。
function wordPrefix(xml) {
  const declaration = /xmlns:([\w.-]+)\s*=\s*["']([^"']+)["']/g
  for (const match of xml.slice(0, 8192).matchAll(declaration)) {
    if (WORDPROCESSING_NAMESPACES.includes(match[2])) return match[1]
  }
  return 'w'
}

/** 从 document.xml 的内容里取出正文文字。 */
export function documentXmlToText(xml) {
  const prefix = `${wordPrefix(xml)}:`
  const blocks = []
  const paragraphs = [] // 正在读的段落（文本框里的段落会嵌在外层段落里）
  const cells = [] // 正在读的单元格：{ parts }
  const rows = [] // 正在读的表格行：{ cells }
  const tables = [] // 正在读的表格：{ rows }
  let runDepth = 0
  let inTabs = false
  let inText = false
  let skipDepth = 0

  // 段落、表格读完后的去处：在单元格里就归到单元格，否则是正文的一块。
  const emit = (text) => {
    if (!text.trim()) return
    if (cells.length > 0) cells.at(-1).parts.push(text.trim())
    else blocks.push(text.trim())
  }
  const append = (text) => {
    if (paragraphs.length > 0) paragraphs[paragraphs.length - 1] += text
  }

  for (const match of xml.matchAll(/<([^>]*)>|([^<]+)/g)) {
    if (match[2] !== undefined) {
      if (inText && skipDepth === 0) append(decodeEntities(match[2]))
      continue
    }
    const tag = match[1]
    if (tag.startsWith('?') || tag.startsWith('!')) continue
    const closing = tag.startsWith('/')
    const selfClosing = !closing && tag.endsWith('/')
    const name = tag.slice(closing ? 1 : 0).split(/[\s/]/, 1)[0]
    const localName = name.slice(name.indexOf(':') + 1)

    if (localName === 'Fallback') {
      if (closing) skipDepth = Math.max(0, skipDepth - 1)
      else if (!selfClosing) skipDepth += 1
      continue
    }
    if (skipDepth > 0 || !name.startsWith(prefix)) continue

    switch (localName) {
      case 'p':
        if (closing) emit(paragraphs.pop() ?? '')
        else if (!selfClosing) paragraphs.push('')
        break
      case 'r':
        if (closing) runDepth = Math.max(0, runDepth - 1)
        else if (!selfClosing) runDepth += 1
        break
      case 't':
        inText = !closing && !selfClosing
        break
      case 'tabs':
        inTabs = !closing && !selfClosing
        break
      case 'tab':
        // 段落属性里 w:tabs 下的 w:tab 是制表位定义，只有文字里的才是制表符。
        if (runDepth > 0 && !inTabs) append('\t')
        break
      case 'br':
      case 'cr':
        if (runDepth > 0) append('\n')
        break
      case 'noBreakHyphen':
        if (runDepth > 0) append('-')
        break
      case 'tbl':
        if (closing) {
          const table = tables.pop()
          if (table) emit(table.rows.join('\n'))
        } else if (!selfClosing) {
          tables.push({ rows: [] })
        }
        break
      case 'tr':
        if (closing) {
          const row = rows.pop()
          const text = row ? row.cells.filter(Boolean).join(' | ') : ''
          if (text && tables.length > 0) tables.at(-1).rows.push(text)
        } else if (!selfClosing) {
          rows.push({ cells: [] })
        }
        break
      case 'tc':
        if (closing) {
          const cell = cells.pop()
          if (cell && rows.length > 0) rows.at(-1).cells.push(cell.parts.join(' '))
        } else if (!selfClosing) {
          cells.push({ parts: [] })
        }
        break
      default:
        break
    }
  }
  return blocks.join('\n\n')
}

/** 从 .docx 文件的字节里取出正文文字，段落之间空一行。 */
export function extractDocxText(bytes) {
  let files
  let tooLarge = false
  try {
    files = unzipSync(bytes, {
      filter: file => {
        if (file.name !== DOCUMENT_PART) return false
        if (file.originalSize > MAX_DOCUMENT_XML_BYTES) {
          tooLarge = true
          return false
        }
        return true
      },
    })
  } catch (error) {
    if (error instanceof RangeError) throw new ImportError(TOO_LARGE_TO_READ_MESSAGE)
    throw new ImportError(BROKEN_FILE_MESSAGE)
  }
  if (tooLarge) throw new ImportError(DOCUMENT_TOO_LARGE_MESSAGE)
  const part = files[DOCUMENT_PART]
  if (!part) throw new ImportError(BROKEN_FILE_MESSAGE)
  // 头信息里的大小可能不实：实际解出来的也要再查一次。
  if (part.length > MAX_DOCUMENT_XML_BYTES) throw new ImportError(DOCUMENT_TOO_LARGE_MESSAGE)
  try {
    return documentXmlToText(new TextDecoder('utf-8').decode(part))
  } catch (error) {
    if (error instanceof RangeError) throw new ImportError(TOO_LARGE_TO_READ_MESSAGE)
    throw error
  }
}

export function docxSections(bytes) {
  const text = extractDocxText(bytes).trim()
  if (!text) throw new ImportError('这份 Word 文档里没有文字。')
  return [{ text, page_number: null }]
}
