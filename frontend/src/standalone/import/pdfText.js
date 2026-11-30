import { ImportError } from './importError.js'

/* ═══════════════════════════════════════════════════════════════════
   PDF 取字之后的纯文本处理：拼行、去掉页码行和目录、判断是不是扫描件

   参考 services/pdf_boilerplate.py 的思路，做了简化：
   - 页码行：每页只看首尾各两行非空行里"只有页码"的行（"12"、"- 12 -"、
     "Page 12 of 30"、"第 12 页 共 30 页"）。印刷页码 = 物理页码 + 全书统一的偏移，
     同一个偏移至少在两页、且不少于三成的页面上成立才删，所以章节号这类
     碰巧只有一个数字的行不会被删。
   - 目录：同一页至少 3 行"标题……页码"点线格式、页码不递减，并且这一页或与它
     相连的目录页上有"目录""Contents"之类的标题，才删掉这些条目和标题。
   - 删完整页为空就丢掉这一页；删完全书什么都不剩时保持原样。
   另外，浏览器"打印成 PDF"等工具生成的中文 PDF，常把"二""页""力"这类字记成
   字形相同的部首字符（康熙部首 U+2F00 起、部首补充 U+2E80 起），取出的字看着一样，
   模型却读成别的字。这里换回对应的汉字。
   与界面和 pdf.js 无关，可以在 Node 里直接测试。
   ═══════════════════════════════════════════════════════════════════ */

export const SCANNED_PDF_MESSAGE = '这份 PDF 是扫描件，里面没有可以读取的文字。'

const EDGE_LINES = 2
const FOLIO_MIN_PAGES = 2
const FOLIO_MIN_PAGE_FRACTION = 0.3
const TOC_MIN_ENTRIES = 3

const FOLIO = /^[\s\-–—|·•/]*(?:page|pg\.?|p\.|第)?\s*(\d{1,4})\s*页?\s*(?:(?:of|\/|共)\s*(\d{1,4})\s*(?:页|pages?)?)?[\s\-–—|·•/]*$/i
const TOC_ENTRY = /(?:\.{4,}|…{2,}|·{4,}|．{4,}|(?:\. ){4,})\s*(\d{1,4})\s*$/
const TOC_HEADINGS = new Set(['目录', '目次', '内容', 'contents', 'tableofcontents'])

// 部首补充区到对应汉字（Unicode EquivalentUnifiedIdeograph.txt），两个字符一对。
// 康熙部首区的对应就是 NFKC，不用列表。
const RADICAL_SUPPLEMENT_PAIRS = '⺁厂⺂乛⺃乚⺄乙⺅亻⺆冂⺇𠘨⺈刀⺉刂⺊卜⺋㔾⺌小⺍小⺎兀⺏尣⺐尢⺑𡯂⺒巳⺓幺⺔彑⺕𫜹⺖忄⺗心⺘扌⺙攵⺛旡⺜日⺝月⺞歺⺟母⺠民⺡氵⺢氺⺣灬⺤爫⺥爫⺦丬⺧牛⺨犭⺩王⺪𤴔⺫目⺬示⺭礻⺮𥫗⺯糹⺰纟⺱罓⺲罒⺳㓁⺴冗⺵𦉫⺶羊⺷𦍌⺸𦍋⺹耂⺺肀⺻聿⺼肉⺽𦥑⺾艹⺿艹⻀艹⻁虎⻂衤⻃覀⻄西⻅见⻆角⻇𧢲⻈讠⻉贝⻊𧾷⻋车⻌辶⻍辶⻎辶⻏邑⻐钅⻑長⻒镸⻓长⻔门⻕𨸏⻖阝⻗雨⻘青⻙韦⻚页⻛风⻜飞⻝食⻞𩙿⻟飠⻠饣⻡𩠐⻢马⻣骨⻤鬼⻥鱼⻦鸟⻧卤⻨麦⻩黄⻪黾⻫斉⻬齐⻭歯⻮齿⻯竜⻰龙⻱龜⻲亀⻳龟'
const RADICAL_SUPPLEMENT = (() => {
  const chars = Array.from(RADICAL_SUPPLEMENT_PAIRS)
  const map = new Map()
  for (let index = 0; index < chars.length; index += 2) map.set(chars[index], chars[index + 1])
  return map
})()

/** 把部首字符换回对应的汉字，其他字符不动。 */
export function normalizeCjkRadicals(text) {
  return text.replace(/[\u2E80-\u2EFF\u2F00-\u2FDF]/g, char => (
    RADICAL_SUPPLEMENT.get(char) ?? char.normalize('NFKC')
  ))
}

/**
 * 把 pdf.js 一页的 textContent.items 拼成多行文字。
 * 有 hasEOL 时换行；没有标记但纵坐标明显变了，也当作换了一行。
 */
export function pageTextFromItems(items) {
  let text = ''
  let lastY = null
  for (const item of items) {
    if (typeof item?.str !== 'string') continue
    const y = Array.isArray(item.transform) ? item.transform[5] : null
    if (item.str && y !== null && lastY !== null && !text.endsWith('\n')) {
      const lineGap = Math.max(2, (Number(item.height) || 0) * 0.5)
      if (Math.abs(y - lastY) > lineGap) text += '\n'
    }
    text += item.str
    if (item.hasEOL) text += '\n'
    if (item.str && y !== null) lastY = y
  }
  return tidyPageText(normalizeCjkRadicals(text))
}

/** 行内连续空白合成一个空格，去掉行首尾空白，最多保留一个空行。 */
export function tidyPageText(text) {
  return text
    .split(/\r\n?|\n/)
    .map(line => line.replace(/[ \t\u00a0\u3000]+/g, ' ').trim())
    .join('\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim()
}

function edgeIndexes(lines) {
  const nonEmpty = []
  lines.forEach((line, index) => { if (line.trim()) nonEmpty.push(index) })
  return [...new Set([...nonEmpty.slice(0, EDGE_LINES), ...nonEmpty.slice(-EDGE_LINES)])]
}

function folioNumber(line) {
  const match = FOLIO.exec(line)
  if (!match) return null
  const number = Number(match[1])
  // "3 / 2" 这种总数比页码还小的，不是页码。
  if (match[2] !== undefined && Number(match[2]) < number) return null
  return number
}

/** 每页要删的页码行：返回 Map<页序号, Set<行号>>。 */
function folioLines(pageLines) {
  const byOffset = new Map()
  pageLines.forEach((lines, pageIndex) => {
    for (const lineIndex of edgeIndexes(lines)) {
      const number = folioNumber(lines[lineIndex])
      if (number === null) continue
      const offset = number - (pageIndex + 1)
      if (!byOffset.has(offset)) byOffset.set(offset, [])
      byOffset.get(offset).push([pageIndex, lineIndex])
    }
  })

  const needed = Math.max(FOLIO_MIN_PAGES, Math.ceil(FOLIO_MIN_PAGE_FRACTION * pageLines.length))
  const qualified = [...byOffset.values()].filter(found => (
    new Set(found.map(([pageIndex]) => pageIndex)).size >= needed
  ))
  const result = new Map()
  // 两个偏移都说得通时拿不准，不删。
  if (qualified.length !== 1) return result
  for (const [pageIndex, lineIndex] of qualified[0]) {
    if (!result.has(pageIndex)) result.set(pageIndex, new Set())
    result.get(pageIndex).add(lineIndex)
  }
  return result
}

/** 目录页要删的条目和标题：返回 Map<页序号, Set<行号>>。 */
function tocLines(pageLines) {
  const entries = new Map()
  const headings = new Map()
  pageLines.forEach((lines, pageIndex) => {
    const found = []
    lines.forEach((line, lineIndex) => {
      const match = TOC_ENTRY.exec(line)
      if (match) found.push([lineIndex, Number(match[1])])
    })
    const numbers = found.map(([, number]) => number)
    if (found.length < TOC_MIN_ENTRIES || numbers.some((number, i) => i > 0 && number < numbers[i - 1])) return
    entries.set(pageIndex, new Set(found.map(([lineIndex]) => lineIndex)))
    headings.set(pageIndex, new Set(lines.flatMap((line, lineIndex) => (
      TOC_HEADINGS.has(line.replace(/\s+/g, '').toLowerCase()) ? [lineIndex] : []
    ))))
  })

  const result = new Map()
  for (const pageIndex of [...entries.keys()].sort((a, b) => a - b)) {
    if (result.has(pageIndex)) continue
    const run = [pageIndex]
    while (entries.has(run.at(-1) + 1)) run.push(run.at(-1) + 1)
    if (run.some(page => headings.get(page).size > 0)) {
      for (const page of run) result.set(page, new Set([...entries.get(page), ...headings.get(page)]))
    }
  }
  return result
}

/**
 * 按页去掉页码行和目录条目。返回与输入逐页对齐的数组，null 表示这一页只剩被删的
 * 内容、应当丢掉。清理后什么都不剩时原样返回。
 */
export function stripPdfBoilerplate(pages) {
  const pageLines = pages.map(page => page.split('\n'))
  const folios = folioLines(pageLines)
  const toc = tocLines(pageLines)

  const cleaned = pageLines.map((lines, pageIndex) => {
    const drop = new Set([...(folios.get(pageIndex) ?? []), ...(toc.get(pageIndex) ?? [])])
    if (drop.size === 0) return lines.join('\n')
    const kept = lines.filter((_, lineIndex) => !drop.has(lineIndex))
    return kept.some(line => line.trim()) ? tidyPageText(kept.join('\n')) : null
  })
  return cleaned.some(page => page && page.trim()) ? cleaned : [...pages]
}

/**
 * 每页的文字 → 导入用的 sections（每页一段，页码从 1 开始）。
 * 整份都取不出文字时按扫描件报错。
 */
export function pdfSectionsFromPages(pageTexts) {
  const pages = pageTexts.map(text => tidyPageText(text ?? ''))
  if (!pages.some(Boolean)) throw new ImportError(SCANNED_PDF_MESSAGE)
  return stripPdfBoilerplate(pages)
    .map((text, index) => ({ text, page_number: index + 1 }))
    .filter(section => section.text)
}
