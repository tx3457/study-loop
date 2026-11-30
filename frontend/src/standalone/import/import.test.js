import assert from 'node:assert/strict'
import { describe, test } from 'node:test'
import { strToU8, zipSync } from 'fflate'
import { DOCUMENT_TOO_LARGE_MESSAGE, MAX_DOCUMENT_XML_BYTES, documentXmlToText, extractDocxText } from './docx.js'
import {
  ImportError,
  MAX_FILE_BYTES,
  MAX_MATERIAL_CHARS,
  fileKind,
  materialTooLargeMessage,
  readMaterialFile,
} from './index.js'
import {
  SCANNED_PDF_MESSAGE,
  normalizeCjkRadicals,
  pageTextFromItems,
  pdfSectionsFromPages,
  stripPdfBoilerplate,
} from './pdfText.js'
import { NOT_UTF8_MESSAGE, decodeUtf8 } from './text.js'

const W_NS = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'

function documentXml(body, prefix = 'w') {
  return `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<${prefix}:document xmlns:${prefix}="${W_NS}" xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"><${prefix}:body>${body}</${prefix}:body></${prefix}:document>`
}

function paragraph(text) {
  return `<w:p><w:pPr><w:tabs><w:tab w:val="left" w:pos="720"/></w:tabs></w:pPr><w:r><w:t xml:space="preserve">${text}</w:t></w:r></w:p>`
}

function docxBytes(xml, extra = {}) {
  return zipSync({
    '[Content_Types].xml': strToU8('<Types/>'),
    'word/document.xml': strToU8(xml),
    ...extra,
  })
}

function fileOf(name, bytes) {
  return new File([bytes], name)
}

describe('fileKind', () => {
  test('按扩展名识别四种类型，不区分大小写', () => {
    assert.equal(fileKind('笔记.md'), 'text')
    assert.equal(fileKind('notes.TXT'), 'text')
    assert.equal(fileKind('讲义.Pdf'), 'pdf')
    assert.equal(fileKind('report.docx'), 'docx')
    assert.equal(fileKind('old.doc'), null)
    assert.equal(fileKind('photo.png'), null)
    assert.equal(fileKind('README'), null)
  })
})

describe('文本文件', () => {
  test('UTF-8 整份作为一段，去掉 BOM 和 Windows 换行', async () => {
    const bytes = new Uint8Array([0xef, 0xbb, 0xbf, ...strToU8('第一章\r\n牛顿第一定律\r\n')])
    const result = await readMaterialFile(fileOf('物理.md', bytes))
    assert.deepEqual(result, {
      name: '物理.md',
      sections: [{ text: '第一章\n牛顿第一定律', page_number: null }],
    })
  })

  test('不是 UTF-8 时明确提示，而不是产生乱码', async () => {
    // "中文" 的 GBK 编码
    const gbk = new Uint8Array([0xd6, 0xd0, 0xce, 0xc4])
    assert.throws(() => decodeUtf8(gbk), { message: NOT_UTF8_MESSAGE })
    await assert.rejects(readMaterialFile(fileOf('gbk.txt', gbk)), error => (
      error instanceof ImportError && error.message.includes('不是 UTF-8')
    ))
  })

  test('只有空白的文件报没有文字', async () => {
    await assert.rejects(readMaterialFile(fileOf('空.txt', strToU8(' \n\n '))), {
      message: '这个文件里没有文字。',
    })
  })
})

describe('文件检查', () => {
  test('拒绝不支持的类型并说明支持哪些', async () => {
    await assert.rejects(readMaterialFile(fileOf('scan.png', new Uint8Array([1]))), error => (
      error instanceof ImportError
      && error.message.includes('.txt')
      && error.message.includes('.md')
      && error.message.includes('.pdf')
      && error.message.includes('.docx')
    ))
    await assert.rejects(readMaterialFile(fileOf('旧文档.doc', new Uint8Array([1]))), {
      message: /另存为 \.docx/,
    })
  })

  test('超过 30MB 不读取内容', async () => {
    let read = false
    const huge = {
      name: '大文件.pdf',
      size: MAX_FILE_BYTES + 1,
      arrayBuffer: async () => { read = true; return new ArrayBuffer(0) },
    }
    await assert.rejects(readMaterialFile(huge), { message: /30MB/ })
    assert.equal(read, false)
  })

  test('整份材料超过 300 万字时拒绝，说明大约多少字', async () => {
    const text = 'a'.repeat(MAX_MATERIAL_CHARS + 1)
    await assert.rejects(readMaterialFile(fileOf('很长.txt', strToU8(text))), {
      message: '这份材料太大了（约 300 万字），请拆成几份再导入。',
    })
    assert.equal(materialTooLargeMessage(4_560_000), '这份材料太大了（约 456 万字），请拆成几份再导入。')
    const ok = await readMaterialFile(fileOf('刚好.txt', strToU8('a'.repeat(MAX_MATERIAL_CHARS))))
    assert.equal(ok.sections[0].text.length, MAX_MATERIAL_CHARS)
  })

  test('中止时不再继续读取', async () => {
    const controller = new AbortController()
    controller.abort()
    await assert.rejects(readMaterialFile(fileOf('笔记.md', strToU8('正文')), { signal: controller.signal }), {
      name: 'AbortError',
    })
  })

  test('空文件', async () => {
    await assert.rejects(readMaterialFile(fileOf('空.docx', new Uint8Array())), { message: '这个文件是空的。' })
  })
})

describe('docx', () => {
  test('按段落取文字，段落之间空一行；制表位定义不当作文字', async () => {
    const xml = documentXml([
      paragraph('第一段'),
      '<w:p/>',
      '<w:p><w:r><w:t>第二段</w:t></w:r><w:r><w:tab/><w:t>A &amp; B &lt;C&gt; &#x4E2D;&#25991;</w:t></w:r></w:p>',
      '<w:p><w:r><w:t>换</w:t><w:br/><w:t>行</w:t></w:r></w:p>',
    ].join(''))
    const result = await readMaterialFile(fileOf('讲义.docx', docxBytes(xml)))
    assert.deepEqual(result.sections, [{
      text: '第一段\n\n第二段\tA & B <C> 中文\n\n换\n行',
      page_number: null,
    }])
  })

  test('表格单元格的文字也取到，每行一行', () => {
    const cell = text => `<w:tc><w:tcPr/>${paragraph(text)}</w:tc>`
    const xml = documentXml([
      paragraph('表 1 常见单位'),
      `<w:tbl><w:tblPr/><w:tr>${cell('物理量')}${cell('单位')}</w:tr><w:tr>${cell('力')}${cell('牛顿')}</w:tr></w:tbl>`,
      paragraph('表后正文'),
    ].join(''))
    assert.equal(documentXmlToText(xml), '表 1 常见单位\n\n物理量 | 单位\n力 | 牛顿\n\n表后正文')
  })

  test('不取删除的修订、域代码和兼容内容的重复副本', () => {
    const xml = documentXml([
      '<w:p><w:del><w:r><w:delText>删掉的</w:delText></w:r></w:del><w:r><w:instrText>PAGE</w:instrText></w:r><w:r><w:t>保留的</w:t></w:r></w:p>',
      '<w:p><w:r><mc:AlternateContent><mc:Choice><w:txbxContent>',
      paragraph('文本框'),
      '</w:txbxContent></mc:Choice><mc:Fallback><w:txbxContent>',
      paragraph('文本框'),
      '</w:txbxContent></mc:Fallback></mc:AlternateContent></w:r></w:p>',
    ].join(''))
    assert.equal(documentXmlToText(xml), '保留的\n\n文本框')
  })

  test('正文命名空间用别的前缀时也能读', () => {
    const xml = documentXml('<x:p><x:r><x:t>其他前缀</x:t></x:r></x:p>', 'x')
    assert.equal(documentXmlToText(xml), '其他前缀')
  })

  test('不是 zip 或缺少正文时说明文件打不开', async () => {
    assert.throws(() => extractDocxText(strToU8('not a zip')), { message: /打不开/ })
    const withoutBody = zipSync({ 'word/styles.xml': strToU8('<w:styles/>') })
    await assert.rejects(readMaterialFile(fileOf('坏的.docx', withoutBody)), { message: /打不开/ })
  })

  test('正文解压后超过 50MB 时拒绝（压缩率极高的文件）', async () => {
    const filler = ' '.repeat(MAX_DOCUMENT_XML_BYTES + 1)
    const bomb = zipSync({ 'word/document.xml': [strToU8(documentXml(`<w:p><w:r><w:t>${filler}</w:t></w:r></w:p>`)), { level: 9 }] })
    assert.ok(bomb.length < 1024 * 1024, '测试文件本身应当很小')
    assert.throws(() => extractDocxText(bomb), { message: DOCUMENT_TOO_LARGE_MESSAGE })
    await assert.rejects(readMaterialFile(fileOf('炸弹.docx', bomb)), { message: DOCUMENT_TOO_LARGE_MESSAGE })
  })

  test('没有文字的文档', async () => {
    await assert.rejects(
      readMaterialFile(fileOf('空白.docx', docxBytes(documentXml('<w:p/>')))),
      { message: '这份 Word 文档里没有文字。' },
    )
  })
})

describe('PDF 文字处理', () => {
  test('pdf.js 的文字项按 hasEOL 和纵坐标拼成行', () => {
    const item = (str, y, hasEOL = false) => ({ str, hasEOL, height: 10, transform: [1, 0, 0, 1, 0, y] })
    const text = pageTextFromItems([
      item('第一章', 700, true),
      item('牛顿', 680),
      { type: 'beginMarkedContent' },
      item('  第一定律  ', 680),
      item('惯性', 660),
      item('', 660, true),
      item('12', 40),
    ])
    assert.equal(text, '第一章\n牛顿 第一定律\n惯性\n12')
  })

  test('部首字符换回对应的汉字，其他字符不动', () => {
    // 康熙部首"⼆⽜⼒"、部首补充"⻚⻔⻓"，以及不该被改动的全角字母和上标
    assert.equal(normalizeCjkRadicals('第\u2F06\u2EDA讲\u2F5C顿 \u2F12学 \u2ED4 \u2ED3'), '第二页讲牛顿 力学 门 长')
    assert.equal(normalizeCjkRadicals('ＡＢ x² ①'), 'ＡＢ x² ①')
    const item = (str, y) => ({ str, hasEOL: false, height: 10, transform: [1, 0, 0, 1, 0, y] })
    assert.equal(pageTextFromItems([item('第\u2F06\u2EDA', 700)]), '第二页')
  })

  test('去掉页码行，但不删偏移对不上的章节号', () => {
    const pages = [
      '封面\n课程讲义',
      '2\n第一节 力\n力是物体间的相互作用。\n- 2 -',
      '第二节 运动\n速度是位移对时间的导数。\n第 3 页 共 4 页',
      '第三节\n加速度是速度的变化率。\nPage 4 of 4',
    ]
    assert.deepEqual(stripPdfBoilerplate(pages), [
      '封面\n课程讲义',
      '第一节 力\n力是物体间的相互作用。',
      '第二节 运动\n速度是位移对时间的导数。',
      '第三节\n加速度是速度的变化率。',
    ])

    // 只有一页出现"2"：可能是章节号，不删。
    const chapter = ['前言\n正文', '2\n第二章 运动学\n正文内容']
    assert.deepEqual(stripPdfBoilerplate(chapter), chapter)
  })

  test('去掉带标题的点线目录；整页只剩目录时丢掉这一页', () => {
    const pages = [
      '目录\n第一章 绪论........1\n第二章 力学……3\n第三章 热学 . . . . 5',
      '第一章 绪论\n本课程介绍基础物理。',
      '正文',
    ]
    assert.deepEqual(stripPdfBoilerplate(pages), [null, '第一章 绪论\n本课程介绍基础物理。', '正文'])
  })

  test('没有目录标题的点线表格保留', () => {
    const pages = ['常用数值\n重力加速度........9\n光速........30\n声速........34']
    assert.deepEqual(stripPdfBoilerplate(pages), pages)
  })

  test('每页一个 section，页码从 1 开始，跳过没有文字的页', () => {
    assert.deepEqual(pdfSectionsFromPages(['第一页的内容', '', '  第三页  ']), [
      { text: '第一页的内容', page_number: 1 },
      { text: '第三页', page_number: 3 },
    ])
  })

  test('整份都没有文字时按扫描件报错', () => {
    assert.throws(() => pdfSectionsFromPages(['', '  ', '\n']), error => (
      error instanceof ImportError && error.message === SCANNED_PDF_MESSAGE
    ))
  })
})
