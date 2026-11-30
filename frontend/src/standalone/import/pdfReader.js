import { GlobalWorkerOptions, getDocument } from 'pdfjs-dist/legacy/build/pdf.min.mjs'
// 用 Vite 的 ?worker&url 打包 pdf.js 的 worker：产物是同源的 .js 文件（不是 .mjs），
// 在 Capacitor 的 https://localhost 下也会按 JavaScript 的类型提供。
import pdfWorkerUrl from 'pdfjs-dist/legacy/build/pdf.worker.min.mjs?worker&url'
import { ImportError } from './importError.js'
import { pageTextFromItems, pdfSectionsFromPages } from './pdfText.js'

/* ═══════════════════════════════════════════════════════════════════
   .pdf：用 pdf.js 逐页取文字（只在导入 PDF 时按需加载）

   用 legacy 构建：安卓系统 WebView 的版本参差不齐，legacy 兼容更旧的内核。
   中文 PDF 常用预定义 CMap 的字体，CMap 文件随应用打包在 /pdfjs/cmaps/。
   ═══════════════════════════════════════════════════════════════════ */

GlobalWorkerOptions.workerSrc = pdfWorkerUrl

function cMapUrl() {
  return new URL(`${import.meta.env.BASE_URL}pdfjs/cmaps/`, window.location.href).href
}

export const MAX_PDF_PAGES = 2000

function readableError(error) {
  if (error instanceof ImportError) return error
  if (error?.name === 'PasswordException') {
    return new ImportError('这份 PDF 设置了打开密码，请先去掉密码再导入。')
  }
  return new ImportError('这份 PDF 打不开，可能已损坏。')
}

/**
 * 读取 PDF 的字节，返回每页一个 section（带页码）。扫描件没有文字层时报错。
 * onProgress({ page, total }) 在读每一页之前调用；signal 中止时销毁加载任务，
 * 停止读取并抛出 AbortError。
 */
export async function readPdfSections(bytes, { signal, onProgress } = {}) {
  const task = getDocument({
    data: bytes,
    cMapUrl: cMapUrl(),
    cMapPacked: true,
    verbosity: 0,
  })
  const stop = () => { task.destroy().catch(() => {}) }
  signal?.addEventListener('abort', stop, { once: true })
  const throwIfAborted = () => {
    if (signal?.aborted) throw new DOMException('已停止读取', 'AbortError')
  }
  try {
    throwIfAborted()
    const pdf = await task.promise
    if (pdf.numPages > MAX_PDF_PAGES) {
      throw new ImportError(`这份 PDF 有 ${pdf.numPages} 页，超过了 ${MAX_PDF_PAGES} 页的上限，请拆成几份再导入。`)
    }
    const pageTexts = []
    for (let pageNumber = 1; pageNumber <= pdf.numPages; pageNumber += 1) {
      throwIfAborted()
      onProgress?.({ page: pageNumber, total: pdf.numPages })
      const page = await pdf.getPage(pageNumber)
      const content = await page.getTextContent()
      pageTexts.push(pageTextFromItems(content.items))
      page.cleanup()
    }
    throwIfAborted()
    return pdfSectionsFromPages(pageTexts)
  } catch (error) {
    if (signal?.aborted) throw new DOMException('已停止读取', 'AbortError')
    if (error instanceof RangeError) throw error
    throw readableError(error)
  } finally {
    signal?.removeEventListener('abort', stop)
    // 销毁加载任务会一并释放文档和它用的 worker。
    await task.destroy().catch(() => {})
  }
}
