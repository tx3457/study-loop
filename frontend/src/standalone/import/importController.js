import { messageOf, sentence } from '../messages.js'
import { isAbortError } from './index.js'

/* ═══════════════════════════════════════════════════════════════════
   一次导入的全过程：读文件 → 存进引擎 → 开始生成题卡

   状态放在组件之外：导入进行中离开材料页再回来，看到的还是这一次，
   也不能再发起第二次。离开材料页时只停下"读文件"这一步（大 PDF 可能要读很久），
   已经在保存的会做完。

   是否同名由引擎判断：先不带 replace 保存，引擎回 409 material_exists 时
   进入 confirm，等用户确认后再带 replace: true 保存一次。

   phase：idle | reading | saving | confirm
   ═══════════════════════════════════════════════════════════════════ */

const IDLE = Object.freeze({
  phase: 'idle',
  fileName: null,
  progress: null, // { page, total }，只有读 PDF 时有
  existing: null, // phase 为 confirm 时：引擎给的同名材料信息
  notice: null, // { tone: success | info | error, text }
  revision: 0, // 每存进一份材料加一，材料页据此重新读取列表
})

function normalizeExisting(existing, name) {
  const value = existing && typeof existing === 'object' ? existing : {}
  const count = key => (Number.isFinite(value[key]) && value[key] > 0 ? Math.floor(value[key]) : 0)
  return {
    document_id: typeof value.document_id === 'string' && value.document_id ? value.document_id : name,
    chunk_count: count('chunk_count'),
    char_count: count('char_count'),
    added_at: typeof value.added_at === 'string' ? value.added_at : null,
    has_progress: value.has_progress === true,
  }
}

/**
 * engine：本地引擎；readFile(file, { signal, onProgress })：把文件读成 { name, sections }；
 * localDate()：今天的日期；onMaterialsChanged()：材料增加或被替换后调用（作废预取的题）。
 */
export function createImportController({ engine, readFile, localDate, onMaterialsChanged = () => {} }) {
  let state = IDLE
  let reading = null // 读文件这一步的 AbortController
  let pending = null // 等用户确认替换的 { name, sections }
  const listeners = new Set()

  function set(patch) {
    state = { ...state, ...patch }
    for (const listener of [...listeners]) listener()
  }

  function finish(notice, { changed = false } = {}) {
    reading = null
    pending = null
    set({
      phase: 'idle',
      fileName: null,
      progress: null,
      existing: null,
      notice,
      revision: state.revision + (changed ? 1 : 0),
    })
  }

  async function save(material, replace) {
    set({ phase: 'saving', progress: null, existing: null })
    let added
    try {
      added = await engine.addMaterial({ name: material.name, sections: material.sections, replace })
    } catch (error) {
      if (!replace && error?.status === 409 && error?.code === 'material_exists') {
        pending = material
        set({ phase: 'confirm', existing: normalizeExisting(error.existing, material.name) })
        return
      }
      finish({
        tone: 'error',
        text: `没有导入「${material.name}」：${sentence(messageOf(error, '保存材料时出错，请重试'))}`,
      })
      return
    }

    onMaterialsChanged()
    const summary = `已导入「${added.document_id}」，共 ${added.chunk_count} 个片段。`
    let notice
    try {
      await engine.buildDeck({ documentId: added.document_id, localDate: localDate() })
      const settings = await engine.getSettings()
      notice = String(settings?.api_key ?? '').trim()
        ? { tone: 'success', text: `${summary}题卡正在生成，出好的题会出现在今日页。` }
        : { tone: 'info', text: `${summary}还没有填写 API Key，题卡暂时生成不了；填好后点这份材料的"重试生成"。` }
    } catch (error) {
      notice = { tone: 'info', text: `${summary}题卡还没有开始生成：${sentence(messageOf(error, '请稍后重试'))}` }
    }
    finish(notice, { changed: true })
  }

  /** 开始导入一个文件。已经有一次导入没结束时不做任何事，返回 false。 */
  async function start(file) {
    if (state.phase !== 'idle') return false
    const controller = new AbortController()
    reading = controller
    const fileName = String(file?.name ?? '').trim() || '未命名文件'
    set({ phase: 'reading', fileName, progress: null, existing: null, notice: null })

    let material
    try {
      material = await readFile(file, {
        signal: controller.signal,
        onProgress: progress => {
          if (reading === controller) set({ progress })
        },
      })
    } catch (error) {
      // 停止读取时 cancel() 已经更新了状态。
      if (controller.signal.aborted || isAbortError(error)) return true
      finish({
        tone: 'error',
        text: `没有导入「${fileName}」：${sentence(messageOf(error, '读取文件时出错，请重试'))}`,
      })
      return true
    }
    if (controller.signal.aborted) return true
    reading = null
    await save(material, false)
    return true
  }

  /** 用户确认替换同名材料。 */
  function confirmReplace() {
    if (state.phase !== 'confirm' || !pending) return false
    const material = pending
    pending = null
    save(material, true)
    return true
  }

  /** 停止读文件，或放弃等待确认的替换。正在保存时不能取消，返回 false。 */
  function cancel() {
    if (state.phase === 'reading' && reading) {
      const name = state.fileName
      reading.abort()
      reading = null
      set({ phase: 'idle', fileName: null, progress: null, notice: { tone: 'info', text: `已停止读取「${name}」，没有导入。` } })
      return true
    }
    if (state.phase === 'confirm') {
      const name = pending?.name ?? state.fileName
      pending = null
      set({
        phase: 'idle',
        fileName: null,
        existing: null,
        notice: { tone: 'info', text: `没有导入「${name}」，原来的材料保持不变。` },
      })
      return true
    }
    return false
  }

  function dismissNotice() {
    if (state.notice) set({ notice: null })
  }

  return {
    getState: () => state,
    subscribe(listener) {
      listeners.add(listener)
      return () => listeners.delete(listener)
    },
    start,
    confirmReplace,
    cancel,
    dismissNotice,
  }
}
