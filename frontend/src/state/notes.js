export const NOTES_STORAGE_KEY = 'study_notebook_confirmed_notes_v1'
const BACKUP_KEY = 'study_notebook_corrupted_backup_v1'
export const NOTES_CHANGED_EVENT = 'study-loop:notes-changed'
const STORAGE_KEY = NOTES_STORAGE_KEY
const EVENT = NOTES_CHANGED_EVENT
const SOFT_LIMIT = 3.5 * 1024 * 1024

export class NoteStorageError extends Error {
  constructor(code, message, cause) {
    super(message, cause ? { cause } : undefined)
    this.name = 'NoteStorageError'
    this.code = code
  }
}

function storage() {
  try { return globalThis.localStorage || null } catch { return null }
}

function quotaError(error) {
  return error?.name === 'QuotaExceededError'
    || error?.name === 'NS_ERROR_DOM_QUOTA_REACHED'
    || error?.code === 22
    || error?.code === 1014
}

function cleanId(value) {
  return value == null ? null : String(value).trim() || null
}

function cleanNote(note, index) {
  if (!note || typeof note !== 'object' || note.confirmed === false || typeof note.text !== 'string' || !note.text.trim()) return null
  const createdAt = Number.isNaN(Date.parse(note.createdAt)) ? new Date().toISOString() : note.createdAt
  return {
    id: cleanId(note.id) || `recovered-${index}-${createdAt}`,
    text: note.text.trim(),
    documentId: cleanId(note.documentId),
    conversationId: cleanId(note.conversationId),
    confirmed: true,
    createdAt,
    updatedAt: Number.isNaN(Date.parse(note.updatedAt)) ? createdAt : note.updatedAt,
  }
}

function backup(store, raw) {
  if (!raw) return false
  try {
    if (!store.getItem(BACKUP_KEY)) store.setItem(BACKUP_KEY, raw)
    return store.getItem(BACKUP_KEY) === raw
  } catch { return false }
}

export function readNotesState() {
  const store = storage()
  const unavailable = message => ({ notes: [], storageAvailable: false, corrupted: false, message })
  if (!store) return unavailable('当前浏览器禁止本地存储，笔记不会被保存。')
  let raw
  try { raw = store.getItem(STORAGE_KEY) } catch { return unavailable('无法读取本地笔记，请检查浏览器存储权限。') }
  if (!raw) return { notes: [], storageAvailable: true, corrupted: false, message: '' }
  let parsed
  try { parsed = JSON.parse(raw) } catch {
    const backedUp = backup(store, raw)
    return { notes: [], storageAvailable: true, corrupted: true, backedUp, message: '笔记数据已损坏，原始内容已尽可能备份，未覆盖异常数据。' }
  }
  const source = Array.isArray(parsed) ? parsed : parsed?.notes
  if (!Array.isArray(source)) {
    const backedUp = backup(store, raw)
    return { notes: [], storageAvailable: true, corrupted: true, backedUp, message: '笔记存储结构异常，原始内容已尽可能备份。' }
  }
  const notes = source.map(cleanNote).filter(Boolean)
  const corrupted = notes.length !== source.length || new Set(notes.map(note => note.id)).size !== notes.length
  const backedUp = corrupted && backup(store, raw)
  const unique = notes.filter((note, index) => notes.findIndex(item => item.id === note.id) === index)
  return {
    notes: unique, backedUp,
    storageAvailable: true,
    corrupted,
    message: corrupted ? '部分笔记异常，仅显示可恢复内容。' : '',
  }
}

function writableNotes() {
  const state = readNotesState()
  if (!state.storageAvailable) throw new NoteStorageError('STORAGE_UNAVAILABLE', state.message)
  if (state.corrupted && !state.backedUp) {
    throw new NoteStorageError('CORRUPTED', '无法安全备份异常数据，未写入笔记。')
  }
  return state.notes
}

function write(notes) {
  const store = storage()
  if (!store) throw new NoteStorageError('STORAGE_UNAVAILABLE', '当前浏览器禁止本地存储，草稿仍保留在页面中。')
  try { store.setItem(STORAGE_KEY, JSON.stringify(notes)) } catch (error) {
    if (quotaError(error)) throw new NoteStorageError('QUOTA_EXCEEDED', '本地存储空间已满，草稿仍保留；请先导出或删除旧笔记。', error)
    throw new NoteStorageError('STORAGE_UNAVAILABLE', '本地存储写入失败，草稿仍保留在页面中。', error)
  }
  globalThis.dispatchEvent?.(new Event(EVENT))
}

export function saveNote({ text, documentId = null, conversationId = null } = {}) {
  if (typeof text !== 'string' || !text.trim()) throw new NoteStorageError('INVALID_NOTE', '笔记内容不能为空。')
  const notes = writableNotes()
  const now = new Date().toISOString()
  const note = {
    id: globalThis.crypto?.randomUUID?.() || `${Date.now()}-${Math.random().toString(36).slice(2)}`,
    text: text.trim(), documentId: cleanId(documentId), conversationId: cleanId(conversationId),
    confirmed: true, createdAt: now, updatedAt: now,
  }
  write([note, ...notes])
  return note
}

export function updateNote(id, text) {
  if (!text?.trim()) throw new NoteStorageError('INVALID_NOTE', '笔记内容不能为空。')
  const notes = writableNotes()
  const index = notes.findIndex(note => note.id === id)
  if (index < 0) throw new NoteStorageError('NOT_FOUND', '未找到这条笔记。')
  notes[index] = { ...notes[index], text: text.trim(), updatedAt: new Date().toISOString() }
  write(notes)
  return notes[index]
}

export function deleteNote(id) {
  const previous = writableNotes()
  const notes = previous.filter(note => note.id !== id)
  if (notes.length === previous.length) throw new NoteStorageError('NOT_FOUND', '未找到这条笔记。')
  write(notes)
}

export function storageUsage() {
  try {
    const bytes = ((storage()?.getItem(STORAGE_KEY) || '').length + (storage()?.getItem(BACKUP_KEY) || '').length) * 2
    return { label: bytes < 1024 ? `${bytes} B` : `${(bytes / 1024).toFixed(1)} KB`, nearLimit: bytes >= SOFT_LIMIT }
  } catch { return { label: '未知', nearLimit: false } }
}

export function notesAsMarkdown(notes) {
  const lines = ['# 个人学习笔记', '', `导出时间：${new Date().toLocaleString('zh-CN')}`, '']
  notes.forEach((note, index) => lines.push(
    `## ${index + 1}. ${note.documentId || '未关联材料'}`, '',
    `记录时间：${new Date(note.createdAt).toLocaleString('zh-CN')}`, '', note.text, '',
  ))
  return lines.join('\n')
}

export function subscribeNotes(listener) {
  const handler = event => { if (!event.key || event.key === STORAGE_KEY) listener() }
  globalThis.addEventListener?.('storage', handler)
  globalThis.addEventListener?.(EVENT, listener)
  return () => {
    globalThis.removeEventListener?.('storage', handler)
    globalThis.removeEventListener?.(EVENT, listener)
  }
}
