import {
  NOTES_CHANGED_EVENT,
  NOTES_STORAGE_KEY,
} from './notes.js'
import {
  COURSES_CHANGED_EVENT,
  COURSES_STORAGE_KEY,
} from './courses.js'

const VERSION = 1
const MAX_BACKUP_BYTES = Math.floor(3.5 * 1024 * 1024)
const MAX_NOTES = 5000
const MAX_COURSES = 200
const MAX_DOCUMENTS_PER_COURSE = 500
const ISO_DATETIME_RE = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.\d{1,9})?(?:Z|[+-](\d{2}):(\d{2}))$/

export class LearningBackupError extends Error {
  constructor(code, message, cause) {
    super(message, cause ? { cause } : undefined)
    this.name = 'LearningBackupError'
    this.code = code
  }
}

function isPlainObject(value) {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) return false
  const prototype = Object.getPrototypeOf(value)
  return prototype === Object.prototype || prototype === null
}

function exactKeys(value, allowed, label) {
  const unsupported = Object.keys(value).filter(key => !allowed.includes(key))
  if (unsupported.length) throw new LearningBackupError('INVALID_BACKUP', `${label}包含不支持的字段：${unsupported.join('、')}`)
}

function requiredString(value, label, maxLength) {
  if (typeof value !== 'string' || !value.trim() || value !== value.trim() || value.length > maxLength) {
    throw new LearningBackupError('INVALID_BACKUP', `${label}必须是 1-${maxLength} 个字符的字符串`)
  }
  return value
}

function optionalId(value, label, maxLength) {
  if (value === null || value === undefined) return null
  return requiredString(value, label, maxLength)
}

function isoDate(value, label) {
  if (typeof value !== 'string' || value.length > 64) {
    throw new LearningBackupError('INVALID_BACKUP', `${label}必须是有效 ISO 日期`)
  }
  const match = ISO_DATETIME_RE.exec(value)
  if (!match) throw new LearningBackupError('INVALID_BACKUP', `${label}必须是有效 ISO 日期`)
  const [year, month, day, hour, minute, second] = match.slice(1, 7).map(Number)
  const offsetHour = match[7] === undefined ? 0 : Number(match[7])
  const offsetMinute = match[8] === undefined ? 0 : Number(match[8])
  const calendar = new Date(0)
  calendar.setUTCFullYear(year, month - 1, day)
  if (
    year < 1 || month < 1 || month > 12 || day < 1 || day > 31
    || hour > 23 || minute > 59 || second > 59
    || offsetHour > 23 || offsetMinute > 59
    || calendar.getUTCFullYear() !== year
    || calendar.getUTCMonth() !== month - 1
    || calendar.getUTCDate() !== day
    || Number.isNaN(Date.parse(value))
  ) {
    throw new LearningBackupError('INVALID_BACKUP', `${label}包含无效日期或时区`)
  }
  return value
}

function validateNote(value, index, ids) {
  const label = `第 ${index + 1} 条笔记`
  if (!isPlainObject(value)) throw new LearningBackupError('INVALID_BACKUP', `${label}格式无效`)
  exactKeys(value, ['id', 'text', 'documentId', 'conversationId', 'confirmed', 'createdAt', 'updatedAt'], label)
  const id = requiredString(value.id, `${label} id`, 128)
  if (ids.has(id)) throw new LearningBackupError('INVALID_BACKUP', `笔记 id 重复：${id}`)
  ids.add(id)
  if (value.confirmed !== true) throw new LearningBackupError('INVALID_BACKUP', `${label} confirmed 必须为 true`)
  return {
    id,
    text: requiredString(value.text, `${label} text`, MAX_BACKUP_BYTES),
    documentId: optionalId(value.documentId, `${label} documentId`, 512),
    conversationId: optionalId(value.conversationId, `${label} conversationId`, 128),
    confirmed: true,
    createdAt: isoDate(value.createdAt, `${label} createdAt`),
    updatedAt: isoDate(value.updatedAt, `${label} updatedAt`),
  }
}

function validateCourse(value, index, ids) {
  const label = `第 ${index + 1} 个课程`
  if (!isPlainObject(value)) throw new LearningBackupError('INVALID_BACKUP', `${label}格式无效`)
  exactKeys(value, ['id', 'name', 'goal', 'documentIds'], label)
  const id = requiredString(value.id, `${label} id`, 100)
  if (ids.has(id)) throw new LearningBackupError('INVALID_BACKUP', `课程 id 重复：${id}`)
  ids.add(id)
  if (typeof value.goal !== 'string' || value.goal !== value.goal.trim() || value.goal.length > 500) {
    throw new LearningBackupError('INVALID_BACKUP', `${label} goal 必须是不超过 500 个字符的字符串`)
  }
  if (!Array.isArray(value.documentIds) || value.documentIds.length > MAX_DOCUMENTS_PER_COURSE) {
    throw new LearningBackupError('INVALID_BACKUP', `${label} documentIds 格式或数量无效`)
  }
  const documentIds = value.documentIds.map((documentId, documentIndex) => (
    requiredString(documentId, `${label}第 ${documentIndex + 1} 个 documentId`, 512)
  ))
  if (new Set(documentIds).size !== documentIds.length) {
    throw new LearningBackupError('INVALID_BACKUP', `${label}包含重复的 documentId`)
  }
  return {
    id,
    name: requiredString(value.name, `${label} name`, 80),
    goal: value.goal,
    documentIds,
  }
}

function encodedSize(value) {
  return new TextEncoder().encode(JSON.stringify(value)).byteLength
}

export function validateBackup(value) {
  if (!isPlainObject(value)) throw new LearningBackupError('INVALID_BACKUP', '备份数据必须是普通对象')
  exactKeys(value, ['version', 'notes', 'courses'], '备份数据')
  if (value.version !== VERSION) throw new LearningBackupError('INVALID_BACKUP', '仅支持备份版本 1')
  if (!Array.isArray(value.notes) || value.notes.length > MAX_NOTES) {
    throw new LearningBackupError('INVALID_BACKUP', `notes 必须是最多 ${MAX_NOTES} 项的数组`)
  }
  if (!Array.isArray(value.courses) || value.courses.length > MAX_COURSES) {
    throw new LearningBackupError('INVALID_BACKUP', `courses 必须是最多 ${MAX_COURSES} 项的数组`)
  }
  const noteIds = new Set()
  const courseIds = new Set()
  const normalized = {
    version: VERSION,
    notes: value.notes.map((item, index) => validateNote(item, index, noteIds)),
    courses: value.courses.map((item, index) => validateCourse(item, index, courseIds)),
  }
  if (encodedSize(normalized) > MAX_BACKUP_BYTES) {
    throw new LearningBackupError('BACKUP_TOO_LARGE', '学习备份超过 3.5 MiB 上限')
  }
  return normalized
}

function readCollection(store, key, wrapperKey) {
  let raw
  try {
    raw = store.getItem(key)
  } catch (error) {
    throw new LearningBackupError('STORAGE_UNAVAILABLE', '无法读取本机学习数据，请检查浏览器存储权限。', error)
  }
  if (!raw) return []
  try {
    const parsed = JSON.parse(raw)
    const source = Array.isArray(parsed) ? parsed : parsed?.[wrapperKey]
    if (!Array.isArray(source)) throw new Error('invalid collection')
    return source
  } catch (error) {
    throw new LearningBackupError(
      'CORRUPTED_LOCAL_DATA',
      '本机笔记或课程数据已损坏；为避免覆盖原数据，未执行备份操作。',
      error,
    )
  }
}

function usableStore(provided) {
  if (provided) return provided
  try {
    if (globalThis.localStorage) return globalThis.localStorage
  } catch {
    // Report the same stable error below.
  }
  throw new LearningBackupError('STORAGE_UNAVAILABLE', '当前浏览器禁止本地存储，无法备份或恢复。')
}

export function buildLocalBackup(providedStore = null) {
  const store = usableStore(providedStore)
  const notes = readCollection(store, NOTES_STORAGE_KEY, 'notes')
  const courses = readCollection(store, COURSES_STORAGE_KEY, 'courses')
  try {
    return validateBackup({ version: VERSION, notes, courses })
  } catch (error) {
    if (error instanceof LearningBackupError && error.code === 'INVALID_BACKUP') {
      throw new LearningBackupError(
        'CORRUPTED_LOCAL_DATA',
        `本机笔记或课程数据异常；为避免覆盖原数据，未执行备份操作。${error.message}`,
        error,
      )
    }
    throw error
  }
}

export function serializeBackup(value) {
  return `${JSON.stringify(validateBackup(value), null, 2)}\n`
}

function restoreValue(store, key, value) {
  if (value === null) store.removeItem(key)
  else store.setItem(key, value)
}

function notifyLocalChange() {
  for (const eventName of [NOTES_CHANGED_EVENT, COURSES_CHANGED_EVENT]) {
    try { globalThis.dispatchEvent?.(new Event(eventName)) } catch { /* no DOM in unit tests */ }
  }
}

export function mergeBackupIntoStorage(value, providedStore = null) {
  const store = usableStore(providedStore)
  const incoming = validateBackup(value)
  const local = buildLocalBackup(store)
  const noteIds = new Set(local.notes.map(item => item.id))
  const courseIds = new Set(local.courses.map(item => item.id))
  const addedNotes = incoming.notes.filter(item => !noteIds.has(item.id))
  const addedCourses = incoming.courses.filter(item => !courseIds.has(item.id))
  const mergedNotes = [...addedNotes, ...local.notes]
  const mergedCourses = [...addedCourses, ...local.courses]
  // A successful merge must remain exportable under the same v1 limits.
  validateBackup({ version: VERSION, notes: mergedNotes, courses: mergedCourses })
  const beforeNotes = store.getItem(NOTES_STORAGE_KEY)
  let notesWritten = false
  try {
    store.setItem(NOTES_STORAGE_KEY, JSON.stringify(mergedNotes))
    notesWritten = true
    store.setItem(COURSES_STORAGE_KEY, JSON.stringify(mergedCourses))
  } catch (error) {
    let rollbackFailed = false
    if (notesWritten) {
      try { restoreValue(store, NOTES_STORAGE_KEY, beforeNotes) } catch { rollbackFailed = true }
    }
    throw new LearningBackupError(
      'STORAGE_WRITE_FAILED',
      rollbackFailed
        ? '本机存储写入失败，且浏览器阻止完整回滚；请勿刷新并立即导出现有数据。'
        : '本机存储写入失败，已回滚本次导入，原数据保持不变。',
      error,
    )
  }
  notifyLocalChange()
  return {
    notes: { added: addedNotes.length, skipped: incoming.notes.length - addedNotes.length },
    courses: { added: addedCourses.length, skipped: incoming.courses.length - addedCourses.length },
  }
}
