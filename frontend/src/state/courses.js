export const COURSES_STORAGE_KEY = 'study-loop.courses.v1'
export const COURSES_CHANGED_EVENT = 'study-loop:courses-changed'
const STORAGE_KEY = COURSES_STORAGE_KEY
const EVENT = COURSES_CHANGED_EVENT

function store() {
  try { return globalThis.localStorage || null } catch { return null }
}

function text(value, limit = 200) {
  return typeof value === 'string' ? value.trim().slice(0, limit) : ''
}

function cleanCourse(course) {
  if (!course || typeof course !== 'object') return null
  const name = text(course.name, 80)
  if (!name) return null
  const documentIds = Array.isArray(course.documentIds)
    ? [...new Set(course.documentIds.map(value => text(value, 512)).filter(Boolean))]
    : []
  return {
    id: text(course.id, 100),
    name,
    goal: text(course.goal, 500),
    documentIds,
  }
}

export function readCoursesState() {
  const storage = store()
  if (!storage) return { courses: [], storageAvailable: false, corrupted: false, message: '当前浏览器禁止本地存储，课程分组无法保存。' }
  try {
    const raw = storage.getItem(STORAGE_KEY)
    if (!raw) return { courses: [], storageAvailable: true, corrupted: false, message: '' }
    const parsed = JSON.parse(raw)
    const source = Array.isArray(parsed) ? parsed : parsed?.courses
    if (!Array.isArray(source)) throw new Error('invalid')
    const courses = source.map((item, index) => {
      const course = cleanCourse(item, index)
      return course ? { ...course, id: course.id || `recovered-${index}` } : null
    }).filter(Boolean)
    const unique = courses.filter((course, index) => courses.findIndex(item => item.id === course.id) === index)
    const corrupted = courses.length !== source.length || unique.length !== courses.length
    return {
      courses: unique,
      storageAvailable: true,
      corrupted,
      message: corrupted ? '部分异常课程分组未显示；为避免覆盖原数据，当前不会保存修改。' : '',
    }
  } catch {
    return { courses: [], storageAvailable: true, corrupted: true, message: '本机课程分组数据无法读取；为避免丢失，当前不会覆盖原数据。' }
  }
}

export function saveCourse(input) {
  const state = readCoursesState()
  if (!state.storageAvailable) throw new Error(state.message)
  if (state.corrupted) throw new Error(state.message)
  const course = cleanCourse(input, state.courses.length)
  if (!course) throw new Error('请填写课程名称。')
  if (!course.id) course.id = globalThis.crypto?.randomUUID?.() || `${Date.now()}`
  const exists = state.courses.some(item => item.id === course.id)
  write(exists ? state.courses.map(item => item.id === course.id ? course : item) : [course, ...state.courses])
  return course
}

export function removeCourse(id) {
  const state = readCoursesState()
  if (!state.storageAvailable) throw new Error(state.message)
  if (state.corrupted) throw new Error(state.message)
  write(state.courses.filter(course => course.id !== id))
}

function write(courses) {
  try {
    store().setItem(STORAGE_KEY, JSON.stringify(courses))
    globalThis.dispatchEvent?.(new Event(EVENT))
  } catch { throw new Error('课程分组保存失败，请检查浏览器存储空间。') }
}

export function subscribeCourses(listener) {
  const handler = event => { if (!event.key || event.key === STORAGE_KEY) listener() }
  globalThis.addEventListener?.('storage', handler)
  globalThis.addEventListener?.(EVENT, listener)
  return () => {
    globalThis.removeEventListener?.('storage', handler)
    globalThis.removeEventListener?.(EVENT, listener)
  }
}
