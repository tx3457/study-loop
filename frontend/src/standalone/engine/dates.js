// 日期一律用 "YYYY-MM-DD" 字符串表示，按字符串比较先后，按 UTC 日历做加减，不受时区影响。
// 加减的结果限定在 1000-01-01 到 9999-12-31 之间（超出的取边界），任何输入都不会抛 RangeError。

const ISO_DATE = /^(\d{4})-(\d{2})-(\d{2})$/
const DAY_MS = 86400000

function utcMs(year, month, day) {
  // Date.UTC 会把 0–99 年当成 1900–1999 年，setUTCFullYear 不会。
  const date = new Date(0)
  date.setUTCFullYear(year, month - 1, day)
  return date.getTime()
}

/** 解析成"从 1970-01-01 起的第几天"；格式不对或日期不存在（如 2 月 30 日）返回 null。 */
export function dayNumber(value) {
  if (typeof value !== 'string') return null
  const match = ISO_DATE.exec(value)
  if (!match) return null
  const [year, month, day] = [Number(match[1]), Number(match[2]), Number(match[3])]
  const ms = utcMs(year, month, day)
  const parsed = new Date(ms)
  if (
    parsed.getUTCFullYear() !== year
    || parsed.getUTCMonth() !== month - 1
    || parsed.getUTCDate() !== day
  ) {
    return null
  }
  return Math.round(ms / DAY_MS)
}

export function isIsoDate(value) {
  return dayNumber(value) !== null
}

const MIN_DAY = dayNumber('1000-01-01')
const MAX_DAY = dayNumber('9999-12-31')

export function fromDayNumber(number) {
  const day = Number.isFinite(number) ? Math.min(MAX_DAY, Math.max(MIN_DAY, Math.round(number))) : MAX_DAY
  const date = new Date(day * DAY_MS)
  const year = String(date.getUTCFullYear()).padStart(4, '0')
  const month = String(date.getUTCMonth() + 1).padStart(2, '0')
  const dayOfMonth = String(date.getUTCDate()).padStart(2, '0')
  return `${year}-${month}-${dayOfMonth}`
}

/** 加减天数；isoDate 不是合法日期时返回 null。 */
export function addDays(isoDate, days) {
  const base = dayNumber(isoDate)
  if (base === null || !Number.isFinite(days)) return null
  return fromDayNumber(base + days)
}

/** a 比 b 晚几天（a、b 都必须是合法日期）。 */
export function daysBetween(a, b) {
  return dayNumber(a) - dayNumber(b)
}

/** 设备本地时区的"今天"。 */
export function localDateString(date) {
  const year = String(date.getFullYear()).padStart(4, '0')
  const month = String(date.getMonth() + 1).padStart(2, '0')
  const day = String(date.getDate()).padStart(2, '0')
  return `${year}-${month}-${day}`
}

/**
 * 学习者的"今天"，与 services/practice.py 的 resolve_today 规则相同：
 * 调用方报上来的日期最多比设备时钟早 allowPastDays 天、晚一天，否则以设备时钟为准。
 * 作答允许更早的日期：离线时答的题可能隔几天才送达，应该算在作答的那一天。
 */
export function resolveToday(localDate, reference, allowPastDays = 1) {
  if (!localDate) return reference
  const claimed = dayNumber(localDate)
  if (claimed === null) return reference
  const offset = claimed - dayNumber(reference)
  if (offset > 1 || offset < -Math.max(1, allowPastDays)) return reference
  return fromDayNumber(claimed)
}
