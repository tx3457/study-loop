// 引擎内部的小工具。长度一律按字符（码点）算，与 Python 的 len() 一致，emoji 不会被切成两半。

export function charLength(text) {
  let count = 0
  for (const _ of text) count += 1
  return count
}

export function sliceChars(text, limit) {
  if (text.length <= limit) return text
  return Array.from(text).slice(0, limit).join('')
}

export function isPlainObject(value) {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

/** 与 Python 的 int(value or 0) 相同：取不到数就当 0。 */
export function toInt(value) {
  const number = Number(value)
  return Number.isFinite(number) ? Math.trunc(number) : 0
}

export function isNonNegativeInteger(value) {
  return Number.isInteger(value) && value >= 0
}
