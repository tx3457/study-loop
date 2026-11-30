// SM-2 间隔重复，移植自 services/srs.py 的 sm2_update。

import { DEFAULT_EF, MAX_INTERVAL_DAYS, MIN_EF } from './constants.js'

/** Python 的 round()：恰好在 .5 上时取偶数。 */
function roundHalfEven(value) {
  const floor = Math.floor(value)
  const diff = value - floor
  if (diff > 0.5) return floor + 1
  if (diff < 0.5) return floor
  return floor % 2 === 0 ? floor : floor + 1
}

/**
 * 根据复习质量 quality(0-5) 更新 {n, ef, interval}。纯函数。
 * quality<3（没答上来）→ 次数清零、间隔回到 1 天；
 * quality>=3（答上来了）→ 间隔按 1 → 6 → interval*ef 推进（最长 MAX_INTERVAL_DAYS 天），难度因子同步微调。
 */
export function sm2Update(state, quality) {
  let ef = typeof state.ef === 'number' && Number.isFinite(state.ef) ? state.ef : DEFAULT_EF
  let n = Number.isInteger(state.n) ? state.n : 0
  let interval = Number.isFinite(state.interval) ? state.interval : 0
  const q = Math.max(0, Math.min(5, Math.trunc(quality)))

  if (q < 3) {
    n = 0
    interval = 1
  } else {
    if (n === 0) interval = 1
    else if (n === 1) interval = 6
    // 间隔封顶 100 年：日期加减不会越界，导入的备份里再离谱的数也算得动。
    else interval = Math.min(MAX_INTERVAL_DAYS, Math.max(1, roundHalfEven(interval * ef)))
    n += 1
  }
  ef = ef + (0.1 - (5 - q) * (0.08 + (5 - q) * 0.02))
  ef = Math.max(MIN_EF, Math.round(ef * 1000) / 1000)
  return { n, ef, interval }
}
