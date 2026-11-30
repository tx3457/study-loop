// 模型服务与每日目标的设置。

import { DEFAULT_SETTINGS } from './constants.js'
import { invalid } from './errors.js'
import { isPlainObject } from './util.js'

const BASE_URL_MESSAGE = '接口地址必须是以 https:// 开头的地址'
export const API_KEY_FORMAT_MESSAGE = 'API Key 里有空格或看不见的字符，请重新复制粘贴'
// API Key 只能是可见的 ASCII 字符。空格、换行、全角字符、零宽字符都是复制粘贴带进来的，
// 发请求时还会让 fetch 直接报错（请求头只能是 ASCII）。
export const API_KEY_INVALID_CHAR = /[^\x21-\x7e]/
const MODEL_MESSAGE = '模型名称不能为空'
const DAILY_GOAL_MESSAGE = '每日目标必须是 1 到 200 之间的整数'

function isValidDailyGoal(value) {
  return Number.isInteger(value) && value >= 1 && value <= 200
}

/** 存储里的设置补齐默认值；类型不对的字段用默认值。 */
export function readSettings(stored) {
  const settings = { ...DEFAULT_SETTINGS }
  if (!isPlainObject(stored)) return settings
  if (typeof stored.base_url === 'string' && stored.base_url) settings.base_url = stored.base_url
  if (typeof stored.model === 'string' && stored.model) settings.model = stored.model
  if (typeof stored.api_key === 'string') settings.api_key = stored.api_key
  if (isValidDailyGoal(stored.daily_goal)) settings.daily_goal = stored.daily_goal
  return settings
}

function requireString(value, message) {
  if (typeof value !== 'string') throw invalid(message)
  return value.trim()
}

/** 校验要修改的字段，返回整理后的部分设置；不认识的字段忽略。 */
export function validateSettingsPatch(patch) {
  if (!isPlainObject(patch)) throw invalid('设置的格式不对')
  const result = {}

  if (patch.base_url !== undefined) {
    const value = requireString(patch.base_url, BASE_URL_MESSAGE).replace(/\/+$/, '')
    let url
    try {
      url = new URL(value)
    } catch {
      throw invalid(BASE_URL_MESSAGE)
    }
    // 只允许 https：API Key 放在请求头里，明文 http 会把它暴露在网络上。地址里也不能带用户名和密码。
    if (
      url.protocol !== 'https:'
      || !url.hostname
      || url.username
      || url.password
      || url.search
      || url.hash
    ) {
      throw invalid(BASE_URL_MESSAGE)
    }
    result.base_url = value
  }

  if (patch.model !== undefined) {
    const value = requireString(patch.model, MODEL_MESSAGE)
    if (!value) throw invalid(MODEL_MESSAGE)
    result.model = value
  }

  if (patch.api_key !== undefined) {
    const value = requireString(patch.api_key, 'API Key 必须是文字')
    if (API_KEY_INVALID_CHAR.test(value)) throw invalid(API_KEY_FORMAT_MESSAGE)
    result.api_key = value
  }

  if (patch.daily_goal !== undefined) {
    const raw = patch.daily_goal
    const value = typeof raw === 'string' && raw.trim() !== '' ? Number(raw.trim()) : raw
    if (!isValidDailyGoal(value)) throw invalid(DAILY_GOAL_MESSAGE)
    result.daily_goal = value
  }

  return result
}
