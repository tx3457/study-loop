// 引擎对外抛出的错误。status 的取值与服务端接口的 HTTP 状态码一致，
// 前端的重发队列靠它判断保留还是丢弃：404 材料或题卡不存在、409 同名材料已存在、
// 422 参数不对、500 引擎内部出错、503 存储写入失败。code 是更细的原因，
// 其余字段（例如 409 时的 existing）直接挂在错误对象上。

export const INTERNAL_ERROR_MESSAGE = '处理时出错了，请重试；如果一直出错，可以导出备份后联系开发者'

export class EngineError extends Error {
  constructor(message, status, { code = null, cause, ...details } = {}) {
    super(message, cause === undefined ? undefined : { cause })
    this.name = 'EngineError'
    this.status = status
    this.code = code
    Object.assign(this, details)
  }
}

export function invalid(message) {
  return new EngineError(message, 422, { code: 'invalid' })
}

export function internal(cause, message = INTERNAL_ERROR_MESSAGE) {
  return new EngineError(message, 500, { code: 'internal', cause })
}
