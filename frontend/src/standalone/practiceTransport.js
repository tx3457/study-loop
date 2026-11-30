import { messageOf } from './messages.js'

/* ═══════════════════════════════════════════════════════════════════
   把本地引擎接成碎片练习的 transport

   作答队列按错误的 status 决定怎么重发：没有 status 会被当成断网，整条队列停下
   等"联网"，本地引擎却不会因为联网而恢复。所以这里给没有数字 status 的错误补上
   500：队列逐条退避重试，多次失败后进入可以"放弃"的状态，而不是卡住整条队列。
   ═══════════════════════════════════════════════════════════════════ */

const METHODS = ['getToday', 'buildDeck', 'startSession', 'submitReview']

export function withStatus(error) {
  if (Number.isFinite(error?.status)) return error
  const wrapped = new Error(messageOf(error, '本机数据出错，请稍后重试'), { cause: error })
  wrapped.status = 500
  wrapped.code = typeof error?.code === 'string' && error.code ? error.code : 'internal'
  return wrapped
}

/** 每次调用时才取引擎上的方法，引擎对象上的方法被替换（例如测试里）也能生效。 */
export function createPracticeTransport(engine) {
  return Object.fromEntries(METHODS.map(name => [
    name,
    async (...args) => {
      try {
        return await engine[name](...args)
      } catch (error) {
        throw withStatus(error)
      }
    },
  ]))
}
