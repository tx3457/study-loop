// 碎片练习本地引擎的入口。
//
//   createEngine({ storage, llm, clock, idFactory })：测试用内存存储和假的模型调用；app 用下面的单例。
//   getEngine()：app 用的单例，第一次调用时才创建，第一次读写时才打开 IndexedDB。
//   createMemoryStorage() / createIndexedDbStorage({ databaseName })：两个存储适配器。
//   createFetchLlm({ fetch })：默认的模型调用实现（OpenAI 兼容的 chat completions）。

import { createEngine } from './engine.js'
import { createFetchLlm } from './llm.js'
import { createIndexedDbStorage } from './storage-indexeddb.js'

export { createEngine } from './engine.js'
export { EngineError } from './errors.js'
export {
  LlmError,
  createFetchLlm,
  shouldRetryGeneration,
} from './llm.js'
export { createMemoryStorage } from './storage-memory.js'
export { createIndexedDbStorage } from './storage-indexeddb.js'
export {
  BUILD_FAILED_MESSAGE,
  DEFAULT_SETTINGS,
  NO_CARDS_MESSAGE,
  NO_CARDS_YET_MESSAGE,
} from './constants.js'

export const DEFAULT_DATABASE_NAME = 'studyloop-practice'

let singleton = null

export function getEngine() {
  if (!singleton) {
    singleton = createEngine({
      storage: createIndexedDbStorage({ databaseName: DEFAULT_DATABASE_NAME }),
      llm: createFetchLlm(),
    })
  }
  return singleton
}
