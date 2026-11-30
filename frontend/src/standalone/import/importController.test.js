import assert from 'node:assert/strict'
import { describe, test } from 'node:test'
import { sentence } from '../messages.js'
import { createImportController } from './importController.js'

function deferred() {
  let resolve
  let reject
  const promise = new Promise((ok, fail) => { resolve = ok; reject = fail })
  return { promise, resolve, reject }
}

function fakeEngine({ existing = null } = {}) {
  const calls = []
  return {
    calls,
    async addMaterial({ name, sections, replace }) {
      calls.push({ name, replace, sections })
      if (existing && !replace) {
        const error = new Error('已经有同名的材料')
        error.status = 409
        error.code = 'material_exists'
        error.existing = existing
        throw error
      }
      return { document_id: name, chunk_count: sections.length, replaced: Boolean(replace) }
    },
    async buildDeck() { return { deck: null } },
    async getSettings() { return { api_key: 'sk-test' } },
  }
}

const FILE = { name: '讲义.md' }
const MATERIAL = { name: '讲义.md', sections: [{ text: '正文', page_number: null }] }

function controllerWith(engine, readFile = async () => MATERIAL) {
  let changed = 0
  const controller = createImportController({
    engine,
    readFile,
    localDate: () => '2026-11-30',
    onMaterialsChanged: () => { changed += 1 },
  })
  return { controller, changed: () => changed }
}

describe('导入流程', () => {
  test('一次导入没结束前，不能再发起第二次', async () => {
    const reading = deferred()
    const engine = fakeEngine()
    const { controller, changed } = controllerWith(engine, () => reading.promise)
    const first = controller.start(FILE)
    assert.equal(controller.getState().phase, 'reading')
    assert.equal(await controller.start({ name: '另一份.md' }), false)
    reading.resolve(MATERIAL)
    assert.equal(await first, true)
    assert.equal(engine.calls.length, 1)
    assert.equal(controller.getState().phase, 'idle')
    assert.equal(controller.getState().revision, 1)
    assert.equal(changed(), 1)
    assert.match(controller.getState().notice.text, /^已导入「讲义\.md」，共 1 个片段。/)
  })

  test('同名材料：引擎回 409 后等待确认，取消时什么都不变', async () => {
    const existing = { document_id: '讲义.md', chunk_count: 6, char_count: 1644, added_at: '2026-11-29T08:00:00.000Z', has_progress: true }
    const engine = fakeEngine({ existing })
    const { controller, changed } = controllerWith(engine)
    await controller.start(FILE)
    assert.equal(controller.getState().phase, 'confirm')
    assert.deepEqual(controller.getState().existing, existing)
    assert.deepEqual(engine.calls.map(call => call.replace), [false])

    assert.equal(controller.cancel(), true)
    assert.equal(controller.getState().phase, 'idle')
    assert.equal(controller.getState().notice.text, '没有导入「讲义.md」，原来的材料保持不变。')
    assert.equal(controller.getState().revision, 0)
    assert.equal(changed(), 0)
    assert.equal(controller.confirmReplace(), false)
    assert.equal(engine.calls.length, 1)
  })

  test('同名材料：确认后带 replace: true 再存一次', async () => {
    const engine = fakeEngine({ existing: { document_id: '讲义.md', has_progress: false } })
    const { controller } = controllerWith(engine)
    await controller.start(FILE)
    assert.equal(controller.getState().existing.has_progress, false)
    assert.equal(controller.confirmReplace(), true)
    await new Promise(resolve => setTimeout(resolve, 0))
    assert.deepEqual(engine.calls.map(call => call.replace), [false, true])
    assert.equal(controller.getState().phase, 'idle')
    assert.equal(controller.getState().revision, 1)
  })

  test('停止读取：读文件的 signal 被中止，读完的结果也不会再保存', async () => {
    const reading = deferred()
    let signal = null
    const engine = fakeEngine()
    const { controller } = controllerWith(engine, (_file, options) => {
      signal = options.signal
      options.onProgress({ page: 3, total: 40 })
      return reading.promise
    })
    const started = controller.start({ name: '大书.pdf' })
    assert.deepEqual(controller.getState().progress, { page: 3, total: 40 })
    assert.equal(controller.cancel(), true)
    assert.equal(signal.aborted, true)
    assert.equal(controller.getState().notice.text, '已停止读取「大书.pdf」，没有导入。')
    reading.resolve(MATERIAL)
    await started
    assert.equal(engine.calls.length, 0)
    assert.equal(controller.getState().phase, 'idle')
    // 正在保存时不能取消
    assert.equal(controller.cancel(), false)
  })

  test('失败说明补上句号，再接下一句也通顺', async () => {
    const engine = fakeEngine()
    engine.addMaterial = async () => {
      const error = new Error('手机存储空间不足，请清理后重试')
      error.status = 503
      error.code = 'storage_full'
      throw error
    }
    const { controller } = controllerWith(engine)
    await controller.start(FILE)
    assert.equal(controller.getState().notice.tone, 'error')
    assert.equal(controller.getState().notice.text, '没有导入「讲义.md」：手机存储空间不足，请清理后重试。')
    assert.equal(sentence('请稍后重试'), '请稍后重试。')
    assert.equal(sentence('已经有句号。'), '已经有句号。')
    assert.equal(sentence('（括号结尾）'), '（括号结尾）')
  })
})
