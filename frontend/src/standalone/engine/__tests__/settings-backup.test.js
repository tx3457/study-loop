// 设置、连接测试与备份。

import { describe, test } from 'node:test'
import assert from 'node:assert/strict'

import { INVALID_API_KEY_MESSAGE, LlmError, NO_API_KEY_MESSAGE } from '../llm.js'
import { mock } from 'node:test'

import { API_KEY_FORMAT_MESSAGE } from '../settings.js'
import { answer, build, day, setup, snapshot } from './support.js'

describe('设置', () => {
  test('默认值', async () => {
    const { engine } = await setup({ apiKey: '', chunkCount: 0 })
    assert.deepEqual(await engine.getSettings(), {
      base_url: 'https://api.deepseek.com',
      model: 'deepseek-v4-flash',
      api_key: '',
      daily_goal: 10,
    })
  })

  test('保存时去掉空白和末尾斜杠，返回完整设置', async () => {
    const { engine } = await setup({ apiKey: '', chunkCount: 0 })
    const saved = await engine.saveSettings({
      base_url: ' https://api.example.com/v1/ ',
      model: ' my-model ',
      api_key: ' sk-abc ',
      daily_goal: '30',
      unknown: 'ignored',
    })
    assert.deepEqual(saved, {
      base_url: 'https://api.example.com/v1',
      model: 'my-model',
      api_key: 'sk-abc',
      daily_goal: 30,
    })
    assert.deepEqual(await engine.getSettings(), saved)
    assert.deepEqual(await engine.saveSettings({ daily_goal: 5 }), { ...saved, daily_goal: 5 })
  })

  test('不合法的设置报错且不保存', async () => {
    const { engine } = await setup({ apiKey: '', chunkCount: 0 })
    const before = await engine.getSettings()
    for (const patch of [
      { base_url: 'ftp://api.example.com' },
      { base_url: 'api.deepseek.com' },
      { base_url: 'https://api.example.com/?key=1' },
      { base_url: 42 },
      { model: '   ' },
      { daily_goal: 0 },
      { daily_goal: 201 },
      { daily_goal: 2.5 },
      { daily_goal: 'ten' },
      { api_key: null },
      null,
    ]) {
      await assert.rejects(engine.saveSettings(patch), error => {
        assert.equal(error.status, 422)
        assert.match(error.message, /[一-鿿]/)
        return true
      }, JSON.stringify(patch))
    }
    assert.deepEqual(await engine.getSettings(), before)
  })

  test('接口地址只接受 https，且不能带用户名和密码', async () => {
    const { engine } = await setup({ apiKey: '', chunkCount: 0 })
    for (const base_url of ['http://api.example.com/v1', 'https://user:pw@api.example.com', 'https://token@api.example.com']) {
      await assert.rejects(engine.saveSettings({ base_url }), {
        status: 422,
        message: '接口地址必须是以 https:// 开头的地址',
      }, base_url)
    }
    assert.equal((await engine.saveSettings({ base_url: 'https://api.example.com:8443/v1' })).base_url, 'https://api.example.com:8443/v1')
  })

  test('API Key 去掉首尾空白后还有空白或看不见的字符时拒绝', async () => {
    const { engine } = await setup({ apiKey: '', chunkCount: 0 })
    for (const api_key of ['sk-abc\u200bdef', 'sk-abc def', 'sk-abc\u200b', 'sk-ａｂｃ', 'sk-\u00a0abc', 'sk-\ufeffabc']) {
      await assert.rejects(engine.saveSettings({ api_key }), {
        status: 422,
        message: API_KEY_FORMAT_MESSAGE,
      }, JSON.stringify(api_key))
    }
    assert.equal((await engine.saveSettings({ api_key: '  sk-abc_DEF-123\n' })).api_key, 'sk-abc_DEF-123')
    // 首尾的空白（包括 BOM）照常去掉。
    assert.equal((await engine.saveSettings({ api_key: '\ufeffsk-abc ' })).api_key, 'sk-abc')
    assert.equal((await engine.saveSettings({ api_key: '' })).api_key, '')
  })
})

describe('测试连接', () => {
  test('没填 Key 时不发请求，给出可显示的说明', async () => {
    const { engine, llm } = await setup({ apiKey: '', chunkCount: 0 })
    await assert.rejects(engine.testConnection(), { kind: 'config', message: NO_API_KEY_MESSAGE })
    assert.equal(llm.calls.length, 0)
  })

  test('成功返回 ok，用的是当前设置', async () => {
    const { engine, llm } = await setup({ chunkCount: 0, handler: () => ({ ok: true }) })
    await engine.saveSettings({ base_url: 'https://api.example.com', model: 'm1' })
    assert.deepEqual(await engine.testConnection(), { ok: true })
    assert.equal(llm.calls.length, 1)
    assert.deepEqual(
      [llm.calls[0].baseUrl, llm.calls[0].model, llm.calls[0].apiKey],
      ['https://api.example.com', 'm1', 'sk-test'],
    )
    assert.match(JSON.stringify(llm.calls[0].messages), /json/)
  })

  test('失败时抛出模型调用的说明', async () => {
    const { engine } = await setup({
      chunkCount: 0,
      handler: () => {
        throw new LlmError(INVALID_API_KEY_MESSAGE, { kind: 'config', code: 'invalid_key', httpStatus: 401 })
      },
    })
    await assert.rejects(engine.testConnection(), { kind: 'config', message: INVALID_API_KEY_MESSAGE })
  })
})

describe('备份', () => {
  async function practisedEngine() {
    const ctx = await setup()
    await ctx.engine.saveSettings({ api_key: 'sk-secret-value', daily_goal: 12 })
    await build(ctx.engine)
    const cards = (await ctx.engine.startSession({ count: 3 })).cards
    await answer(ctx.engine, cards[0], { correct: true })
    await answer(ctx.engine, cards[1], { correct: false })
    await ctx.engine.whenIdle()
    return ctx
  }

  test('导出再导入后数据一致，导出里没有 api_key，导入保留当前设置', async () => {
    const source = await practisedEngine()
    const backup = await source.engine.exportBackup()
    const text = JSON.stringify(backup)

    assert.equal(backup.format, 'studyloop-practice-backup')
    assert.equal(backup.version, 1)
    assert.match(backup.exported_at, /^\d{4}-\d{2}-\d{2}T/)
    assert.equal(text.includes('api_key'), false)
    assert.equal(text.includes('sk-secret-value'), false)
    assert.equal(backup.materials[0].chunks.length, 20)

    const target = await setup({ chunkCount: 0, apiKey: 'sk-target' })
    await target.engine.addMaterial({ name: 'old.md', sections: [{ text: '旧材料'.repeat(50), page_number: 1 }] })
    // 直接传文件里的文字也可以。
    const result = await target.engine.importBackup(text)

    assert.deepEqual(result, { materials: 1, cards: backup.cards.length })
    const sourceToday = await source.engine.getToday()
    const targetToday = await target.engine.getToday()
    assert.deepEqual({ ...targetToday, daily_goal: 12 }, sourceToday)
    assert.deepEqual(await target.engine.listMistakes(), await source.engine.listMistakes())
    assert.deepEqual(
      (await target.engine.startSession({ count: 5 })).cards,
      (await source.engine.startSession({ count: 5 })).cards,
    )
    assert.deepEqual(
      (await target.engine.listMaterials()).map(item => item.document_id),
      ['notes.md'],
    )
    const settings = await target.engine.getSettings()
    assert.deepEqual([settings.api_key, settings.daily_goal], ['sk-target', 10])

    // 导入后接着出题：从备份里的进度往后。
    await source.engine.whenIdle()
    await target.engine.whenIdle()
    const progress = backup.decks.find(deck => deck.document_id === 'notes.md').next_chunk
    assert.ok(progress > 0)
    await build(target.engine)
    assert.ok(target.llm.calls[0].text.startsWith(`第 ${progress} 段`))
  })

  test('导出的是副本，改动它不影响引擎', async () => {
    const { engine } = await practisedEngine()
    const backup = await engine.exportBackup()
    backup.cards[0].question = '被改了'
    backup.days = {}
    const again = await engine.exportBackup()
    assert.notEqual(again.cards[0].question, '被改了')
    assert.notDeepEqual(again.days, {})
  })

  test('格式不对时报错，现有数据不动', async () => {
    const { engine } = await practisedEngine()
    const good = await engine.exportBackup()
    const { storage: otherStorage, engine: target } = await setup()
    await build(target)
    const before = await snapshot(otherStorage)

    const broken = [
      null,
      '{not json',
      { ...good, format: 'something-else' },
      { ...good, version: 2 },
      { ...good, materials: 'nope' },
      { ...good, cards: [{ ...good.cards[0], answer_index: 9 }] },
      { ...good, cards: [{ ...good.cards[0], document_id: 'missing.md' }] },
      { ...good, schedule: [{ ...good.schedule[0], due: '2026-13-45' }] },
      { ...good, schedule: [{ ...good.schedule[0], card_id: 'pc_000000000000000000000000' }] },
      { ...good, days: { 'not-a-day': { answered: 1, correct: 1 } } },
      { ...good, materials: [{ ...good.materials[0], chunks: [] }] },
      { ...good, decks: [{ ...good.decks[0], status: 'building' }] },
      // 审查复现的坏备份：离谱的间隔和难度因子、做过却没有到期日期、到期早于上次作答。
      { ...good, schedule: [{ ...good.schedule[0], seen: 1, n: 3, interval: 1e9, ef: 2.5, due: '2026-11-01', last: '2026-10-01' }] },
      { ...good, schedule: [{ ...good.schedule[0], seen: 1, n: 3, interval: 6, ef: 1e6, due: '2026-11-01', last: '2026-10-01' }] },
      { ...good, schedule: [{ ...good.schedule[0], seen: 2, n: 1, interval: 1, due: null, last: null }] },
      { ...good, schedule: [{ ...good.schedule[0], seen: 1, n: 1, interval: 1, due: '2026-10-01', last: '2026-11-01' }] },
      { ...good, schedule: [{ ...good.schedule[0], n: 100001 }] },
      { ...good, schedule: [{ ...good.schedule[0], lapses: -1 }] },
      { ...good, max_seen_date: 'tomorrow' },
    ]
    for (const data of broken) {
      await assert.rejects(target.importBackup(data), error => {
        assert.equal(error.status, 422)
        assert.match(error.message, /^备份文件格式不对：/)
        return true
      })
    }
    assert.deepEqual(await snapshot(otherStorage), before)
  })

  test('写入失败时不改动现有数据', async () => {
    const { engine } = await practisedEngine()
    const backup = await engine.exportBackup()
    const { storage, engine: target } = await setup()
    await build(target)
    const before = await snapshot(storage)
    const original = storage.commit
    storage.commit = async () => {
      throw new Error('quota exceeded')
    }
    await assert.rejects(target.importBackup(backup), { status: 503 })
    storage.commit = original
    assert.deepEqual(await snapshot(storage), before)
    assert.equal((await target.getToday()).decks[0].total, 9)
  })

  test('见过的最晚日期跟着备份走', async () => {
    const { engine, clock } = await practisedEngine()
    clock.setDay(5)
    await engine.getToday()
    const backup = await engine.exportBackup()
    assert.equal(backup.max_seen_date, day(5))

    const target = await setup({ chunkCount: 0 })
    await target.engine.importBackup(backup)
    assert.equal((await target.engine.getToday()).clock_suspect, true)
  })

  test('导出前自检：数据有问题时抛 500，不交出导不回去的备份', async () => {
    const logged = mock.method(console, 'error', () => {})
    try {
      const { engine, storage } = await practisedEngine()
      await storage.commit([{ type: 'delete', store: 'chunks', key: 'notes.md' }])
      await assert.rejects(engine.exportBackup(), error => {
        assert.equal(error.status, 500)
        assert.equal(error.code, 'internal')
        assert.match(error.message, /备份没有通过自检/)
        return true
      })
      assert.equal(logged.mock.callCount(), 1)
    } finally {
      logged.mock.restore()
    }
  })
})
