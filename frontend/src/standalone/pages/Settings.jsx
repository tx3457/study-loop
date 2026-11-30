import { useEffect, useRef, useState } from 'react'
import { version as appVersion } from '../../../package.json'
import { localDateString } from '../../api/client.js'
import { flushPracticeOutboxWithin, pendingPracticeReviewCount } from '../../state/practiceOutbox.js'
import { discardPrefetchedPracticeSession } from '../../state/practiceStore.js'
import ConfirmDialog from '../components/ConfirmDialog.jsx'
import { getEngine } from '../engine/index.js'
import { messageOf, sentence } from '../messages.js'
import { saveTextFile } from '../platform/saveFile.js'
import './Settings.css'

/* ═══════════════════════════════════════════════════════════════════
   设置 — 模型服务、每日目标、备份、关于
   ═══════════════════════════════════════════════════════════════════ */

const engine = getEngine()
const EMPTY_MODEL_FORM = { api_key: '', base_url: '', model: '' }
// 导出前先把刚答完、还没记进进度的作答保存好，最多等这么久。
const FLUSH_WAIT_MS = 4000
// 备份是 JSON 文本，正常远小于这个大小；超过的多半选错了文件，读进来还可能让 WebView 崩溃。
const MAX_BACKUP_BYTES = 200 * 1024 * 1024

function modelFormOf(settings) {
  return {
    api_key: String(settings?.api_key ?? ''),
    base_url: String(settings?.base_url ?? ''),
    model: String(settings?.model ?? ''),
  }
}

export default function Settings({ onSettingsChange }) {
  const [saved, setSaved] = useState(null)
  const [loadError, setLoadError] = useState(null)
  const [modelForm, setModelForm] = useState(EMPTY_MODEL_FORM)
  const [showKey, setShowKey] = useState(false)
  const [modelBusy, setModelBusy] = useState(null) // save | test
  const [modelMessage, setModelMessage] = useState(null) // { tone, text }
  const [goal, setGoal] = useState('')
  const [goalBusy, setGoalBusy] = useState(false)
  const [goalMessage, setGoalMessage] = useState(null)
  const [backupBusy, setBackupBusy] = useState(null) // export | import
  const [backupMessage, setBackupMessage] = useState(null)
  const [pendingBackup, setPendingBackup] = useState(null) // 选好、等确认的备份文件
  const backupInputRef = useRef(null)

  const applySaved = (settings) => {
    setSaved(settings)
    onSettingsChange?.(settings)
  }

  useEffect(() => {
    let active = true
    engine.getSettings()
      .then(settings => {
        if (!active) return
        setSaved(settings)
        setModelForm(modelFormOf(settings))
        setGoal(String(settings?.daily_goal ?? ''))
      })
      .catch(error => {
        if (active) setLoadError(messageOf(error, '读取设置时出错。'))
      })
    return () => { active = false }
  }, [])

  const savedModelForm = modelFormOf(saved)
  const modelDirty = Object.keys(EMPTY_MODEL_FORM).some(key => modelForm[key] !== savedModelForm[key])

  const updateModelField = key => event => {
    const { value } = event.target
    setModelForm(current => ({ ...current, [key]: value }))
    setModelMessage(null)
  }

  const saveModel = async () => {
    const settings = await engine.saveSettings({
      api_key: modelForm.api_key.trim(),
      base_url: modelForm.base_url.trim(),
      model: modelForm.model.trim(),
    })
    applySaved(settings)
    setModelForm(modelFormOf(settings))
    return settings
  }

  const handleSaveModel = async (event) => {
    event.preventDefault()
    if (modelBusy) return
    setModelBusy('save')
    setModelMessage(null)
    try {
      await saveModel()
      setModelMessage({ tone: 'success', text: '已保存。' })
    } catch (error) {
      setModelMessage({ tone: 'error', text: messageOf(error, '保存失败，请重试。') })
    } finally {
      setModelBusy(null)
    }
  }

  // 测试的是保存后的设置：表单改过就先保存。
  const handleTest = async () => {
    if (modelBusy) return
    setModelBusy('test')
    setModelMessage(null)
    try {
      if (modelDirty) await saveModel()
      await engine.testConnection()
      setModelMessage({ tone: 'success', text: modelDirty ? '已保存，连接成功。' : '连接成功。' })
    } catch (error) {
      setModelMessage({ tone: 'error', text: `连接失败：${sentence(messageOf(error, '请检查接口地址和网络'))}` })
    } finally {
      setModelBusy(null)
    }
  }

  const handleSaveGoal = async (event) => {
    event.preventDefault()
    if (goalBusy) return
    setGoalBusy(true)
    setGoalMessage(null)
    try {
      const settings = await engine.saveSettings({ daily_goal: Number(goal) })
      applySaved(settings)
      setGoal(String(settings.daily_goal))
      setGoalMessage({ tone: 'success', text: `已保存，每天 ${settings.daily_goal} 题。` })
    } catch (error) {
      setGoalMessage({ tone: 'error', text: messageOf(error, '保存失败，请重试。') })
    } finally {
      setGoalBusy(false)
    }
  }

  const handleExport = async () => {
    if (backupBusy) return
    setBackupBusy('export')
    setBackupMessage(null)
    try {
      if (pendingPracticeReviewCount() > 0) await flushPracticeOutboxWithin(FLUSH_WAIT_MS)
      const data = await engine.exportBackup()
      const fileName = `studyloop-backup-${localDateString()}.json`
      const result = await saveTextFile({
        fileName,
        text: JSON.stringify(data),
        mimeType: 'application/json',
        dialogTitle: '保存备份',
      })
      if (!result.cancelled) {
        setBackupMessage({
          tone: 'success',
          text: result.method === 'share'
            ? `已生成 ${fileName}，在分享面板里选择存到"文件"或发给自己。`
            : `已下载 ${fileName}。`,
        })
      }
    } catch (error) {
      setBackupMessage({ tone: 'error', text: `导出失败：${sentence(messageOf(error, '请重试'))}` })
    } finally {
      setBackupBusy(null)
    }
  }

  const handleBackupChosen = (event) => {
    const file = event.target.files?.[0]
    event.target.value = ''
    if (!file || backupBusy) return
    if (file.size > MAX_BACKUP_BYTES) {
      setBackupMessage({
        tone: 'error',
        text: `「${file.name}」超过 200MB，不像是 StudyLoop 的备份，没有导入。现有的数据没有改动。`,
      })
      return
    }
    setBackupMessage(null)
    setPendingBackup(file)
  }

  const handleImport = async () => {
    const file = pendingBackup
    if (!file || backupBusy) return
    setBackupBusy('import')
    try {
      let data
      try {
        data = JSON.parse(await file.text())
      } catch {
        throw new Error('这不是 StudyLoop 的备份文件，或者文件已损坏。')
      }
      const result = await engine.importBackup(data)
      discardPrefetchedPracticeSession()
      const settings = await engine.getSettings()
      applySaved(settings)
      setGoal(String(settings?.daily_goal ?? ''))
      setBackupMessage({
        tone: 'success',
        text: `已恢复 ${result?.materials ?? 0} 份材料、${result?.cards ?? 0} 张题卡。`,
      })
    } catch (error) {
      setBackupMessage({ tone: 'error', text: `导入失败：${sentence(messageOf(error, '请重试'))}现有的数据没有改动。` })
    } finally {
      setBackupBusy(null)
      setPendingBackup(null)
    }
  }

  return (
    <div className="settings-page">
      <header className="page-header">
        <h1 className="page-title">设置</h1>
      </header>

      {loadError && <p className="sa-message sa-message-error" role="alert">{loadError}</p>}

      <section className="sa-card" aria-labelledby="settings-model-title">
        <h2 id="settings-model-title" className="sa-card-title">模型服务</h2>
        <p className="sa-card-desc">
          API Key 只保存在这台手机上。生成题卡时，手机直接把它和材料片段发给你填写的模型服务商，不经过其他服务器。
        </p>
        <form onSubmit={handleSaveModel} noValidate>
          <label className="sa-field" htmlFor="settings-api-key">API Key</label>
          <div className="settings-key-row">
            <input
              id="settings-api-key"
              className="sa-input"
              type={showKey ? 'text' : 'password'}
              autoComplete="off"
              autoCapitalize="off"
              spellCheck={false}
              value={modelForm.api_key}
              onChange={updateModelField('api_key')}
            />
            <button
              type="button"
              className="sa-button settings-key-toggle"
              aria-pressed={showKey}
              aria-controls="settings-api-key"
              aria-label={showKey ? '隐藏 API Key' : '显示 API Key'}
              onClick={() => setShowKey(value => !value)}
            >
              {showKey ? '隐藏' : '显示'}
            </button>
          </div>

          <label className="sa-field">
            接口地址
            <input
              className="sa-input"
              type="url"
              inputMode="url"
              autoComplete="off"
              autoCapitalize="off"
              spellCheck={false}
              value={modelForm.base_url}
              onChange={updateModelField('base_url')}
            />
            <span className="sa-hint">兼容 OpenAI 接口、以 https:// 开头的服务地址，不含末尾的 /chat/completions，例如 https://api.deepseek.com。</span>
          </label>

          <label className="sa-field">
            模型名
            <input
              className="sa-input"
              type="text"
              autoComplete="off"
              autoCapitalize="off"
              spellCheck={false}
              value={modelForm.model}
              onChange={updateModelField('model')}
            />
          </label>

          <div className="sa-actions">
            <button type="submit" className="sa-button sa-button-primary" disabled={Boolean(modelBusy) || !saved}>
              {modelBusy === 'save' ? '正在保存…' : '保存'}
            </button>
            <button type="button" className="sa-button" disabled={Boolean(modelBusy) || !saved} onClick={handleTest}>
              {modelBusy === 'test' ? '正在测试…' : '测试连接'}
            </button>
          </div>
          <div aria-live="polite">
            {modelMessage && (
              <p className={`sa-message sa-message-${modelMessage.tone}`}>{modelMessage.text}</p>
            )}
          </div>
        </form>
      </section>

      <section className="sa-card" aria-labelledby="settings-goal-title">
        <h2 id="settings-goal-title" className="sa-card-title">每日目标</h2>
        <p className="sa-card-desc">今日页按这个题数显示今天的进度。</p>
        <form onSubmit={handleSaveGoal} noValidate>
          <label className="sa-field">
            每天练几题
            <div className="settings-goal-row">
              <input
                className="sa-input settings-goal-input"
                type="number"
                inputMode="numeric"
                min="1"
                step="1"
                value={goal}
                onChange={event => { setGoal(event.target.value); setGoalMessage(null) }}
              />
              <button type="submit" className="sa-button sa-button-primary" disabled={goalBusy || !saved}>
                {goalBusy ? '正在保存…' : '保存'}
              </button>
            </div>
          </label>
          <div aria-live="polite">
            {goalMessage && <p className={`sa-message sa-message-${goalMessage.tone}`}>{goalMessage.text}</p>}
          </div>
        </form>
      </section>

      <section className="sa-card" aria-labelledby="settings-backup-title">
        <h2 id="settings-backup-title" className="sa-card-title">备份</h2>
        <p className="sa-card-desc">
          备份包含全部材料、题卡和复习进度，不包含 API Key。换手机或卸载前先导出一份；在新手机上导入后，需要重新填写 API Key。
        </p>
        <input
          ref={backupInputRef}
          className="settings-sr-only"
          type="file"
          accept=".json,application/json"
          tabIndex={-1}
          aria-hidden="true"
          aria-label="选择备份文件"
          onChange={handleBackupChosen}
        />
        <div className="sa-actions">
          <button type="button" className="sa-button" disabled={Boolean(backupBusy)} onClick={handleExport}>
            {backupBusy === 'export' ? '正在导出…' : '导出备份'}
          </button>
          <button
            type="button"
            className="sa-button"
            disabled={Boolean(backupBusy)}
            onClick={() => backupInputRef.current?.click()}
          >
            {backupBusy === 'import' ? '正在导入…' : '导入备份'}
          </button>
        </div>
        <div aria-live="polite">
          {backupMessage && (
            <p className={`sa-message sa-message-${backupMessage.tone}`}>{backupMessage.text}</p>
          )}
        </div>
      </section>

      <section className="sa-card" aria-labelledby="settings-about-title">
        <h2 id="settings-about-title" className="sa-card-title">关于</h2>
        <p className="sa-card-desc">StudyLoop 版本 {appVersion}</p>
        <p className="sa-card-desc">
          这是不依赖服务器的版本：材料、题卡和学习进度都保存在这台手机上，只有生成题卡时会连接你填写的模型服务。
        </p>
      </section>

      <ConfirmDialog
        open={Boolean(pendingBackup)}
        title="导入备份？"
        confirmLabel="导入并替换"
        busyLabel="正在导入…"
        danger
        busy={backupBusy === 'import'}
        onConfirm={handleImport}
        onCancel={() => setPendingBackup(null)}
      >
        <p>会替换手机上现有的全部材料和进度，不能撤销。</p>
        <p>备份文件：{pendingBackup?.name}</p>
      </ConfirmDialog>
    </div>
  )
}
