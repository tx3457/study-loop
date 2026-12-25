import { useCallback, useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  actOnLearningKnowledgeInference,
  confirmKnowledgePrerequisite,
  createLearningKnowledgeGoal,
  createLearningKnowledgeMapping,
  createLearningKnowledgePrerequisite,
  decideLearningKnowledgePrerequisite,
  deleteLearningKnowledgeMapping,
  deleteLearningKnowledgePrerequisite,
  getLearningKnowledge,
  setEvidenceDispute,
  updateLearningKnowledgeGoalScope,
} from '../api/client'
import {
  buildGoalScopePayload,
  buildPrerequisitePracticeIntent,
  collectConceptOptions,
  normalizeLearningKnowledgeReview,
} from '../state/learningKnowledge'
import './LearningKnowledge.css'

const STATUS_LABELS = {
  unverified: '待验证',
  in_progress: '验证中',
  verified: '已验证',
  needs_retest: '需要复测',
}

const HELP_LABELS = {
  unknown: '提示情况未知',
  none_recorded: '未记录到提示',
  requested: '请求过提示',
  shown: '已显示提示',
}

const ATTRIBUTION_LABELS = {
  verified: '归因已核验',
  disputed: '归因有争议',
  historical: '历史材料，当前版本无法核验',
  unknown: '归因未知',
}

const METHOD_LABELS = {
  example: '举例讲解',
  hint: '提示引导',
  explanation: '直接讲解',
  recall: '回忆练习',
  teach_back: '复述检验',
}

const emptyRelation = {
  prerequisiteId: '', dependentId: '',
}

const emptyMapping = {
  leftDocumentId: '', leftConceptId: '', rightDocumentId: '', rightConceptId: '',
}

function errorCopy(error) {
  if (error?.status === 409) return '知识模型刚刚发生变化，已重新加载；请核对后再操作。'
  return error?.message || '操作失败，请稍后重试。'
}

export default function LearningKnowledge({ documents = [] }) {
  const navigate = useNavigate()
  const [selectedDocument, setSelectedDocument] = useState('')
  const [selectedGoalId, setSelectedGoalId] = useState('')
  const [review, setReview] = useState(null)
  const [available, setAvailable] = useState(null)
  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const [editingGoal, setEditingGoal] = useState(false)
  const [goalDraft, setGoalDraft] = useState({ concepts: [] })
  const [goalBinding, setGoalBinding] = useState({ goalId: '', conceptIds: [] })
  const [relationDraft, setRelationDraft] = useState(emptyRelation)
  const [mappingDraft, setMappingDraft] = useState(emptyMapping)
  const [mappingOptions, setMappingOptions] = useState({ left: [], right: [] })
  const requestSeq = useRef(0)
  const mappingRequestSeq = useRef(0)

  const load = useCallback(async (
    documentId = selectedDocument,
    goalId = selectedGoalId,
  ) => {
    const seq = ++requestSeq.current
    setLoading(true)
    setError('')
    try {
      const payload = await getLearningKnowledge({
        documentId: documentId || null,
        goalId: goalId || null,
      })
      if (seq !== requestSeq.current) return
      setReview(normalizeLearningKnowledgeReview(payload))
      setAvailable(true)
    } catch (loadError) {
      if (seq !== requestSeq.current) return
      setReview(null)
      if (loadError?.status === 404) {
        setAvailable(false)
      } else {
        setAvailable(true)
        setError(errorCopy(loadError))
      }
    } finally {
      if (seq === requestSeq.current) setLoading(false)
    }
  }, [selectedDocument, selectedGoalId])

  useEffect(() => {
    load(selectedDocument, selectedGoalId)
    return () => { requestSeq.current += 1 }
  }, [load, selectedDocument, selectedGoalId])

  useEffect(() => {
    const seq = ++mappingRequestSeq.current
    const loadOptions = async documentId => {
      if (!documentId) return []
      if (review && documentId === (selectedDocument || review.documentId)) {
        return collectConceptOptions(review, documentId)
      }
      const payload = await getLearningKnowledge({ documentId })
      return collectConceptOptions(normalizeLearningKnowledgeReview(payload), documentId)
    }
    Promise.all([
      loadOptions(mappingDraft.leftDocumentId),
      loadOptions(mappingDraft.rightDocumentId),
    ]).then(([left, right]) => {
      if (seq === mappingRequestSeq.current) setMappingOptions({ left, right })
    }).catch(() => {
      if (seq === mappingRequestSeq.current) setMappingOptions({ left: [], right: [] })
    })
    return () => { mappingRequestSeq.current += 1 }
  }, [mappingDraft.leftDocumentId, mappingDraft.rightDocumentId, review, selectedDocument])

  const mutate = async (key, operation) => {
    if (busy || review?.revision == null) return
    setBusy(key)
    setError('')
    try {
      await operation(review.revision)
      await load(selectedDocument, selectedGoalId)
    } catch (mutationError) {
      setError(errorCopy(mutationError))
      if (mutationError?.status === 409) await load(selectedDocument, selectedGoalId)
    } finally {
      setBusy('')
    }
  }

  const startGoalEdit = () => {
    if (!review?.goalProgress) return
    setGoalDraft({
      concepts: conceptOptions.map(item => ({
        ...item,
        included: review.goalProgress.concepts.some(active => active.conceptId === item.conceptId),
      })),
    })
    setEditingGoal(true)
  }

  const saveGoal = () => mutate('goal', revision => updateLearningKnowledgeGoalScope(
    review.goalProgress.goalId,
    buildGoalScopePayload({
      expectedRevision: revision,
      concepts: goalDraft.concepts.filter(item => item.included),
    }),
  ).then(result => {
    setEditingGoal(false)
    return result
  }))

  const openTutor = () => {
    const goal = review?.goalProgress
    if (!goal) return
    navigate('/tutor', {
      state: {
        documentId: review.documentId || selectedDocument,
        goalId: goal.goalId,
        scopeVersion: goal.scopeVersion,
        action: 'practice',
        prompt: `请围绕「${goal.title}」带我练习，并先说明本次会验证哪些知识点。`,
        mode: 'guide',
      },
    })
  }

  if (available === false) return null
  if (loading && !review) return null
  if (!review && !error) return null

  const goal = review?.goalProgress
  const relationDocumentId = selectedDocument || review?.documentId || ''
  const conceptOptions = collectConceptOptions(review, relationDocumentId)
  const hasContent = Boolean(
    goal
    || review?.goals.length
    || review?.recentEvidence.length
    || review?.misconceptions.length
    || review?.prerequisiteSuggestions.length
    || review?.prerequisites.length
    || review?.links.length
    || review?.teachingMethodReviews.length,
  )

  return (
    <section className="dash-card learning-knowledge" aria-label="学习知识模型">
      <div className="learning-knowledge__header">
        <div>
          <h2 className="card-title">学习知识模型</h2>
          <p className="card-desc">这里只展示可追溯的判断。纠错和撤回不会改写原始作答或凭空增加成绩。</p>
        </div>
        <label>
          <span>材料范围</span>
          <select
            aria-label="知识模型材料范围"
            value={selectedDocument}
            onChange={event => {
              setSelectedGoalId('')
              setEditingGoal(false)
              setGoalBinding({ goalId: '', conceptIds: [] })
              setRelationDraft(emptyRelation)
              setSelectedDocument(event.target.value)
            }}
          >
            <option value="">全部可见材料</option>
            {documents.map(documentId => <option key={documentId} value={documentId}>{documentId}</option>)}
          </select>
        </label>
      </div>

      {error && <p className="learning-knowledge__error" role="alert">{error}</p>}
      {!hasContent && !loading && (
        <p className="card-empty">当前范围还没有可核验的知识模型记录。</p>
      )}

      {review?.goals.length > 0 && (
        <section className="learning-knowledge__section" aria-labelledby="knowledge-goals-title">
          <h3 id="knowledge-goals-title">当前材料可用的学习目标</h3>
          <p className="card-desc">只列出你已明确保存的今日/短期目标。关联范围不会把自评写成成绩。</p>
          <ul className="learning-knowledge__relations">
            {review.goals.map(item => (
              <li key={item.goalId}>
                <span>
                  <strong>{item.title || '未命名目标'}</strong>
                  {' · '}{item.isBound ? `已绑定范围 v${item.boundScope.scopeVersion}` : '尚未绑定知识点范围'}
                </span>
                {item.isBound && (
                  <button type="button" onClick={() => {
                    setSelectedDocument(item.boundScope.documentId)
                    setSelectedGoalId(item.goalId)
                  }}>查看目标进度</button>
                )}
              </li>
            ))}
          </ul>

          {selectedDocument && review.goals.some(item => !item.isBound) && (
            <div className="learning-knowledge__bind">
              <label>关联已有目标
                <select
                  aria-label="关联已有目标"
                  value={goalBinding.goalId}
                  onChange={event => setGoalBinding(current => ({ ...current, goalId: event.target.value }))}
                >
                  <option value="">选择今日/短期目标</option>
                  {review.goals.filter(item => !item.isBound).map(item => (
                    <option key={item.goalId} value={item.goalId}>{item.title}</option>
                  ))}
                </select>
              </label>
              <fieldset>
                <legend>选择目标知识点</legend>
                {conceptOptions.length > 0 ? conceptOptions.map(item => (
                  <label key={item.conceptId}>
                    <input
                      type="checkbox"
                      checked={goalBinding.conceptIds.includes(item.conceptId)}
                      onChange={event => setGoalBinding(current => ({
                        ...current,
                        conceptIds: event.target.checked
                          ? [...current.conceptIds, item.conceptId]
                          : current.conceptIds.filter(conceptId => conceptId !== item.conceptId),
                      }))}
                    />
                    {item.label}
                  </label>
                )) : <p>当前材料尚无已核实知识点；完成一次有归因的练习后再关联。</p>}
              </fieldset>
              <button
                type="button"
                disabled={!goalBinding.goalId || goalBinding.conceptIds.length === 0}
                onClick={() => {
                  const goalId = goalBinding.goalId
                  mutate('bind-goal', revision => createLearningKnowledgeGoal({
                    expected_revision: revision,
                    goal_id: goalId,
                    document_id: selectedDocument,
                    concepts: conceptOptions.filter(item => goalBinding.conceptIds.includes(item.conceptId)).map(item => ({
                      concept_id: item.conceptId,
                      label: item.label,
                    })),
                  }).then(result => {
                    setGoalBinding({ goalId: '', conceptIds: [] })
                    setSelectedGoalId(goalId)
                    return result
                  }))
                }}
              >关联到当前材料</button>
            </div>
          )}
        </section>
      )}

      {goal && (
        <section className="learning-knowledge__section" aria-labelledby="knowledge-goal-title">
          <div className="learning-knowledge__section-head">
            <div>
              <p className="learning-knowledge__eyebrow">目标范围 v{goal.scopeVersion ?? '—'}</p>
              <h3 id="knowledge-goal-title">{goal.title || '未命名目标'}</h3>
              <p>已验证 {goal.verified}/{goal.total}。需在不同日期的两次练习中独立答对新题。</p>
            </div>
            <div className="learning-knowledge__actions">
              <button type="button" className="is-primary" onClick={openTutor}>跟导师练</button>
              <button type="button" onClick={startGoalEdit}>编辑目标范围</button>
            </div>
          </div>

          {editingGoal ? (
            <div className="learning-knowledge__editor">
              <fieldset>
                <legend>目标知识点</legend>
                {goalDraft.concepts.map((item, index) => (
                  <label key={item.conceptId}>
                    <input
                      type="checkbox"
                      checked={item.included}
                      onChange={event => setGoalDraft(current => ({
                        ...current,
                        concepts: current.concepts.map((conceptItem, conceptIndex) => (
                          conceptIndex === index ? { ...conceptItem, included: event.target.checked } : conceptItem
                        )),
                      }))}
                    />
                    {item.label}
                  </label>
                ))}
              </fieldset>
              <div className="learning-knowledge__actions">
                <button type="button" className="is-primary" disabled={busy === 'goal' || !goalDraft.concepts.some(item => item.included)} onClick={saveGoal}>保存目标范围</button>
                <button type="button" onClick={() => setEditingGoal(false)}>取消</button>
              </div>
            </div>
          ) : (
            <ul className="learning-knowledge__concepts">
              {goal.items.map(item => (
                <li key={item.conceptId || item.label}>
                  <div><strong>{item.label}</strong><span>{item.reason || '尚无更多说明'}</span></div>
                  <span className={`is-${item.status}`}>{STATUS_LABELS[item.status] || item.status}</span>
                </li>
              ))}
            </ul>
          )}
        </section>
      )}

      {review?.recentEvidence.length > 0 && (
        <details className="learning-knowledge__section learning-knowledge__details">
          <summary>查看依据</summary>
          <ul className="learning-knowledge__evidence">
            {review.recentEvidence.map(item => (
              <li key={item.evidenceId}>
                <strong>{item.conceptLabel || item.conceptId || item.sourceKind || '学习检查'}</strong>
                <span>{item.documentId || '历史材料'}</span>
                <span>{item.businessDate || '日期未知'}</span>
                <span>{item.questionIndex == null ? '题次未知' : `第 ${item.questionIndex + 1} 题`}</span>
                <span>{ATTRIBUTION_LABELS[item.attributionStatus] || '归因未知'}</span>
                <span>{HELP_LABELS[item.helpStatus] || '提示情况未知'}</span>
                <b className={item.correct === true ? 'is-pass' : item.correct === false ? 'is-fail' : ''}>
                  {item.correct === true ? '通过' : item.correct === false ? '未通过' : '结果未知'}
                </b>
                {item.sourceKind === 'quiz' && ['verified', 'disputed'].includes(item.attributionStatus) && (
                  <button type="button" disabled={Boolean(busy)} onClick={() => mutate(
                    `evidence:${item.evidenceId}`,
                    revision => setEvidenceDispute(item.evidenceId, {
                      document_id: item.documentId, expected_revision: revision,
                      disputed: item.attributionStatus !== 'disputed',
                    }),
                  )}>{item.attributionStatus === 'disputed' ? '撤回归因争议' : '质疑本题归因'}</button>
                )}
              </li>
            ))}
          </ul>
        </details>
      )}

      {review?.misconceptions.length > 0 && (
        <section className="learning-knowledge__section">
          <h3>待核对的教学判断</h3>
          {review.misconceptions.map(item => (
            <article className="learning-knowledge__judgment" key={item.inferenceId}>
              <div><strong>{item.label}</strong><p>{item.reason || item.description || '这是根据作答提出的推测，你可以随时更正。'}</p></div>
              <div className="learning-knowledge__actions">
                {item.status === 'candidate' && (
                  <button type="button" onClick={() => mutate(`confirm:${item.inferenceId}`, revision => actOnLearningKnowledgeInference(item.inferenceId, 'confirm', revision))}>确认这一推断</button>
                )}
                <button type="button" onClick={() => mutate(`deny:${item.inferenceId}`, revision => actOnLearningKnowledgeInference(item.inferenceId, 'deny', revision))}>否认这一推断</button>
                <button type="button" onClick={() => mutate(`dispute:${item.inferenceId}`, revision => actOnLearningKnowledgeInference(item.inferenceId, 'dispute', revision))}>标记归因有争议</button>
                <button type="button" onClick={() => mutate(`retest:${item.inferenceId}`, revision => actOnLearningKnowledgeInference(item.inferenceId, 'retest', revision))}>请求重新验证</button>
              </div>
            </article>
          ))}
        </section>
      )}

      {review?.prerequisiteSuggestions.length > 0 && (
        <section className="learning-knowledge__section">
          <h3>可跳过的先修建议</h3>
          {review.prerequisiteSuggestions.map(item => (
            <article className="learning-knowledge__judgment" key={item.suggestionId}>
              <div>
                <strong>{item.dependent.label
                  ? `${item.prerequisite.label} → ${item.dependent.label}`
                  : `建议微测：${item.prerequisite.label}`}</strong>
                <p>{item.reason || '尚未直接考查先修点，不会因此添加失败记录。'}</p>
              </div>
              <div className="learning-knowledge__actions">
                {item.status === 'accepted' ? (
                  <button
                    type="button"
                    className="is-primary"
                    onClick={() => {
                      const intent = buildPrerequisitePracticeIntent(item)
                      if (intent) navigate('/tutor', { state: intent })
                    }}
                  >去导师准备微测</button>
                ) : (
                  <>
                    <button type="button" className="is-primary" onClick={() => mutate(`continue:${item.suggestionId}`, revision => decideLearningKnowledgePrerequisite(item.suggestionId, 'continue', revision))}>继续当前主题</button>
                    <button type="button" onClick={() => mutate(`accept:${item.suggestionId}`, revision => decideLearningKnowledgePrerequisite(item.suggestionId, 'accept', revision))}>采用并准备微测</button>
                    <button type="button" onClick={() => mutate(`dismiss:${item.suggestionId}`, revision => decideLearningKnowledgePrerequisite(item.suggestionId, 'dismiss', revision))}>忽略建议</button>
                  </>
                )}
              </div>
            </article>
          ))}
        </section>
      )}

      {review?.prerequisites.length > 0 && (
        <section className="learning-knowledge__section">
          <h3>先修关系</h3>
          <ul className="learning-knowledge__relations">
            {review.prerequisites.map(item => (
              <li key={item.prerequisiteId}>
                <span>{item.prerequisite.label} → {item.dependent.label}</span>
                {item.status === 'candidate' && (
                  <button type="button" onClick={() => mutate(`confirm-pre:${item.prerequisiteId}`, revision => confirmKnowledgePrerequisite(item.prerequisiteId, revision))}>确认先修关系</button>
                )}
                <button type="button" onClick={() => mutate(`remove-pre:${item.prerequisiteId}`, revision => deleteLearningKnowledgePrerequisite(item.prerequisiteId, revision))}>撤回先修关系</button>
              </li>
            ))}
          </ul>
        </section>
      )}

      {review?.links.length > 0 && (
        <section className="learning-knowledge__section">
          <h3>跨材料映射</h3>
          <ul className="learning-knowledge__relations">
            {review.links.map(item => (
              <li key={item.mappingId}>
                <span>{item.left.label}（{item.left.documentId}） ↔ {item.right.label}（{item.right.documentId}）</span>
                <button type="button" onClick={() => mutate(`remove-map:${item.mappingId}`, revision => deleteLearningKnowledgeMapping(item.mappingId, revision))}>撤回跨材料映射</button>
              </li>
            ))}
          </ul>
        </section>
      )}

      {review?.teachingMethodReviews.length > 0 && (
        <section className="learning-knowledge__section">
          <h3>教学方式回顾</h3>
          <p className="card-desc">后续成绩可供复盘。仅凭这些记录无法判断是哪种教学方式起了作用。</p>
          <ul className="learning-knowledge__relations learning-knowledge__teaching">
            {review.teachingMethodReviews.map(item => (
              <li key={item.reviewId || `${item.method}:${item.label}`}>
                <span>
                  <strong>{item.label || METHOD_LABELS[item.method] || item.method || '教学方式'}</strong>
                  {' · '}{item.status === 'unknown' ? '教学方式效果未知' : '已有后续观察'}
                  {item.summary && <small>{item.summary}</small>}
                  {item.observations.map(observation => (
                    <small key={observation.evidenceId}>
                      {observation.businessDate} · {observation.correct == null ? '结果未知' : observation.correct ? '通过' : '未通过'}
                    </small>
                  ))}
                </span>
                <span>{item.observations.length} 条后续观察</span>
              </li>
            ))}
          </ul>
        </section>
      )}

      {review?.revision != null && (
        <details className="learning-knowledge__section learning-knowledge__manage">
          <summary>管理知识关系</summary>
          <div className="learning-knowledge__forms">
            <form onSubmit={event => {
              event.preventDefault()
              const prerequisite = conceptOptions.find(item => item.conceptId === relationDraft.prerequisiteId)
              const dependent = conceptOptions.find(item => item.conceptId === relationDraft.dependentId)
              if (!prerequisite || !dependent) return
              mutate('create-pre', revision => createLearningKnowledgePrerequisite({
                expected_revision: revision,
                document_id: relationDocumentId,
                prerequisite: { concept_id: prerequisite.conceptId, label: prerequisite.label },
                dependent: { concept_id: dependent.conceptId, label: dependent.label },
                status: 'confirmed',
                source_evidence_ids: [],
              }).then(result => { setRelationDraft(emptyRelation); return result }))
            }}>
              <h4>新增单材料先修关系</h4>
              <label>先修知识点<select required aria-label="先修知识点" value={relationDraft.prerequisiteId} onChange={event => setRelationDraft(current => ({ ...current, prerequisiteId: event.target.value }))}>
                <option value="">选择已核实知识点</option>
                {conceptOptions.map(item => <option key={item.conceptId} value={item.conceptId}>{item.label}</option>)}
              </select></label>
              <label>后续知识点<select required aria-label="后续知识点" value={relationDraft.dependentId} onChange={event => setRelationDraft(current => ({ ...current, dependentId: event.target.value }))}>
                <option value="">选择已核实知识点</option>
                {conceptOptions.map(item => <option key={item.conceptId} value={item.conceptId}>{item.label}</option>)}
              </select></label>
              <button type="submit" disabled={!relationDocumentId || conceptOptions.length < 2}>确认关系</button>
            </form>
            <form onSubmit={event => {
              event.preventDefault()
              const left = mappingOptions.left.find(item => item.conceptId === mappingDraft.leftConceptId)
              const right = mappingOptions.right.find(item => item.conceptId === mappingDraft.rightConceptId)
              if (!left || !right) return
              mutate('create-map', revision => createLearningKnowledgeMapping({
                expected_revision: revision,
                left: { document_id: left.documentId, concept_id: left.conceptId, label: left.label },
                right: { document_id: right.documentId, concept_id: right.conceptId, label: right.label },
              }).then(result => { setMappingDraft(emptyMapping); return result }))
            }}>
              <h4>新增跨材料映射</h4>
              <label>左侧材料<select required aria-label="左侧材料" value={mappingDraft.leftDocumentId} onChange={event => setMappingDraft(current => ({ ...current, leftDocumentId: event.target.value, leftConceptId: '' }))}>
                <option value="">选择材料</option>{documents.map(item => <option key={item} value={item}>{item}</option>)}
              </select></label>
              <label>左侧知识点<select required aria-label="左侧知识点" value={mappingDraft.leftConceptId} onChange={event => setMappingDraft(current => ({ ...current, leftConceptId: event.target.value }))}>
                <option value="">选择已核实知识点</option>{mappingOptions.left.map(item => <option key={item.conceptId} value={item.conceptId}>{item.label}</option>)}
              </select></label>
              <label>右侧材料<select required aria-label="右侧材料" value={mappingDraft.rightDocumentId} onChange={event => setMappingDraft(current => ({ ...current, rightDocumentId: event.target.value, rightConceptId: '' }))}>
                <option value="">选择材料</option>{documents.map(item => <option key={item} value={item}>{item}</option>)}
              </select></label>
              <label>右侧知识点<select required aria-label="右侧知识点" value={mappingDraft.rightConceptId} onChange={event => setMappingDraft(current => ({ ...current, rightConceptId: event.target.value }))}>
                <option value="">选择已核实知识点</option>{mappingOptions.right.map(item => <option key={item.conceptId} value={item.conceptId}>{item.label}</option>)}
              </select></label>
              <button type="submit" disabled={!mappingDraft.leftConceptId || !mappingDraft.rightConceptId || mappingDraft.leftDocumentId === mappingDraft.rightDocumentId}>确认映射</button>
            </form>
          </div>
        </details>
      )}
    </section>
  )
}
