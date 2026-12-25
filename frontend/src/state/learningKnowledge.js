const text = value => typeof value === 'string' ? value.trim() : ''
const array = value => Array.isArray(value) ? value : []
const integer = value => Number.isInteger(value) ? value : null

const concept = value => ({
  conceptId: text(value?.concept_id),
  label: text(value?.label),
})

const relationSide = value => ({
  documentId: text(value?.document_id),
  ...concept(value),
})

export function normalizeLearningKnowledgeReview(payload) {
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)) {
    return {
      goalProgress: null,
      goals: [],
      recentEvidence: [],
      misconceptions: [],
      prerequisiteSuggestions: [],
      prerequisites: [],
      links: [],
      teachingMethodReviews: [],
    }
  }

  const goals = array(payload.goals).map(item => {
    const bound = item?.bound_scope && typeof item.bound_scope === 'object'
      ? item.bound_scope
      : null
    return {
      goalId: text(item?.goal_id),
      title: text(item?.title),
      documentId: text(item?.document_id),
      status: text(item?.goal_plan?.status),
      deadline: text(item?.goal_plan?.deadline),
      criteria: text(item?.goal_plan?.criteria),
      isBound: Boolean(bound),
      boundScope: bound ? {
        goalId: text(bound.goal_id),
        title: text(bound.title),
        documentId: text(bound.document_id),
        scopeVersion: integer(bound.scope_version),
        concepts: array(bound.concepts).map(concept).filter(row => row.conceptId && row.label),
      } : null,
    }
  }).filter(item => item.goalId)
  const progress = payload.goal_progress && typeof payload.goal_progress === 'object'
    ? payload.goal_progress
    : null
  const progressGoal = progress
    ? goals.find(item => item.goalId === text(progress.goal_id))
    : null
  return {
    revision: integer(payload.revision),
    documentId: text(payload.document_id),
    goals,
    goalProgress: progress ? {
      goalId: text(progress.goal_id),
      title: progressGoal?.title || progressGoal?.boundScope?.title || '',
      documentId: progressGoal?.boundScope?.documentId || '',
      scopeVersion: integer(progress.scope_version),
      concepts: progressGoal?.boundScope?.concepts || [],
      verified: integer(progress.verified) ?? 0,
      total: integer(progress.total) ?? 0,
      items: array(progress.items).map(item => ({
        ...concept(item),
        status: text(item?.status) || 'unverified',
        qualifyingDates: array(item?.qualifying_dates).map(text).filter(Boolean),
        latestFailureDate: text(item?.latest_failure_date),
        reason: text(item?.reason),
      })).filter(item => item.conceptId || item.label),
    } : null,
    recentEvidence: array(payload.recent_evidence).map(item => ({
      evidenceId: text(item?.evidence_id),
      documentId: text(item?.document_id),
      businessDate: text(item?.business_date),
      questionIndex: integer(item?.question_index),
      attributionStatus: text(item?.attribution_status) || 'unknown',
      helpStatus: text(item?.hint_status) || 'unknown',
      correct: typeof item?.correct === 'boolean' ? item.correct : null,
      conceptId: text(item?.concept_id),
      conceptLabel: text(item?.concept_label),
      sourceKind: text(item?.source_kind) || 'historical',
    })).filter(item => item.evidenceId),
    misconceptions: array(payload.inferences).map(item => ({
      inferenceId: text(item?.inference_id),
      label: text(item?.label),
      description: text(item?.description),
      status: text(item?.status) || 'candidate',
      reason: text(item?.recommendation_reason || item?.reason),
      evidenceIds: array(item?.evidence_ids).map(text).filter(Boolean),
    })).filter(item => item.inferenceId),
    prerequisiteSuggestions: array(payload.prerequisite_suggestions).map(item => ({
      suggestionId: text(item?.suggestion_id),
      documentId: text(item?.document_id),
      status: text(item?.status) || 'candidate',
      prerequisite: concept(item?.concept || item?.prerequisite),
      dependent: concept(item?.dependent),
      reason: text(item?.reason),
      evidenceIds: array(item?.evidence_ids || [item?.based_on_evidence_id]).map(text).filter(Boolean),
    })).filter(item => item.suggestionId),
    prerequisites: array(payload.prerequisites).map(item => ({
      prerequisiteId: text(item?.prerequisite_id),
      documentId: text(item?.document_id),
      status: text(item?.status),
      prerequisite: concept(item?.prerequisite),
      dependent: concept(item?.dependent),
    })).filter(item => item.prerequisiteId),
    links: array(payload.mappings).map(item => ({
      mappingId: text(item?.mapping_id),
      status: text(item?.status),
      left: relationSide(item?.left),
      right: relationSide(item?.right),
    })).filter(item => item.mappingId),
    teachingMethodReviews: array(payload.teaching_reviews).map(item => ({
      reviewId: text(item?.review_id),
      label: text(item?.label),
      summary: text(item?.summary),
      method: text(item?.method),
      status: text(item?.status) || 'unknown',
      causalClaim: item?.causal_claim === true,
      observations: array(item?.observations).map(observation => ({
        evidenceId: text(observation?.evidence_id),
        businessDate: text(observation?.business_date),
        correct: typeof observation?.correct === 'boolean' ? observation.correct : null,
      })),
    })),
  }
}

export function buildGoalScopePayload({ expectedRevision, concepts }) {
  return {
    expected_revision: expectedRevision,
    concepts: array(concepts).map(item => ({
      concept_id: text(item?.conceptId),
      label: text(item?.label),
    })).filter(item => item.concept_id && item.label),
  }
}

export function collectConceptOptions(review, documentId = '') {
  const byKey = new Map()
  const add = (item, sourceDocumentId) => {
    const conceptId = text(item?.conceptId)
    const label = text(item?.label)
    const optionDocumentId = text(sourceDocumentId)
    if (!conceptId || !label || (documentId && optionDocumentId !== documentId)) return
    const key = `${optionDocumentId}\u0000${conceptId}`
    if (!byKey.has(key)) byKey.set(key, { conceptId, label, documentId: optionDocumentId })
  }

  array(review?.goals).forEach(goal => {
    if (!goal?.boundScope) return
    goal.boundScope.concepts.forEach(item => add(item, goal.boundScope.documentId))
  })
  array(review?.recentEvidence).forEach(item => {
    if (item.attributionStatus !== 'verified') return
    add({ conceptId: item.conceptId, label: item.conceptLabel }, item.documentId)
  })
  return [...byKey.values()]
}

export function buildPrerequisitePracticeIntent(suggestion) {
  if (suggestion?.status !== 'accepted') return null
  const documentId = text(suggestion.documentId)
  const prerequisite = text(suggestion.prerequisite?.label)
  const dependent = text(suggestion.dependent?.label)
  if (!documentId || !prerequisite) return null
  return {
    documentId,
    prompt: dependent
      ? `请用一道新情境题检查我对「${prerequisite}」的理解，说明它与「${dependent}」的关系。这个先修微测可以跳过。`
      : `请用一道新情境题检查我对「${prerequisite}」的理解。这个先修微测可以跳过。`,
    mode: 'guide',
    action: 'practice',
    count: 1,
  }
}
