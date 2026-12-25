from pydantic import BaseModel, Field, PrivateAttr

class Quiz(BaseModel):
    document_id: str
    filename: str
    chunks: int
    status: str

class QuizRequest(BaseModel):
    document_id: str
    count: int
    description: str
    difficulty: str #easy/medium/hard
    type: str #choice/true_false/short_answer

class Question(BaseModel):
    question: str
    options: list[str] | None = None
    answer: str
    explanation: str
    source: str
    type: str = "choice"    # choice / true_false / short_answer


class QuizConceptTarget(BaseModel):
    """Provider claim that becomes usable only after server-side chunk verification."""

    question_index: int = Field(ge=0)
    target_point: str = Field(min_length=1, max_length=120)


class QuizResponse(BaseModel):
    questions: list[Question]
    # This remains server-only.  ``services.quiz_concepts`` replaces provider
    # claims with the verified subset before any caller may consume them.
    concept_targets: list[QuizConceptTarget] = Field(default_factory=list, exclude=True)
    _concept_targets_verified: bool = PrivateAttr(default=False)

class ReviewResult(BaseModel):
    passed: bool
    reason: str
