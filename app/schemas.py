"""Typed contracts shared by agents, guardrails and the browser API."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DimensionName = Literal["evidence", "depth", "structure", "credibility"]

DIMENSION_META: dict[str, dict[str, str]] = {
    "evidence": {
        "label": "证据与结果",
        "short": "证据",
        "question": "有没有讲清楚具体做法、个人贡献和可核验的结果？",
    },
    "depth": {
        "label": "技术深度与取舍",
        "short": "深度",
        "question": "能不能说出原理、选择与放弃的理由，以及边界和失败处理？",
    },
    "structure": {
        "label": "结构逻辑",
        "short": "结构",
        "question": "是否结论先行、层次清楚，追问后仍然围绕主线？",
    },
    "credibility": {
        "label": "可信度与边界",
        "short": "可信",
        "question": "是否明确个人贡献、适用条件与不确定性，不把猜测说成事实？",
    },
}
DIMENSION_KEYS = tuple(DIMENSION_META.keys())
DIMENSION_ALIASES = {
    "evidence": "evidence", "证据与结果": "evidence", "证据": "evidence", "results": "evidence",
    "depth": "depth", "技术深度与取舍": "depth", "技术深度": "depth", "取舍": "depth",
    "structure": "structure", "结构逻辑": "structure", "结构": "structure", "logic": "structure",
    "credibility": "credibility", "可信度与边界": "credibility", "可信度": "credibility", "边界": "credibility",
}


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


class ProfileAnalysis(StrictModel):
    role_title: str = Field(min_length=2, max_length=80)
    role_summary: str = Field(min_length=6, max_length=240)
    must_have: list[str] = Field(min_length=2, max_length=6)
    candidate_highlights: list[str] = Field(min_length=1, max_length=6)
    project_anchors: list[str] = Field(min_length=1, max_length=6)
    evidence_gaps: list[str] = Field(min_length=1, max_length=6)
    focus_areas: list[str] = Field(min_length=3, max_length=6)


class CompetencyTarget(StrictModel):
    """One capability branch in the adaptive interview design tree."""
    label: str = Field(min_length=2, max_length=30)
    description: str = Field(min_length=4, max_length=140)
    evidence_targets: list[str] = Field(min_length=1, max_length=4)
    priority: Literal["high", "normal"] = "normal"

    @field_validator("evidence_targets")
    @classmethod
    def _bounded_targets(cls, values: list[str]) -> list[str]:
        cleaned = [str(v).strip() for v in values if str(v).strip()]
        if not cleaned:
            raise ValueError("evidence_targets must contain at least one item")
        return cleaned[:4]


class AdaptiveProfileAnalysis(ProfileAnalysis):
    competencies: list[CompetencyTarget] = Field(min_length=3, max_length=5)


class DimensionEvaluation(StrictModel):
    dimension: DimensionName
    score: int = Field(ge=1, le=5)
    reason: str = Field(min_length=2, max_length=300)
    evidence_quote: str = Field(default="", max_length=400)
    evidence_verified: bool = False

    @field_validator("dimension", mode="before")
    @classmethod
    def _dimension_alias(cls, value: object) -> object:
        if isinstance(value, str):
            key = value.strip().lower()
            return DIMENSION_ALIASES.get(key, DIMENSION_ALIASES.get(value.strip(), value))
        return value

    @field_validator("evidence_quote", mode="before")
    @classmethod
    def _quote_text(cls, value: object) -> str:
        return "" if value is None else str(value).strip()


class EvaluatorOutput(StrictModel):
    dimensions: list[DimensionEvaluation] = Field(min_length=4, max_length=4)
    needs_followup: bool
    followup_focus: str = Field(default="", max_length=120)
    top_gap: str = Field(min_length=2, max_length=180)
    answer_summary: str = Field(min_length=2, max_length=180)
    next_focus: str = Field(default="", max_length=120)

    @model_validator(mode="after")
    def _all_dimensions_once(self) -> "EvaluatorOutput":
        seen = [d.dimension for d in self.dimensions]
        if len(set(seen)) != 4 or set(seen) != set(DIMENSION_KEYS):
            raise ValueError("dimensions must contain evidence, depth, structure and credibility exactly once")
        return self


class AdaptiveClaimDraft(StrictModel):
    competency_id: str = Field(min_length=1, max_length=40)
    claim: str = Field(min_length=2, max_length=160)
    quote: str = Field(default="", max_length=400)
    strength: int = Field(ge=0, le=3)
    missing: str = Field(default="", max_length=160)


class AdaptiveContradictionDraft(StrictModel):
    prior_evidence_id: str = Field(min_length=1, max_length=40)
    current_quote: str = Field(min_length=2, max_length=400)
    description: str = Field(min_length=2, max_length=180)


class AdaptiveEvaluatorOutput(StrictModel):
    dimensions: list[DimensionEvaluation] = Field(min_length=4, max_length=4)
    claims: list[AdaptiveClaimDraft] = Field(default_factory=list, max_length=6)
    contradictions: list[AdaptiveContradictionDraft] = Field(default_factory=list, max_length=3)
    top_gap: str = Field(min_length=2, max_length=180)
    answer_summary: str = Field(min_length=2, max_length=180)
    next_focus: str = Field(default="", max_length=120)

    @model_validator(mode="after")
    def _all_dimensions_once_adaptive(self) -> "AdaptiveEvaluatorOutput":
        seen = [d.dimension for d in self.dimensions]
        if len(set(seen)) != 4 or set(seen) != set(DIMENSION_KEYS):
            raise ValueError("dimensions must contain evidence, depth, structure and credibility exactly once")
        return self


PlannerAction = Literal["probe_followup", "next_question", "switch_competency", "raise_difficulty", "wrap_up"]


class PlannerDecision(StrictModel):
    action: PlannerAction
    target_competency_id: str = Field(default="", max_length=40)
    target_gap_id: str = Field(default="", max_length=40)
    question_goal: str = Field(min_length=2, max_length=160)
    difficulty: Literal["standard", "harder"] = "standard"
    reason: str = Field(min_length=2, max_length=220)
    evidence_refs: list[str] = Field(default_factory=list, max_length=6)


class InterviewerOutput(StrictModel):
    question: str = Field(min_length=4, max_length=360)
    competency: str = Field(min_length=2, max_length=60)
    probe_reason: str = Field(min_length=2, max_length=160)


class ImprovementLLM(StrictModel):
    title: str = Field(min_length=2, max_length=60)
    why: str = Field(min_length=4, max_length=240)
    next_action: str = Field(min_length=4, max_length=240)


class QuestionReviewLLM(StrictModel):
    main_index: int = Field(ge=1, le=5)
    headline: str = Field(min_length=2, max_length=80)
    main_gap: str = Field(min_length=2, max_length=260)
    better_answer: str = Field(default="", max_length=900)
    reference_answer: str = Field(default="", max_length=1600)


class CoachReportLLM(StrictModel):
    overall_summary: str = Field(min_length=8, max_length=500)
    strengths: list[str] = Field(min_length=1, max_length=5)
    priority_improvements: list[ImprovementLLM] = Field(min_length=1, max_length=5)
    question_reviews: list[QuestionReviewLLM] = Field(min_length=1, max_length=5)
    next_training_plan: list[str] = Field(min_length=1, max_length=5)

    @model_validator(mode="after")
    def _unique_indexes(self) -> "CoachReportLLM":
        indexes = [r.main_index for r in self.question_reviews]
        if len(indexes) != len(set(indexes)):
            raise ValueError("question_reviews.main_index must be unique")
        return self


class StartSessionRequest(BaseModel):
    jd_text: str = Field(min_length=30, max_length=8000)
    resume_text: str = Field(min_length=30, max_length=8000)

    @field_validator("jd_text", "resume_text")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        value = value.strip()
        if len(value) < 30:
            raise ValueError("内容太短，请至少粘贴 30 个字符，方便 Agent 理解上下文。")
        return value


class AnswerRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)

    @field_validator("text")
    @classmethod
    def _strip_answer(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("回答不能为空；如果暂时不会，可以点“跳过本题”。")
        return value
