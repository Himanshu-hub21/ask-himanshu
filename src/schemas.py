
from enum import Enum

from pydantic import BaseModel, Field, ConfigDict


class ResponseCategory(str, Enum):

    PROFESSIONAL_SUMMARY = "professional_summary"
    WORK_EXPERIENCE = "work_experience"
    TECHNICAL_SKILLS = "technical_skills"
    PROJECTS = "projects"
    EDUCATION = "education"
    CERTIFICATIONS = "certifications"
    ACHIEVEMENTS = "achievements"
    RESEARCH = "research"
    CONTACT = "contact"
    GENERAL = "general"
    OUT_OF_SCOPE = "out_of_scope"
    PRIVACY = "privacy"


class LLMResponse(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True
    )

    answer: str = Field(min_length=1)

    category: ResponseCategory

    is_answerable: bool

    key_points: list[str] = Field(
        default_factory=list,
        max_length=5
    )

    source_ids: list[str] = Field(
        default_factory=list,
        max_length=10
    )

    suggested_questions: list[str] = Field(
        default_factory=list,
        max_length=3
    )


class LLMUsage(BaseModel):

    prompt_tokens: int = Field(default=0, ge=0)

    completion_tokens: int = Field(default=0, ge=0)

    total_tokens: int = Field(default=0, ge=0)

    latency_seconds: float = Field(default=0.0, ge=0)

    fallback_used: bool = False

    attempt_count: int = Field(
        default=1,
        ge=1
    )

    model: str


class LLMResult(BaseModel):

    response: LLMResponse

    usage: LLMUsage
