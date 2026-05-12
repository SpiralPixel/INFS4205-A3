from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class MacroNote(BaseModel):
    id: str
    title: str
    text: str
    tags: list[str] = Field(default_factory=list)


class ScreenshotCase(BaseModel):
    id: str
    image_path: str
    caption: str
    tags: list[str] = Field(default_factory=list)
    recommended_action: str
    rationale: str


class RetrievedEvidence(BaseModel):
    id: str
    source_type: Literal["macro_note", "screenshot_case"]
    text: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class ScreenshotFacts(BaseModel):
    case_id: str | None = None
    caption: str | None = None
    location: str | None = None
    player_role: str | None = None
    health_state: Literal["high", "medium", "low", "unknown"] = "unknown"
    objective_context: str | None = None
    risk_notes: list[str] = Field(default_factory=list)
    confidence: dict[str, float] = Field(default_factory=dict)


class UserMemory(BaseModel):
    preferred_style: str | None = None
    main_roles: list[str] = Field(default_factory=list)
    champion_pool: list[str] = Field(default_factory=list)
    common_mistakes: list[str] = Field(default_factory=list)
    coaching_preference: str = "short actionable advice"


class CoachState(BaseModel):
    question: str
    variant: str = "final"
    case_id: str | None = None
    image_path: str | None = None
    memory: UserMemory = Field(default_factory=UserMemory)
    screenshot_facts: ScreenshotFacts = Field(default_factory=ScreenshotFacts)
    evidence: list[RetrievedEvidence] = Field(default_factory=list)
    draft_answer: str | None = None
    verifier_notes: list[str] = Field(default_factory=list)
    final_answer: str | None = None
