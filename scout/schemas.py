"""Pydantic models.

Two kinds live here:
  * LLM output schemas - what we ask Gemini to return via structured output
    (IntakeAssessment, SearchPlan, BatchSkills, BriefDraft).
  * The final MarketBrief - assembled by code from the LLM draft plus numbers
    computed in Python, so every number in it traces back to postings.
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

ADZUNA_COUNTRIES = Literal[
    "gb", "us", "at", "au", "be", "br", "ca", "ch", "de", "es",
    "fr", "in", "it", "mx", "nl", "nz", "pl", "sg", "za",
]


# ---------------------------------------------------------------- intake ----
class HiringRequest(BaseModel):
    """The normalised hiring request the rest of the graph works from."""

    role: str = Field(description="Specific job title to research, e.g. 'Software Engineer'.")
    location: str = Field(description="City or region as the user means it, e.g. 'Bangalore', 'Austin, Texas', or '' for whole country.")
    country: ADZUNA_COUNTRIES = Field(description="Adzuna country code for the location.")
    seniority: Optional[str] = Field(default=None, description="e.g. junior, mid, senior, lead. None if not specified.")
    work_mode: Optional[Literal["remote", "hybrid", "on-site"]] = Field(default=None)
    currency: Optional[str] = Field(default=None, description="ISO currency the user wants pay reported in, if they said so.")


class IntakeAssessment(BaseModel):
    """LLM verdict on whether the request is specific enough to search."""

    request: HiringRequest
    is_clear: bool = Field(description="True if role and location are specific enough to run a meaningful job search.")
    questions: list[str] = Field(default_factory=list, max_length=3, description="1-3 targeted questions, only if not clear.")
    assumptions: list[str] = Field(default_factory=list, description="Interpretations made without asking the user.")


# ------------------------------------------------------------------ plan ----
class SearchPlan(BaseModel):
    title_variants: list[str] = Field(min_length=1, max_length=5, description="Job-title search phrases, most specific first.")
    location: str = Field(description="Adzuna 'where' value; '' means the whole country.")
    broader_location: str = Field(default="", description="A wider 'where' to fall back to if too few postings ('' = whole country).")
    generic_title: str = Field(default="", description="A broader title to add if too few postings, e.g. 'welder' for 'underwater welder'.")
    country: ADZUNA_COUNTRIES
    max_days_old: int = Field(default=30, ge=1, le=180)
    target_postings: int = Field(default=150, ge=20, le=400)
    relevance_keywords: list[str] = Field(min_length=1, description="Lower-case words; a posting title must contain one to count as relevant.")

    @field_validator("relevance_keywords")
    @classmethod
    def _lower(cls, v: list[str]) -> list[str]:
        return [k.lower().strip() for k in v if k.strip()]


# -------------------------------------------------------------- analysis ----
class PostingSkills(BaseModel):
    posting_id: str
    skills: list[str] = Field(default_factory=list, description="Canonical skill names explicitly mentioned in the posting.")


class BatchSkills(BaseModel):
    postings: list[PostingSkills]


# ------------------------------------------------------------------ brief ----
Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]


class DraftInsight(BaseModel):
    evidence_key: str = Field(description="Key of the evidence item this finding is based on. Must be one of the provided keys.")
    finding: str = Field(description="One sentence. Only use numbers that appear in that evidence item.")


class DraftRecommendations(BaseModel):
    job_title: str
    lead_skills: list[str] = Field(min_length=1, max_length=6)
    rationale: str


class DraftOutlook(BaseModel):
    rating: Outlook
    reason: str = Field(description="One line.")


class BriefDraft(BaseModel):
    """What the LLM writes. Numbers/confidence are re-attached by code."""

    summary: str = Field(description="2-3 sentences on the market for this role and location.")
    insights: list[DraftInsight] = Field(min_length=3, max_length=8)
    recommendations: DraftRecommendations
    hiring_outlook: DraftOutlook


class Insight(BaseModel):
    finding: str
    confidence: Confidence
    postings_count: int = Field(description="Number of postings behind this finding.")
    evidence_key: str
    sample_posting_ids: list[str] = Field(default_factory=list)


class SalaryBand(BaseModel):
    currency: str
    period: Literal["year"] = "year"
    low: Optional[float] = None
    median: Optional[float] = None
    high: Optional[float] = None
    based_on_postings: int = 0
    note: str = ""


class Recommendations(BaseModel):
    job_title: str
    salary_band: SalaryBand
    lead_skills: list[str]
    rationale: str


class QA(BaseModel):
    questions: list[str]
    answer: str


class RunNotes(BaseModel):
    questions_asked: list[QA] = Field(default_factory=list)
    postings_analysed: int = 0
    fetch_attempts: int = 0
    queries_run: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    role: str
    location: str
    generated_at: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: DraftOutlook
    run_notes: RunNotes
