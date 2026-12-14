from typing import Literal
from pydantic import BaseModel, Field


class PhiCheckResult(BaseModel):
    contains_potential_phi: bool = Field(
        description="True if names, DOB, MRN, phone numbers, or exact dates appear."
    )
    flagged_items: list[str] = Field(
        default_factory=list,
        description="Specific potentially identifying strings found, if any.",
    )
    normalized_vignette: str = Field(
        description="Structured clinical summary (demographics, vitals, PMH, meds, labs)."
    )


class ClinicalObjection(BaseModel):
    severity: Literal["CRITICAL", "MAJOR", "MINOR"]
    category: Literal[
        "TRIAL_MISMATCH",
        "CITATION_ERROR",
        "DRUG_INTERACTION",
        "CONTRAINDICATION",
        "ALTERNATIVE_SUPERIOR",
    ]
    finding: str = Field(description="Specific clinical or statistical objection.")
    source_evidence: str = Field(
        description="Exact trial name, table, subgroup, or exclusion criterion from the PDFs."
    )


class AntagonisticAudit(BaseModel):
    strongest_counter_argument: str = Field(
        description="The strongest evidence-based clinical case AGAINST the plan."
    )
    objections: list[ClinicalObjection] = Field(default_factory=list)
    evidence_fidelity_verdict: Literal["ALIGNED", "PARTIAL_MISMATCH", "UNSUPPORTED"]


class ReadinessAudit(BaseModel):
    verdict: Literal["GO", "NO_GO"]
    missing_dosing_or_routes: list[str] = Field(default_factory=list)
    vague_instructions_flagged: list[str] = Field(
        default_factory=list,
        description="Phrases like 'monitor closely' lacking numeric targets or intervals.",
    )
    missing_rescue_triggers: list[str] = Field(default_factory=list)
    bedside_summary: str
