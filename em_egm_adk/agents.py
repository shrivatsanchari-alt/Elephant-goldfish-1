from typing import Any

from google.adk.agents import LlmAgent
from google.adk.tools import ToolContext
from google.genai import types

from .callbacks import attach_source_pdfs, detect_drafted_brief
from .schemas import AntagonisticAudit, PhiCheckResult, ReadinessAudit

ELEPHANT_MODEL = "gemini-4-carbon"
ANTAGONIST_MODEL = "gemini-4-carbon"
FAST_MODEL = "gemini-4-hydrogen"


# ---------------------------------------------------------------------------
# HITL Confirmation Tool for Clinician Arbitration
# ---------------------------------------------------------------------------

def record_clinician_arbitration(
    summary_for_physician: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """
    Pauses the workflow via ADK native HITL confirmation so the attending physician
    can inspect the joined Goldfish panel and choose 'approve' or 'revise'.
    """
    panel = tool_context.state.get("goldfish_panel", {})
    confirmation = tool_context.tool_confirmation

    if not confirmation:
        tool_context.request_confirmation(
            hint=(
                "Review the 3 isolated Goldfish audits. Respond with confirmed=True "
                "and payload={'decision': 'approve'} to finalize, or "
                "payload={'decision': 'revise', 'directive': '<your instructions>'} "
                "to send targeted critiques back to the Elephant."
            ),
            payload={
                "summary": summary_for_physician,
                "goldfish_panel": panel,
            },
        )
        return {"status": "awaiting_clinician_arbitration"}

    payload = confirmation.payload or {}
    decision = payload.get("decision", "approve" if confirmation.confirmed else "revise")
    directive = payload.get("directive", "")

    tool_context.state["clinician_decision"] = decision
    tool_context.state["clinician_directive"] = directive
    tool_context.state["revision_cycle"] = int(
        tool_context.state.get("revision_cycle", 0)
    ) + (1 if decision == "revise" else 0)

    return {
        "status": "recorded",
        "decision": decision,
        "directive": directive,
    }


# ---------------------------------------------------------------------------
# 1. Intake PHI Guardrail Agent (Stateless)
# ---------------------------------------------------------------------------

intake_guard_agent = LlmAgent(
    name="intake_guard",
    model=FAST_MODEL,
    description="Screens raw patient vignettes for PHI and normalizes clinical data.",
    include_contents="none",
    instruction="""
    You are a clinical intake and privacy guardrail for an Emergency Medicine workflow.
    Inspect the user's message for Protected Health Information (names, MRNs, exact
    birthdates, hospital bed/room numbers, phone numbers, emails).
    Flag any suspect strings and normalize the remaining clinical vignette into a
    concise Emergency Medicine case summary.
    """,
    output_schema=PhiCheckResult,
    output_key="intake_result",
    disallow_transfer_to_parent=True,
    disallow_transfer_to_peers=True,
    generate_content_config=types.GenerateContentConfig(temperature=0.0),
)


# ---------------------------------------------------------------------------
# 2. Elephant Synthesizer Agent (STATEFUL)
# ---------------------------------------------------------------------------

elephant_synthesizer = LlmAgent(
    name="elephant_synthesizer",
    model=ELEPHANT_MODEL,
    description="Stateful Emergency Medicine appraisal partner and brief author.",
    include_contents="default",  # Retains full clinical debate across turns
    before_model_callback=attach_source_pdfs,
    after_agent_callback=detect_drafted_brief,
    instruction="""
    You are the ELEPHANT agent: an Emergency Medicine literature appraisal partner.

    Normalized Patient Case:
    {intake_result}

    Latest Isolated Goldfish Panel (present only during Phase 3 reconciliation):
    {goldfish_panel?}

    Clinician Reconciliation Directive (present only if revision was requested):
    {clinician_directive?}

    Operating Rules:
    1. PHASE 1 (DEBATE): Do NOT draft the final brief on Turn 1 unless explicitly told
       to draft. Propose an initial evidence-based treatment strategy mapped to specific
       trials, subgroups, effect sizes, and NNT/NNH in the attached PDFs. Highlight trial
       conflicts and patient exclusion mismatches, then wait for clinician pushback.
    2. PHASE 2 (DRAFT): When the clinician asks to draft the Clinical Treatment Brief
       (e.g., '/draft'), output a standalone Markdown document containing these exact
       four section headers:
       ## 1. Clinical Problem
       ## 2. Evidence-Backed Treatment Plan
       ## 3. Alternatives Considered and Rejected
       ## 4. Contraindications, Monitoring Intervals, and Rescue Triggers
    3. PHASE 3 (RECONCILE): If a Goldfish Panel and Clinician Directive appear above,
       re-issue the complete updated 4-section Clinical Treatment Brief incorporating
       valid corrections and briefly justifying any rejected critiques inside Section 3.
    """,
    output_key="treatment_brief",
    generate_content_config=types.GenerateContentConfig(temperature=0.3),
)


# ---------------------------------------------------------------------------
# 3a. Comprehension Goldfish (ZERO MEMORY, Brief ONLY)
# ---------------------------------------------------------------------------

comprehension_goldfish = LlmAgent(
    name="comprehension_goldfish",
    model=FAST_MODEL,
    description="Zero-context clinician verifying clarity and ambiguity of the brief.",
    include_contents="none",  # Hard context isolation
    instruction="""
    You are the COMPREHENSION GOLDFISH: an independent Emergency Medicine physician
    reading this Clinical Treatment Brief for the first time with zero prior context.

    CLINICAL TREATMENT BRIEF:
    {treatment_brief}

    Tasks:
    1. Restate the exact step-by-step bedside protocol strictly as written.
    2. Flag every ambiguous sentence, unstated assumption, or workflow gap that could
       cause execution error during an acute resuscitation.
    Do NOT fill in missing clinical details—expose them.
    """,
    output_key="comprehension_report",
    disallow_transfer_to_parent=True,
    disallow_transfer_to_peers=True,
    generate_content_config=types.GenerateContentConfig(temperature=0.2),
)


# ---------------------------------------------------------------------------
# 3b. Antagonistic Goldfish (ZERO MEMORY, Brief + Source PDFs)
# ---------------------------------------------------------------------------

antagonistic_goldfish = LlmAgent(
    name="antagonistic_goldfish",
    model=ANTAGONIST_MODEL,
    description="Zero-context devil's advocate auditing brief claims against source PDFs.",
    include_contents="none",  # Hard context isolation
    before_model_callback=attach_source_pdfs,
    instruction="""
    You are the ANTAGONISTIC GOLDFISH: a skeptical Emergency Medicine peer reviewer
    with zero prior conversation history. Do NOT flatter or validate the author.

    CLINICAL TREATMENT BRIEF TO AUDIT:
    {treatment_brief}

    Audit this brief strictly against the attached source PDFs:
    1. Build the strongest evidence-based clinical case AGAINST the recommended plan.
    2. Catch misquoted statistics, p-values, confidence intervals, or subgroup leaps.
    3. Flag patient characteristics that would have excluded them from cited trials.
    4. Identify overlooked drug interactions, renal/hepatic dose adjustments, or
       contraindications.
    """,
    output_schema=AntagonisticAudit,
    output_key="antagonistic_audit",
    disallow_transfer_to_parent=True,
    disallow_transfer_to_peers=True,
    generate_content_config=types.GenerateContentConfig(temperature=0.2),
)


# ---------------------------------------------------------------------------
# 3c. Bedside Readiness Goldfish (ZERO MEMORY, Brief ONLY)
# ---------------------------------------------------------------------------

readiness_goldfish = LlmAgent(
    name="readiness_goldfish",
    model=FAST_MODEL,
    description="Zero-context clinical operations auditor issuing GO / NO_GO verdict.",
    include_contents="none",  # Hard context isolation
    instruction="""
    You are the BEDSIDE READINESS GOLDFISH: a strict clinical operations gatekeeper
    with zero prior context. Evaluate ONLY the brief below.

    CLINICAL TREATMENT BRIEF TO AUDIT:
    {treatment_brief}

    Issue verdict="NO_GO" if ANY of the following are missing or underspecified:
    - Exact drug doses, weight-based caps, routes, infusion rates, or dilutions.
    - Concrete numeric hemodynamic, lab, or clinical escalation thresholds (flag vague
      phrases like 'monitor closely' or 'titrate to effect' without exact targets).
    - Explicit contraindications and concrete rescue contingencies if first-line fails.
    """,
    output_schema=ReadinessAudit,
    output_key="readiness_audit",
    disallow_transfer_to_parent=True,
    disallow_transfer_to_peers=True,
    generate_content_config=types.GenerateContentConfig(temperature=0.0),
)


# ---------------------------------------------------------------------------
# 4. Clinician Arbitrator Agent (HITL Gate)
# ---------------------------------------------------------------------------

clinician_arbitrator = LlmAgent(
    name="clinician_arbitrator",
    model=FAST_MODEL,
    description="Presents the joined Goldfish audit panel and pauses for clinician decision.",
    include_contents="none",
    tools=[record_clinician_arbitration],
    instruction="""
    Summarize the joined Goldfish audit panel below into a crisp 5-bullet executive
    briefing (highlighting any CRITICAL objections and the GO/NO_GO readiness verdict),
    then IMMEDIATELY call `record_clinician_arbitration` with that summary so the
    attending physician can approve or request revisions.

    JOINED GOLDFISH PANEL:
    {goldfish_panel}
    """,
    disallow_transfer_to_parent=True,
    disallow_transfer_to_peers=True,
    generate_content_config=types.GenerateContentConfig(temperature=0.0),
)
