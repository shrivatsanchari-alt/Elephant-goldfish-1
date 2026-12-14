import json
from pathlib import Path
from typing import Any

from google.adk.workflows import END, START, Edge, JoinNode, Workflow, WorkflowContext, node

from .agents import (
    antagonistic_goldfish,
    clinician_arbitrator,
    comprehension_goldfish,
    elephant_synthesizer,
    intake_guard_agent,
    readiness_goldfish,
)


# ---------------------------------------------------------------------------
# Deterministic Graph Nodes & Routing Predicates
# ---------------------------------------------------------------------------

@node(name="phi_gate")
def phi_gate_node(ctx: WorkflowContext) -> dict[str, Any]:
    """Deterministic safety gate: halts workflow if Intake Guard detected PHI."""
    intake = ctx.state.get("intake_result", {})
    if isinstance(intake, str):
        intake = json.loads(intake)

    has_phi = bool(intake.get("contains_potential_phi", False))
    ctx.state["phi_blocked"] = has_phi
    if has_phi:
        return {
            "status": "BLOCKED_PHI",
            "flagged_items": intake.get("flagged_items", []),
            "message": "Remove patient identifiers before running literature synthesis.",
        }
    return {"status": "CLEAR"}


@node(name="compile_goldfish_panel")
def compile_goldfish_panel_node(ctx: WorkflowContext) -> dict[str, Any]:
    """
    Runs immediately after the JoinNode barrier. Packages the three isolated
    Goldfish outputs into one structured panel and computes quick risk flags.
    """
    comp_report = ctx.state.get("comprehension_report", "")
    antag = ctx.state.get("antagonistic_audit", {})
    ready = ctx.state.get("readiness_audit", {})

    if isinstance(antag, str):
        antag = json.loads(antag)
    if isinstance(ready, str):
        ready = json.loads(ready)

    critical_count = sum(
        1 for obj in antag.get("objections", []) if obj.get("severity") == "CRITICAL"
    )
    panel = {
        "revision_cycle": ctx.state.get("revision_cycle", 0),
        "readiness_verdict": ready.get("verdict", "NO_GO"),
        "critical_objection_count": critical_count,
        "evidence_fidelity": antag.get("evidence_fidelity_verdict", "UNKNOWN"),
        "comprehension_report": comp_report,
        "antagonistic_audit": antag,
        "readiness_audit": ready,
    }
    ctx.state["goldfish_panel"] = panel
    return panel


@node(name="export_final_brief")
def export_final_brief_node(ctx: WorkflowContext) -> dict[str, Any]:
    """Writes the clinician-approved Clinical Treatment Brief to disk."""
    brief = str(ctx.state.get("treatment_brief", ""))
    out_path = Path("final_treatment_brief.md")
    out_path.write_text(brief, encoding="utf-8")
    return {
        "status": "APPROVED",
        "saved_to": str(out_path.resolve()),
        "revision_cycles_completed": ctx.state.get("revision_cycle", 0),
    }


def is_phi_clear(ctx: WorkflowContext) -> bool:
    return not bool(ctx.state.get("phi_blocked", False))


def is_phi_blocked(ctx: WorkflowContext) -> bool:
    return bool(ctx.state.get("phi_blocked", False))


def is_brief_drafted(ctx: WorkflowContext) -> bool:
    return bool(ctx.state.get("brief_ready", False))


def is_still_debating(ctx: WorkflowContext) -> bool:
    return not bool(ctx.state.get("brief_ready", False))


def is_intake_needed(ctx: WorkflowContext) -> bool:
    return "intake_result" not in ctx.state


def is_intake_done(ctx: WorkflowContext) -> bool:
    return "intake_result" in ctx.state


def clinician_approved(ctx: WorkflowContext) -> bool:
    return ctx.state.get("clinician_decision") == "approve"


def clinician_requested_revision(ctx: WorkflowContext) -> bool:
    return ctx.state.get("clinician_decision") == "revise"


# ---------------------------------------------------------------------------
# JoinNode Barrier for the 3 Parallel Goldfish Branches
# ---------------------------------------------------------------------------

goldfish_join = JoinNode(
    name="goldfish_join",
    description="Barrier node awaiting all three isolated Goldfish reviews.",
)


# ---------------------------------------------------------------------------
# Complete ADK 2.0 Graph Workflow
# ---------------------------------------------------------------------------

em_egm_workflow = Workflow(
    name="emergency_medicine_egm_workflow",
    description=(
        "Elephant-Goldfish multi-agent Emergency Medicine workflow with stateful "
        "debate, parallel zero-memory Goldfish fan-out, JoinNode convergence, "
        "and clinician-in-the-loop arbitration."
    ),
    edges=[
        Edge(source=START, target=intake_guard_agent, condition=is_intake_needed),
        Edge(source=START, target=elephant_synthesizer, condition=is_intake_done),

        Edge(source=intake_guard_agent, target=phi_gate_node),
        Edge(source=phi_gate_node, target=END, condition=is_phi_blocked),
        Edge(source=phi_gate_node, target=elephant_synthesizer, condition=is_phi_clear),

        Edge(source=elephant_synthesizer, target=END, condition=is_still_debating),

        Edge(source=elephant_synthesizer, target=comprehension_goldfish, condition=is_brief_drafted),
        Edge(source=elephant_synthesizer, target=antagonistic_goldfish, condition=is_brief_drafted),
        Edge(source=elephant_synthesizer, target=readiness_goldfish, condition=is_brief_drafted),

        Edge(source=comprehension_goldfish, target=goldfish_join),
        Edge(source=antagonistic_goldfish, target=goldfish_join),
        Edge(source=readiness_goldfish, target=goldfish_join),

        Edge(source=goldfish_join, target=compile_goldfish_panel_node),
        Edge(source=compile_goldfish_panel_node, target=clinician_arbitrator),

        Edge(
            source=clinician_arbitrator,
            target=elephant_synthesizer,
            condition=clinician_requested_revision,
        ),
        Edge(
            source=clinician_arbitrator,
            target=export_final_brief_node,
            condition=clinician_approved,
        ),
        Edge(source=export_final_brief_node, target=END),
    ],
)

# Standard ADK discovery symbol for `adk web` and `adk run`
root_agent = em_egm_workflow
