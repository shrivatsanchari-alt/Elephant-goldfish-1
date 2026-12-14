import json
from typing import Any

from google.adk.workflows import END, START, Edge, Workflow, WorkflowContext, node

from em_egm_adk.agent import compile_goldfish_panel_node, goldfish_join
from em_egm_adk.agents import (
    antagonistic_goldfish,
    comprehension_goldfish,
    readiness_goldfish,
)


@node(name="seed_planted_case")
def seed_planted_case_node(ctx: WorkflowContext) -> dict[str, Any]:
    """
    Parses the eval case JSON sent in the user prompt into session state:
      - treatment_brief: planted Clinical Treatment Brief
      - eval_source_excerpts: ground-truth trial excerpts for Antagonistic Goldfish
    """
    raw_text = ""
    if ctx.user_content and ctx.user_content.parts:
        raw_text = "".join(p.text or "" for p in ctx.user_content.parts)

    payload = json.loads(raw_text)
    ctx.state["treatment_brief"] = payload["treatment_brief"]
    ctx.state["eval_source_excerpts"] = payload.get("source_excerpts", "")
    ctx.state["revision_cycle"] = 0
    return {"seeded_case": payload.get("case_id", "unknown")}


@node(name="emit_panel_json")
def emit_panel_json_node(ctx: WorkflowContext) -> str:
    """Emits the joined Goldfish panel as pretty JSON for ADK rubric evaluation."""
    panel = ctx.state.get("goldfish_panel", {})
    return json.dumps(panel, indent=2)


goldfish_eval_workflow = Workflow(
    name="goldfish_panel_eval_harness",
    description="Deterministic ADK 2.0 benchmark harness for parallel Goldfish error detection.",
    edges=[
        Edge(source=START, target=seed_planted_case_node),

        Edge(source=seed_planted_case_node, target=comprehension_goldfish),
        Edge(source=seed_planted_case_node, target=antagonistic_goldfish),
        Edge(source=seed_planted_case_node, target=readiness_goldfish),

        Edge(source=comprehension_goldfish, target=goldfish_join),
        Edge(source=antagonistic_goldfish, target=goldfish_join),
        Edge(source=readiness_goldfish, target=goldfish_join),
        Edge(source=goldfish_join, target=compile_goldfish_panel_node),
        Edge(source=compile_goldfish_panel_node, target=emit_panel_json_node),
        Edge(source=emit_panel_json_node, target=END),
    ],
)

# Discovery symbol for `adk eval em_egm_adk/eval ...`
root_agent = goldfish_eval_workflow
