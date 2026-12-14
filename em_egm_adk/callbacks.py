from typing import Optional

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types


async def attach_source_pdfs(
    callback_context: CallbackContext,
    llm_request: LlmRequest,
) -> Optional[LlmResponse]:
    """
    before_model_callback: Loads uploaded PDF articles from ADK's ArtifactService
    (production) or deterministic trial excerpts from state (evaluation) and attaches
    them ONLY to elephant_synthesizer and antagonistic_goldfish.
    """
    source_parts: list[types.Part] = []

    # Production path: load real PDFs from ArtifactService
    for fname in callback_context.state.get("article_filenames", []):
        artifact = await callback_context.load_artifact(filename=fname)
        if artifact is not None:
            source_parts.append(artifact)

    # Evaluation path: attach deterministic ground-truth trial excerpts
    eval_excerpts: str = callback_context.state.get("eval_source_excerpts", "")
    if eval_excerpts:
        source_parts.append(
            types.Part.from_text(
                text=f"=== ATTACHED PRIMARY LITERATURE EXCERPTS ===\n{eval_excerpts}"
            )
        )

    if not source_parts:
        return None

    # Ensure a user Content container exists even under include_contents="none"
    if not llm_request.contents:
        llm_request.contents.append(types.Content(role="user", parts=[]))

    target_content = llm_request.contents[-1]
    if target_content.parts is None:
        target_content.parts = []

    # Prepend primary literature ahead of the text prompt
    target_content.parts = [*source_parts, *target_content.parts]
    return None


def detect_drafted_brief(callback_context: CallbackContext) -> Optional[types.Content]:
    """
    after_agent_callback on elephant_synthesizer:
    Detects whether the Elephant emitted a complete 4-section Clinical Treatment Brief
    so the graph knows whether to fan out to the Goldfish panel or stay in debate mode.
    """
    brief_text: str = str(callback_context.state.get("treatment_brief", ""))
    required_headers = (
        "## 1. Clinical Problem",
        "## 2. Evidence-Backed Treatment Plan",
        "## 3. Alternatives Considered and Rejected",
        "## 4. Contraindications",
    )
    is_complete = all(header in brief_text for header in required_headers)
    callback_context.state["brief_ready"] = is_complete

    # Clear prior revision directive once the Elephant has consumed it
    if is_complete and callback_context.state.get("clinician_decision") == "revise":
        callback_context.state["clinician_decision"] = "pending_review"

    return None
