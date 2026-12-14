import asyncio
import json
from pathlib import Path

from google.adk.artifacts import InMemoryArtifactService
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from em_egm_adk.agent import root_agent

APP_NAME = "em_egm_app"
USER_ID = "attending_em"
SESSION_ID = "case_pe_001"


async def ingest_pdfs_as_artifacts(
    artifact_service: InMemoryArtifactService,
    pdf_paths: list[str],
) -> list[str]:
    """Saves local PDF articles into ADK ArtifactService and returns their artifact names."""
    saved_names: list[str] = []
    for path_str in pdf_paths:
        path = Path(path_str)
        if not path.exists():
            print(f"[Warn] Skipping missing PDF: {path}")
            continue
        part = types.Part.from_bytes(
            data=path.read_bytes(),
            mime_type="application/pdf",
        )
        await artifact_service.save_artifact(
            app_name=APP_NAME,
            user_id=USER_ID,
            session_id=SESSION_ID,
            filename=path.name,
            artifact=part,
        )
        saved_names.append(path.name)
    return saved_names


async def run_turn(runner: Runner, content: types.Content):
    """Streams workflow events and captures any HITL confirmation request."""
    pending_confirmation = None

    async for event in runner.run_async(
        user_id=USER_ID,
        session_id=SESSION_ID,
        new_message=content,
    ):
        if event.content and event.content.parts:
            for part in event.content.parts:
                if part.text:
                    print(f"\n[{event.author}]\n{part.text}")
                if (
                    part.function_call
                    and part.function_call.name == "adk_request_confirmation"
                ):
                    pending_confirmation = part.function_call

    return pending_confirmation


async def main() -> None:
    session_service = InMemorySessionService()
    artifact_service = InMemoryArtifactService()

    pdf_files = sorted(str(p) for p in Path("articles").glob("*.pdf"))
    article_names = await ingest_pdfs_as_artifacts(artifact_service, pdf_files)
    print(f"[Ingest] Loaded {len(article_names)} PDF(s) from articles/: {article_names}")

    await session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=SESSION_ID,
        state={"article_filenames": article_names, "revision_cycle": 0},
    )

    runner = Runner(
        agent=root_agent,
        app_name=APP_NAME,
        session_service=session_service,
        artifact_service=artifact_service,
    )

    initial_vignette = (
        "68M presenting to ED with acute-onset dyspnea, BP 92/58, HR 118, SpO2 89% "
        "on RA, eGFR 34 mL/min, on apixaban 5 mg BID for AF. CTPA shows bilateral "
        "proximal PE with RV/LV ratio 1.3 and elevated troponin."
    )

    pending = await run_turn(
        runner,
        types.Content(role="user", parts=[types.Part.from_text(text=initial_vignette)]),
    )

    while True:
        if pending is not None:
            print("\n=== HITL ARBITRATION REQUIRED ===")
            print(json.dumps(pending.args, indent=2))
            choice = input("\nDecision ('approve' or 'revise'): ").strip().lower()
            directive = ""
            if choice == "revise":
                directive = input("Enter specific critiques for the Elephant: ").strip()

            resume_part = types.Part(
                function_response=types.FunctionResponse(
                    id=pending.id,
                    name="adk_request_confirmation",
                    response={
                        "confirmed": choice == "approve",
                        "payload": {"decision": choice, "directive": directive},
                    },
                )
            )
            pending = await run_turn(
                runner,
                types.Content(role="user", parts=[resume_part]),
            )
            if choice == "approve":
                print("\n[Workflow Complete] Brief finalized and exported.")
                break
        else:
            user_msg = input(
                "\n[Clinician] Push back on Elephant (or ask to '/draft' the brief, '/quit' to exit): "
            ).strip()
            if user_msg.lower() == "/quit":
                break
            pending = await run_turn(
                runner,
                types.Content(role="user", parts=[types.Part.from_text(text=user_msg)]),
            )


if __name__ == "__main__":
    asyncio.run(main())
