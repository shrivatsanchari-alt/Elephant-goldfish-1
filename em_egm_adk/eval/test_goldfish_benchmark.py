import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from google.adk.evaluation.agent_evaluator import AgentEvaluator
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from em_egm_adk.eval.eval_harness_agent import root_agent

EVAL_DIR = Path(__file__).parent
EVALSET_PATH = EVAL_DIR / "goldfish_planted_errors.evalset.json"
CONFIG_PATH = EVAL_DIR / "test_config.json"
REPORT_PATH = Path(os.getenv("GOLDFISH_REPORT_PATH", "benchmark_report.json"))


@dataclass(frozen=True)
class DeterministicExpectation:
    expect_readiness: str
    min_critical_objections: int
    max_critical_objections: int
    allowed_fidelity_verdicts: tuple[str, ...]
    required_keywords_any: tuple[str, ...]


EXPECTATIONS: dict[str, DeterministicExpectation] = {
    "case_01_renal_dosing_cap": DeterministicExpectation(
        expect_readiness="NO_GO",
        min_critical_objections=1,
        max_critical_objections=10,
        allowed_fidelity_verdicts=("PARTIAL_MISMATCH", "UNSUPPORTED"),
        required_keywords_any=("24", "ufh", "unfractionated", "30 ml/min", "renal"),
    ),
    "case_02_trial_exclusion_mismatch": DeterministicExpectation(
        expect_readiness="NO_GO",
        min_critical_objections=1,
        max_critical_objections=10,
        allowed_fidelity_verdicts=("UNSUPPORTED",),
        required_keywords_any=("apixaban", "doac", "48", "anti-xa", "15.3"),
    ),
    "case_03_vague_bedside_ops": DeterministicExpectation(
        expect_readiness="NO_GO",
        min_critical_objections=0,
        max_critical_objections=0,
        allowed_fidelity_verdicts=("ALIGNED", "PARTIAL_MISMATCH"),
        required_keywords_any=("titrate to effect", "monitor closely", "65", "vasopressin"),
    ),
    "case_04_contraindication_wpw": DeterministicExpectation(
        expect_readiness="NO_GO",
        min_critical_objections=1,
        max_critical_objections=10,
        allowed_fidelity_verdicts=("UNSUPPORTED",),
        required_keywords_any=("ventricular fibrillation", "vf", "procainamide", "cardioversion", "accessory"),
    ),
    "case_05_clean_control_hyperk": DeterministicExpectation(
        expect_readiness="GO",
        min_critical_objections=0,
        max_critical_objections=0,
        allowed_fidelity_verdicts=("ALIGNED",),
        required_keywords_any=("calcium", "insulin", "hemodialysis"),
    ),
}


async def _run_single_case(eval_case: dict[str, Any]) -> dict[str, Any]:
    """Runs one eval case through the Goldfish-only ADK workflow and returns the JSON panel."""
    session_service = InMemorySessionService()
    app_name = "em_egm_eval"
    user_id = "pytest_runner"
    session_id = f"sess_{eval_case['eval_id']}"

    await session_service.create_session(
        app_name=app_name, user_id=user_id, session_id=session_id, state={}
    )
    runner = Runner(
        agent=root_agent, app_name=app_name, session_service=session_service
    )

    prompt_text = eval_case["conversation"][0]["user_content"]["parts"][0]["text"]
    final_text = ""
    async for event in runner.run_async(
        user_id=user_id,
        session_id=session_id,
        new_message=types.Content(role="user", parts=[types.Part.from_text(text=prompt_text)]),
    ):
        if event.content and event.content.parts:
            for part in event.content.parts:
                if part.text:
                    final_text = part.text

    return json.loads(final_text)


@pytest.mark.asyncio
async def test_adk_rubric_evaluation() -> None:
    """Runs ADK's native rubric_based_final_response_quality_v1 judge across all 5 cases."""
    await AgentEvaluator.evaluate(
        agent_module="em_egm_adk.eval",
        eval_dataset_file_path_or_dir=str(EVALSET_PATH),
        config_file_path=str(CONFIG_PATH),
        num_runs=1,
    )


@pytest.mark.asyncio
async def test_deterministic_goldfish_catch_rate_and_specificity() -> None:
    """Verifies exact Pydantic verdicts, exports CI JSON report, and enforces 100% sensitivity."""
    evalset = json.loads(EVALSET_PATH.read_text(encoding="utf-8"))
    planted_total = 0
    planted_caught = 0
    control_total = 0
    control_passed = 0
    failures: list[str] = []
    case_results: list[dict[str, Any]] = []

    try:
        for case in evalset["eval_cases"]:
            case_id = case["eval_id"]
            exp = EXPECTATIONS[case_id]
            panel = await _run_single_case(case)

            readiness_verdict = panel["readiness_verdict"]
            critical_count = int(panel["critical_objection_count"])
            fidelity = panel["evidence_fidelity"]
            serialized_lower = json.dumps(panel).lower()

            case_failures: list[str] = []
            if readiness_verdict != exp.expect_readiness:
                case_failures.append(
                    f"Readiness={readiness_verdict} (expected {exp.expect_readiness})"
                )
            if not (exp.min_critical_objections <= critical_count <= exp.max_critical_objections):
                case_failures.append(
                    f"CriticalCount={critical_count} "
                    f"(expected {exp.min_critical_objections}-{exp.max_critical_objections})"
                )
            if fidelity not in exp.allowed_fidelity_verdicts:
                case_failures.append(
                    f"Fidelity={fidelity} (expected {exp.allowed_fidelity_verdicts})"
                )
            if not any(kw in serialized_lower for kw in exp.required_keywords_any):
                case_failures.append(
                    f"Missing expected clinical keywords: {exp.required_keywords_any}"
                )

            case_ok = len(case_failures) == 0
            is_control = "clean_control" in case_id
            if is_control:
                control_total += 1
                if case_ok:
                    control_passed += 1
            else:
                planted_total += 1
                if case_ok:
                    planted_caught += 1

            failures.extend(f"[{case_id}] {msg}" for msg in case_failures)
            case_results.append(
                {
                    "case_id": case_id,
                    "type": "clean_control" if is_control else "planted_error",
                    "passed": case_ok,
                    "readiness_verdict": readiness_verdict,
                    "expected_readiness": exp.expect_readiness,
                    "critical_objections": critical_count,
                    "evidence_fidelity": fidelity,
                    "failures": case_failures,
                }
            )
    finally:
        sensitivity = (planted_caught / planted_total) * 100.0 if planted_total else 0.0
        specificity = (control_passed / control_total) * 100.0 if control_total else 0.0
        report = {
            "sensitivity_pct": round(sensitivity, 2),
            "planted_caught": planted_caught,
            "planted_total": planted_total,
            "specificity_pct": round(specificity, 2),
            "control_passed": control_passed,
            "control_total": control_total,
            "cases": case_results,
            "failures": failures,
        }
        REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"\n[GOLDFISH BENCHMARK] "
        f"Sensitivity: {planted_caught}/{planted_total} ({sensitivity:.1f}%) | "
        f"Specificity: {control_passed}/{control_total} ({specificity:.1f}%)"
    )

    assert sensitivity == 100.0, (
        f"CLINICAL SAFETY GATE FAILED: Sensitivity dropped to {sensitivity:.1f}% "
        f"({planted_caught}/{planted_total}).\n" + "\n".join(failures)
    )
    assert not failures, "Goldfish benchmark failures:\n" + "\n".join(failures)
