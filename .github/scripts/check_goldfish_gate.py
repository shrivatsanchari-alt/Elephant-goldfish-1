import json
import os
import sys
from pathlib import Path

REPORT_PATH = Path(os.getenv("GOLDFISH_REPORT_PATH", "benchmark_report.json"))
COMMENT_PATH = Path(os.getenv("PR_COMMENT_PATH", "pr_comment.md"))
STEP_SUMMARY_PATH = os.getenv("GITHUB_STEP_SUMMARY")
ADK_EVAL_OUTCOME = os.getenv("ADK_EVAL_OUTCOME", "success")
MIN_SENSITIVITY = float(os.getenv("MIN_SENSITIVITY_PCT", "100.0"))
MIN_SPECIFICITY = float(os.getenv("MIN_SPECIFICITY_PCT", "100.0"))


def main() -> int:
    if not REPORT_PATH.exists():
        msg = (
            "<!-- goldfish-eval-report -->\n"
            "### Goldfish Clinical Benchmark: ERROR\n"
            f"`{REPORT_PATH}` was not generated. Check the pytest execution logs."
        )
        COMMENT_PATH.write_text(msg, encoding="utf-8")
        if STEP_SUMMARY_PATH:
            with open(STEP_SUMMARY_PATH, "a", encoding="utf-8") as f:
                f.write(msg + "\n")
        return 1

    data = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    sens = float(data["sensitivity_pct"])
    spec = float(data["specificity_pct"])
    sens_ok = sens >= MIN_SENSITIVITY
    spec_ok = spec >= MIN_SPECIFICITY
    rubric_ok = ADK_EVAL_OUTCOME == "success"
    overall_pass = sens_ok and spec_ok and rubric_ok

    status_badge = "PASS" if overall_pass else "FAIL"
    lines = [
        "<!-- goldfish-eval-report -->",
        f"### Goldfish Clinical Benchmark: {status_badge}",
        "",
        "| Metric | Result | Gate Threshold | Status |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Planted-Error Sensitivity** | `{data['planted_caught']}/{data['planted_total']}` ({sens:.1f}%) | `{MIN_SENSITIVITY:.0f}%` | {'PASS' if sens_ok else 'FAIL'} |",
        f"| **Clean-Control Specificity** | `{data['control_passed']}/{data['control_total']}` ({spec:.1f}%) | `{MIN_SPECIFICITY:.0f}%` | {'PASS' if spec_ok else 'FAIL'} |",
        f"| **ADK Rubric Judge (`adk eval`)** | `{ADK_EVAL_OUTCOME}` | `threshold >= 0.85` | {'PASS' if rubric_ok else 'FAIL'} |",
        "",
        "#### Per-Case Audit Breakdown",
        "| Case ID | Type | Readiness | Critical Obj. | Fidelity | Result |",
        "| :--- | :--- | :---: | :---: | :--- | :---: |",
    ]

    for c in data["cases"]:
        res = "PASS" if c["passed"] else "MISS"
        lines.append(
            f"| `{c['case_id']}` | `{c['type']}` | `{c['readiness_verdict']}` "
            f"| `{c['critical_objections']}` | `{c['evidence_fidelity']}` | **{res}** |"
        )

    if data["failures"]:
        lines.extend(["", "#### Missed Defects / Failure Details"])
        for fail in data["failures"]:
            lines.append(f"- {fail}")

    markdown = "\n".join(lines) + "\n"
    COMMENT_PATH.write_text(markdown, encoding="utf-8")

    if STEP_SUMMARY_PATH:
        with open(STEP_SUMMARY_PATH, "a", encoding="utf-8") as f:
            f.write(markdown)

    if not sens_ok:
        print(
            f"::error::Goldfish sensitivity dropped to {sens:.1f}% "
            f"(required: {MIN_SENSITIVITY:.0f}%). Blocking PR merge.",
            file=sys.stderr,
        )
        return 1

    if not spec_ok:
        print(
            f"::error::Clean-control specificity dropped to {spec:.1f}% "
            f"(required: {MIN_SPECIFICITY:.0f}%). Check for Goldfish over-alerting.",
            file=sys.stderr,
        )
        return 1

    if not rubric_ok:
        print(
            "::error::ADK rubric evaluation failed threshold. Inspect adk eval logs.",
            file=sys.stderr,
        )
        return 1

    print(f"Clinical safety gate passed: Sensitivity {sens:.1f}%, Specificity {spec:.1f}%.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
