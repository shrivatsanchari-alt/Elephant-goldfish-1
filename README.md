# Emergency Medicine Elephant–Goldfish Multi-Agent System (Google ADK 2.0)

A clinician-in-the-loop Emergency Medicine literature appraisal and treatment-brief verification workflow built on **Google Agent Development Kit (ADK) 2.0**.

## Architecture

1. **Intake Guardrail (`intake_guard` + `phi_gate`)**: Stateless PHI screen and vignette normalizer; halts execution if patient identifiers are detected.
2. **Elephant Synthesizer (`elephant_synthesizer`)**: Stateful (`include_contents="default"`) multi-turn appraisal partner with attached source PDFs; debates trial conflicts and compiles a standalone 4-section Clinical Treatment Brief.
3. **Parallel Zero-Memory Goldfish Panel** (`include_contents="none"`):
   - **Comprehension Goldfish**: Audits the brief alone for ambiguity and resuscitation workflow gaps.
   - **Antagonistic Goldfish**: Audits the brief against source PDFs for trial-exclusion mismatches, statistical misquotes, drug interactions, and contraindications.
   - **Bedside Readiness Goldfish**: Audits operational completeness (exact doses, routes, numeric escalation thresholds, rescue triggers) and emits `GO` / `NO_GO`.
4. **JoinNode + Clinician Arbitrator**: Converges all three Goldfish reviews and pauses via ADK native HITL confirmation (`ToolContext.request_confirmation`) so the attending physician can approve or loop specific critiques back to the Elephant.

## Quickstart

```bash
python -m venv .venv
# PowerShell: .venv\Scripts\Activate.ps1
# Bash/macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Set your Gemini API key:

```bash
# PowerShell
$env:GEMINI_API_KEY="your-api-key"
# Bash / macOS / Linux
export GEMINI_API_KEY="your-api-key"
```

### Run Locally
- **Visual Graph & Trace UI:** `adk web` (select `em_egm_adk`)
- **CLI with local PDFs:** Place PDFs in `articles/` (update paths in `em_egm_adk/run_cli.py`) and run:
  ```bash
  python -m em_egm_adk.run_cli
  ```

### Run Planted-Error Benchmark
```bash
# Deterministic sensitivity/specificity + ADK rubric judge
pytest -s em_egm_adk/eval/test_goldfish_benchmark.py

# ADK CLI rubric evaluation
adk eval em_egm_adk/eval \
  em_egm_adk/eval/goldfish_planted_errors.evalset.json \
  --config_file_path=em_egm_adk/eval/test_config.json \
  --print_detailed_results
```

## GitHub Actions CI

Add `GEMINI_API_KEY` under **Settings -> Secrets and variables -> Actions -> New repository secret**. Any PR modifying prompts, model versions, callbacks, schemas, or evaluation files runs `.github/workflows/goldfish-eval-ci.yml` and blocks merge if planted-error sensitivity drops below 100%.

> **Clinical Governance Notice:** This system is an evidence-synthesis and error-checking workbench. Always verify trial statistics, contraindications, and dosages directly against primary literature and institutional protocols before bedside application.
