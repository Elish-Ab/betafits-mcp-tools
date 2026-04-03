"""LangGraph node that wraps the bug fixer service.

Execution is identical to the CLI route (apps/bug_fixer_cli/main.py):
  - Calls run_bug_fix() with persist=True to write fixed files back to Airtable.
  - Writes result.json and each patched source file to
    bug_fixer_output/<sanitized_defect_id>/ for local inspection.
  - Stores the full chain result dict in state["bug_fixer_output"].

Input assumption:
  The state["message"] field is treated directly as the Defect ID string
  (e.g. "Project Portal-Login -0lm").
  TODO: If the workflow is later invoked with a richer natural language message
  (e.g. from Slack) rather than a bare Defect ID, an LLM extraction step should
  be added here before passing to run_bug_fix() to parse the Defect ID out of
  the message. For now, message == Defect ID is assumed.
"""
import json
import re
from pathlib import Path

from lib.state import WorkflowState
from services.code_generator.run import run_bug_fix


def bug_fixer_node(state: WorkflowState) -> WorkflowState:
    """LangGraph node that runs the bug fixer pipeline for the given Defect ID.

    Reads the Defect ID from state["message"], runs the full 2-stage V3 chain
    (folder selection → patch application), persists fixed files to Airtable,
    and writes all output to disk — mirroring the CLI route exactly.

    Args:
        state: Current workflow state. state["message"] must be the Defect ID
               formula field value from the Master's Project Defects table
               (e.g. "Project Portal-Login -0lm").

    Returns:
        Updated state with:
          - state["bug_fixer_output"]: full chain result dict (phases + summary
            + airtable_persistence). None on error.
          - state["error"]: error string if an exception was raised, else None.
    """
    defect_id = state.get("message", "")

    try:
        # Execute the full bug fixer pipeline — identical to the CLI route.
        # persist=True writes fixed files back to the Data Strategy Airtable base.
        result = run_bug_fix(defect_id, persist=True)

        # Store the full chain result in state
        state["bug_fixer_output"] = result
        state["error"] = None

        # ── Write output to disk (mirrors apps/bug_fixer_cli/main.py) ─────────
        safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", defect_id)[:60]
        output_dir = Path("bug_fixer_output") / safe_id
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save full result JSON
        result_path = output_dir / "result.json"
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, default=str, ensure_ascii=False)
        print(f"[BUG FIXER NODE] Full result saved → {result_path.absolute()}")

        # Write each fixed source file to disk
        phase2 = result.get("phase_2_patch_application", {})
        fixed_files = phase2.get("fixed_files", {})
        decision = phase2.get("decision", "decline")

        if decision == "apply" and fixed_files:
            print(f"[BUG FIXER NODE] Writing {len(fixed_files)} fixed file(s) to disk:")
            for filepath, source_code in fixed_files.items():
                dest = output_dir / filepath
                dest.parent.mkdir(parents=True, exist_ok=True)
                with open(dest, "w", encoding="utf-8") as f:
                    f.write(source_code)
                print(f"  → {dest.absolute()}")
        elif decision == "decline":
            reason = phase2.get("decline_reason", "")
            print("[BUG FIXER NODE] Patch declined — no files written.")
            if reason:
                print(f"  Reason: {reason}")

        print(f"[BUG FIXER NODE] Inspect all output at: {output_dir.absolute()}")

    except Exception as exc:
        state["bug_fixer_output"] = None
        state["error"] = str(exc)

    return state
