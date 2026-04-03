"""Bug fixer CLI entry point.

Runs the V3 2-stage bug fixer pipeline for a given Defect ID and writes all
output to the local filesystem for inspection.

Airtable write-back is DISABLED by default (persist=False) during testing.
To enable production write-back, change the ``PERSIST_TO_AIRTABLE`` flag below.

Usage:
    python -m apps.bug_fixer_cli.main "Project Portal-QA Hub-bLI"
"""
import json
import re
import sys
from pathlib import Path

from services.code_generator.run import run_bug_fix

# ── Toggle write-back here when ready for production ──────────────────────────
PERSIST_TO_AIRTABLE = True
# ──────────────────────────────────────────────────────────────────────────────


def run_bug_fixer_cli(defect_id: str) -> None:
    """Run the bug fixer for the given Defect ID and write output to disk.

    Output layout:
        bug_fixer_output/<sanitized_id>/
            result.json    — full chain result (phases + summary)
            <path>         — one actual source file per entry in fixed_files

    Args:
        defect_id: Defect ID formula field value, e.g. ``"Project Portal-QA Hub-bLI"``.
    """
    print("=" * 60)
    print("Bug Fixer CLI")
    if not PERSIST_TO_AIRTABLE:
        print("  [Airtable write-back DISABLED — local inspection mode]")
    print("=" * 60)
    print(f"Defect ID: {defect_id}\n")

    try:
        result = run_bug_fix(defect_id, persist=PERSIST_TO_AIRTABLE)

        # Build output directory
        safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", defect_id)[:60]
        output_dir = Path("bug_fixer_output") / safe_id
        output_dir.mkdir(parents=True, exist_ok=True)

        # ── Save full result JSON ─────────────────────────────────────────────
        result_path = output_dir / "result.json"
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, default=str, ensure_ascii=False)
        print(f"\n✓ Full result saved → {result_path.absolute()}")

        phase2      = result.get("phase_2_patch_application", {})
        fixed_files = phase2.get("fixed_files", {})
        decision    = phase2.get("decision", "decline")

        # ── Write each fixed file as an actual source file ────────────────────
        if decision == "apply" and fixed_files:
            print(f"\n✓ Fixed files ({len(fixed_files)}):")
            for filepath, source_code in fixed_files.items():
                dest = output_dir / filepath
                dest.parent.mkdir(parents=True, exist_ok=True)
                with open(dest, "w", encoding="utf-8") as f:
                    f.write(source_code)
                print(f"  → {dest.absolute()}")
        elif decision == "decline":
            reason = phase2.get("decline_reason", "")
            print(f"\n⚠ Patch declined — no files written.")
            if reason:
                print(f"  Reason: {reason}")
        else:
            print("\n⚠ No fixed files were generated.")

        # ── Stage 1 summary ───────────────────────────────────────────────────
        sel = result.get("phase_1_folder_selection", {})
        selected_list = sel.get("selected", [])
        rejected_list = sel.get("rejected", [])
        print(f"\n── Stage 1: Folder Selection ───────────────────────────")
        print(f"  Selected ({len(selected_list)}):")
        for s in selected_list:
            print(f"    ✓ {s.get('folder_path')} — {s.get('reason', '')[:100]}")
        print(f"  Rejected ({len(rejected_list)}):")
        for r in rejected_list:
            print(f"    ✗ {r.get('folder_path')} — {r.get('reason', '')[:100]}")

        # ── Patch thinking & deviations ───────────────────────────────────────
        thinking      = phase2.get("edit_thinking", "")
        justification = phase2.get("changes_justification", [])
        summary       = result.get("summary", {})

        print(f"\n── Summary ─────────────────────────────────────────────")
        print(f"  Defect        : {summary.get('defect_title', defect_id)}")
        print(f"  Decision      : {summary.get('decision', decision).upper()}")
        print(f"  Files fixed   : {summary.get('files_fixed', [])}")

        if thinking:
            print(f"\n── Edit Thinking ───────────────────────────────────────")
            print(f"  {thinking[:500]}{'...' if len(thinking) > 500 else ''}")

        if justification:
            print(f"\n── Patch Deviations ────────────────────────────────────")
            for j in justification:
                print(f"  ! {j}")

        if PERSIST_TO_AIRTABLE and fixed_files:
            persistence = result.get("airtable_persistence", {})
            print(f"\n── Airtable Persistence ────────────────────────────────")
            print(f"  Updated: {persistence.get('updated', [])}")
            print(f"  Not found: {persistence.get('not_found', [])}")

        print(f"\n  Inspect all output at: {output_dir.absolute()}")

    except Exception as e:
        print(f"\n✗ Bug fixer failed: {e}")
        import traceback
        traceback.print_exc()

    print("\n" + "=" * 60)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python -m apps.bug_fixer_cli.main "Project Portal-QA Hub-bLI"')
        sys.exit(1)

    defect_id_arg = " ".join(sys.argv[1:])
    print(f"\nUsing defect ID: {defect_id_arg}\n")
    run_bug_fixer_cli(defect_id_arg)
