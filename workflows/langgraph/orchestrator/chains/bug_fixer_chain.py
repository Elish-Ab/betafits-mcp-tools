"""Bug fixer chain — V3 combined 2-stage pipeline.

Stage 1: Lenient folder pre-selection (one LLM call, descriptions only, no source code).
         Every folder receives a SELECTED or REJECTED verdict with a reason.

Stage 2: Combined file analysis and patch application (one LLM call, full source code
         of selected folders only). The LLM applies the patch directly if it can do so
         confidently, or declines if the target file is outside the permitted set or if
         confidence is insufficient.

Design principle: an incorrectly applied patch is worse than no patch.
"""
import json
import re
from typing import Any, Dict, List

from lib.airtable_client import get_files_source_code
from lib.config import DATA_STRATEGY_BASE_ID
from lib.llm_client import call_llm
from services.code_generator.prompt import (
    build_combined_patch_prompt,
    build_folder_select_prompt,
    render_annotated_overview,
    render_folder_overview,
)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _extract_json(text: str) -> Any:
    """Extract the first JSON object or array from an LLM text response.

    Tries fenced code blocks first (`` ```json ... ``` ``), then falls back to
    bare JSON matching.

    Args:
        text: Raw LLM response string.

    Returns:
        Parsed Python object, or ``None`` if no valid JSON was found.
    """
    pattern = r'```json\s*(\{.*?\}|\[.*?\])\s*```'
    for match in re.findall(pattern, text, re.DOTALL):
        try:
            return json.loads(match)
        except json.JSONDecodeError:
            continue
    for match in re.findall(r'(\{.*?\}|\[.*?\])', text, re.DOTALL):
        try:
            return json.loads(match)
        except json.JSONDecodeError:
            continue
    return None


def _collect_file_ids(folder: Dict[str, Any]) -> List[str]:
    """Recursively collect all file record IDs from a folder and its subfolders.

    Args:
        folder: Folder dict with optional ``files`` and ``subfolders`` keys.

    Returns:
        Flat list of Airtable record ID strings.
    """
    ids = [f["id"] for f in folder.get("files", [])]
    for sub in folder.get("subfolders", []):
        ids.extend(_collect_file_ids(sub))
    return ids


def _collect_available_paths(folder: Dict[str, Any], out: List[str]) -> None:
    """Recursively append relative file paths from a folder into ``out``.

    Args:
        folder: Folder dict.
        out: List to append paths to (mutated in place).
    """
    for fi in folder.get("files", []):
        out.append(fi.get("relative_path") or fi.get("file_name", fi["id"]))
    for sub in folder.get("subfolders", []):
        _collect_available_paths(sub, out)


# ── Stage 1 ────────────────────────────────────────────────────────────────────

def _run_stage1_folder_selection(
    folder_structure_overview: str,
    context: Dict[str, Any],
) -> Dict[str, Any]:
    """Run Stage 1: ask the LLM to select relevant folders using descriptions only.

    Args:
        folder_structure_overview: Output of ``render_folder_overview``.
        context: Pipeline context dict.

    Returns:
        Dict with ``selected`` and ``rejected`` lists, each entry being
        ``{"folder_path": str, "reason": str}``.
    """
    print("[BUG FIXER CHAIN] Stage 1 — Selecting candidate folders (lenient, no source)...")
    prompt = build_folder_select_prompt(folder_structure_overview, context)
    response = call_llm(prompt, model="google/gemini-2.0-flash-001")
    selection = _extract_json(response) or {"selected": [], "rejected": []}

    # Normalise legacy format (candidate_folders list) if necessary
    if "candidate_folders" in selection and "selected" not in selection:
        selection = {
            "selected": [
                {"folder_path": p, "reason": "selected by stage 1"}
                for p in selection["candidate_folders"]
            ],
            "rejected": [],
        }

    selected_paths = [s["folder_path"] for s in selection.get("selected", [])]
    rejected_paths = [r["folder_path"] for r in selection.get("rejected", [])]
    print(f"[BUG FIXER CHAIN]   Selected ({len(selected_paths)}): {selected_paths}")
    print(f"[BUG FIXER CHAIN]   Rejected ({len(rejected_paths)}): {rejected_paths}")
    return selection


# ── Stage 2 ────────────────────────────────────────────────────────────────────

def _run_stage2_analyse_and_patch(
    selection: Dict[str, Any],
    selected_folders: List[Dict[str, Any]],
    folder_structure: List[Dict[str, Any]],
    context: Dict[str, Any],
) -> Dict[str, Any]:
    """Run Stage 2: fetch source code for selected folders, analyse, and apply patch.

    Args:
        selection: Stage 1 output (selected + rejected with reasons).
        selected_folders: Subset of ``folder_structure`` matching selected paths.
        folder_structure: Complete folder list (used for annotated overview).
        context: Pipeline context dict.

    Returns:
        Dict with keys: ``decision``, ``target_file_path``, ``fixed_files``,
        ``edit_thinking``, ``changes_justification``, ``decline_reason``.
    """
    # Fetch source code for every file in selected folders
    all_file_ids: List[str] = []
    for folder in selected_folders:
        all_file_ids.extend(_collect_file_ids(folder))

    source_files: Dict[str, Any] = {}
    if all_file_ids:
        print(
            f"[BUG FIXER CHAIN]   Fetching source code for "
            f"{len(all_file_ids)} file(s) in selected folders..."
        )
        source_files = get_files_source_code(all_file_ids, base_id=DATA_STRATEGY_BASE_ID)
    else:
        print("[BUG FIXER CHAIN]   No files in selected folders — skipping source fetch.")

    # Build the explicit permitted paths list (hard constraint in the prompt)
    available_paths: List[str] = []
    for folder in selected_folders:
        _collect_available_paths(folder, available_paths)

    annotated_overview = render_annotated_overview(folder_structure, selection)

    print(
        f"[BUG FIXER CHAIN] Stage 2 — Analyse + patch "
        f"({len(available_paths)} permitted file(s))..."
    )
    prompt = build_combined_patch_prompt(
        selection=selection,
        source_files=source_files,
        annotated_overview=annotated_overview,
        available_paths=available_paths,
        selected_folders=selected_folders,
        context=context,
    )
    response = call_llm(prompt, model="google/gemini-2.0-flash-001")
    result = _extract_json(response) or {}

    decision = result.get("decision", "decline")
    fixed_files = result.get("fixed_files", {})

    if decision == "apply" and fixed_files:
        print(f"[BUG FIXER CHAIN]   Decision: APPLY — fixed: {list(fixed_files.keys())}")
    else:
        reason = result.get("decline_reason", "No reason provided.")
        print(f"[BUG FIXER CHAIN]   Decision: DECLINE — {reason}")

    return {
        "decision": decision,
        "target_file_path": result.get("target_file_path", ""),
        "fixed_files": fixed_files,
        "edit_thinking": result.get("edit_thinking", ""),
        "changes_justification": result.get("changes_justification", []),
        "decline_reason": result.get("decline_reason", ""),
    }


# ── Orchestrator ───────────────────────────────────────────────────────────────

def run_bug_fixer_chain(context: Dict[str, Any]) -> Dict[str, Any]:
    """Orchestrate the 2-stage bug fixer pipeline.

    Stage 1 — Lenient folder selection (descriptions only, no source code).
    Stage 2 — Combined file analysis and patch application (selected folders'
               full source). Declines rather than applying an uncertain patch.

    Args:
        context: Pipeline context dict from ``services.bug_fixer.run.prepare_bug_fix_context``.
            Expected keys: ``folder_structure``, ``defect``, ``coding_style``,
            ``engineering_standard``, ``field_mappings``.

    Returns:
        Result dict with the following top-level keys:

        - ``defect`` — original defect record.
        - ``file_structure`` — complete folder/file listing (no source code).
        - ``phase_1_folder_selection`` — Stage 1 selected/rejected lists.
        - ``phase_2_patch_application`` — Stage 2 decision, fixed files, reasoning.
        - ``summary`` — defect title, target file, files fixed, decision.
    """
    folder_structure: List[Dict[str, Any]] = context.get("folder_structure", [])
    folder_structure_overview = render_folder_overview(folder_structure)

    # Stage 1
    selection = _run_stage1_folder_selection(folder_structure_overview, context)
    selected_paths = [s.get("folder_path", "") for s in selection.get("selected", [])]
    
    selected_folders = []
    # 1. Build a strict exact matching set
    exact_selected = set(selected_paths)
    for f in folder_structure:
        db_path = f.get("folder_path", "")
        if db_path in exact_selected:
            selected_folders.append(f)
            exact_selected.remove(db_path)
            
    # 2. For any remaining unmapped paths (if the LLM dropped the prefix), try a safe suffix fallback
    for sp in exact_selected:
        if not sp:
            continue
        # Find all unselected db_paths that end with this path
        matches = [f for f in folder_structure if f not in selected_folders and f.get("folder_path", "").endswith(f" {sp.strip()}")]
        if len(matches) == 1:
            print(f"[BUG FIXER CHAIN]   Recovered stripped prefix for '{sp}' -> '{matches[0].get('folder_path')}'")
            selected_folders.append(matches[0])
        elif len(matches) > 1:
            print(f"[BUG FIXER CHAIN]   Warning: '{sp}' matches multiple prefixed folders! Dropping to avoid cross-feature injection.")

    # Stage 2
    patch_result = _run_stage2_analyse_and_patch(
        selection=selection,
        selected_folders=selected_folders,
        folder_structure=folder_structure,
        context=context,
    )

    summary = {
        "defect_title": context["defect"]["fields"].get("Defect Title"),
        "affected_module": context["defect"]["fields"].get("Affected Module ", context["defect"]["fields"].get("Affected Module")),
        "target_file": patch_result["target_file_path"],
        "files_fixed": list(patch_result["fixed_files"].keys()),
        "decision": patch_result["decision"],
    }
    print(f"[BUG FIXER CHAIN] Done. Decision: {patch_result['decision'].upper()} | "
          f"Fixed: {summary['files_fixed']}")

    return {
        "defect": context["defect"],
        "file_structure": {"folders": folder_structure},
        "phase_1_folder_selection": {
            "selected": selection.get("selected", []),
            "rejected": selection.get("rejected", []),
        },
        "phase_2_patch_application": patch_result,
        "summary": summary,
    }
