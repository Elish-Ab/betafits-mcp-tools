# services/code_generator/run.py
"""Main entry point for code generator service.

Provides two independent pipelines:

Code Generator pipeline
-----------------------
- prepare_context / run — existing code generation flow (unchanged).

Bug Fixer pipeline
------------------
- prepare_bug_fix_context — fetches defect + folder structure (no LLM calls).
- run_bug_fix             — end-to-end bug fix entry point, triggered by Defect ID.

The bug fixer lives here because it shares the same rules layer (IO format,
field mappings, libraries, coding/engineering standards) as the code generator.
"""
from pathlib import Path
from typing import Dict, Any, List, Optional
from lib.context_engine import build_generator_context, DEFAULT_PCF_TABLE
from lib.airtable_client import (
    get_defect_record_by_id,
    get_masters_project_pcf_record,
    get_pcf_folder_structure,
)
from lib.bug_fixer_airtable_persistence import update_fixed_files_in_airtable
from lib.config import DATA_STRATEGY_BASE_ID, MASTERS_PROJECT_BASE_ID
from lib.tool_registry import call_tool
from workflows.langgraph.orchestrator.chains.bug_fixer_chain import run_bug_fixer_chain
from services.code_generator.prompt import build_code_generation_prompt
from services.code_generator.io import parse_output, format_output_for_airtable, save_output_to_files
from lib.code_generator_airtable_persistence import persist_repository_structure
from services.code_generator.chain import run_code_generator_chain
from lib.validation import validate_user_message
from lib.llm_client import call_llm
from services.code_enhancer.run import enhance_repository, RepositoryNotFoundError


def prepare_context(
    message: str,
    pcf_record_id: Optional[str] = None,
    pcf_table: str = DEFAULT_PCF_TABLE,
    context_files: Optional[list[str]] = None,
) -> Dict[str, Any]:
    """
    Prepare all context needed for code generation.

    Args:
        message: User's input message.
        pcf_record_id: Optional Airtable record ID for PCF context.
        pcf_table: Airtable table name containing the PCF record.
        context_files: Optional list of file paths to inject as context.

    Returns:
        Dictionary with all context information.
    """
    return build_generator_context(
        message,
        pcf_record_id=pcf_record_id,
        pcf_table=pcf_table,
        context_files=context_files,
    )


def run(
    message: str,
    use_chain: bool = True,
    persist: bool = True,
    repo_name: Optional[str] = None,
    pcf_record_id: Optional[str] = None,
    pcf_table: str = DEFAULT_PCF_TABLE,
    context_files: Optional[list[str]] = None,
) -> Dict[str, Any]:
    """
    Run the code generator service.
    
    Args:
        message: User's input message
        use_chain: Whether to use LangChain pipeline (default: True)
        persist: Whether to persist output to Airtable when supported.
        repo_name: Optional existing repository name for enhancement mode.
        pcf_record_id: Optional Airtable record ID for PCF context.
        pcf_table: Airtable table name containing the PCF record.
        
    Returns:
        Dictionary with generated output
    """
    validated_message = validate_user_message(message)

    # Prepare context
    context = prepare_context(
        validated_message,
        pcf_record_id=pcf_record_id,
        pcf_table=pcf_table,
        context_files=context_files,
    )

    if repo_name:
        return enhance_repository(validated_message, repo_name, context)
    
    if use_chain:
        # Use multi-step chain
        chain_result = run_code_generator_chain(context)
        repository_structure = chain_result.get("repository", {})
        persistence_summary = {}
        if persist and repository_structure:
            try:
                persistence_summary = persist_repository_structure(
                    repository_structure,
                    context.get("field_mappings", []),
                    include_children=True,
                )
            except Exception as exc:
                print(f"Warning: Failed to persist generated repository to Airtable: {exc}")
        
        # Return the complete repository structure in JSON (no file creation)
        result = {
            "srs": chain_result.get("srs", {}),
            "architecture": chain_result.get("architecture", {}),
            "repository": chain_result.get("repository", {}),  # Complete repository with all code in JSON
            "summary": chain_result.get("summary", {}),
             "airtable_persistence": persistence_summary,
            "context_used": {
                "repositories_fields_count": len(context.get("repositories_fields", {})),
                "folders_fields_count": len(context.get("folders_fields", {})),
                "files_fields_count": len(context.get("files_fields", {})),
                "io_format_present": bool(context.get("io_format")),
                "field_mappings_count": len(context.get("field_mappings", [])),
                "preferred_libraries_count": len(context.get("preferred_libraries", [])),
                "non_preferred_libraries_count": len(context.get("non_preferred_libraries", [])),
                "coding_style_length": len(context.get("coding_style", "")),
                "engineering_standard_length": len(context.get("engineering_standard", "")),
                "langgraph_context_length": len(context.get("langgraph_context", "")),
                "pcf_context_present": bool(context.get("pcf_context")),
                "pcf_context_error": context.get("pcf_context_error"),
                "pcf_documents_count": len(context.get("pcf_documents", [])),
                "documents_context_error": context.get("documents_context_error"),
            },
        }
    else:
        # Fallback to direct LLM call
        prompt = build_code_generation_prompt(context)
        raw_output = call_llm(prompt, model="google/gemini-2.0-flash-001")
        
        # Parse output
        parsed_output = parse_output(raw_output)
        
        # Save files to disk
        saved_files = []
        try:
            output_dir = Path("generated_repository")
            saved_files = save_output_to_files(parsed_output, output_dir)
        except Exception as e:
            print(f"Warning: Could not save files to disk: {e}")
        
        result = {
            "output": parsed_output,
            "formatted_for_airtable": format_output_for_airtable(parsed_output),
            "saved_files": [str(f) for f in saved_files],
            "context_used": {
                "repositories_fields_count": len(context.get("repositories_fields", {})),
                "folders_fields_count": len(context.get("folders_fields", {})),
                "files_fields_count": len(context.get("files_fields", {})),
                "io_format_present": bool(context.get("io_format")),
                "coding_style_length": len(context.get("coding_style", "")),
                "engineering_standard_length": len(context.get("engineering_standard", "")),
                "langgraph_context_length": len(context.get("langgraph_context", "")),
                "pcf_context_present": bool(context.get("pcf_context")),
                "pcf_context_error": context.get("pcf_context_error"),
                "pcf_documents_count": len(context.get("pcf_documents", [])),
                "documents_context_error": context.get("documents_context_error"),
            },
        }
    
    return result


# ── Bug Fixer Pipeline ─────────────────────────────────────────────────────────

_DOCS_DIR = Path(__file__).parent.parent.parent / "docs"

_REQUIRED_DEFECT_FIELDS = [
    "Bug Fixer Diagnosis",
    "Bug Fixer Fix plan",
    "Bug Fixer Patch Code",
    "Bug Fixer Rationale",
]


def _collect_all_file_stubs(folder_structure: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Flatten the nested folder structure into a list of all file stub dicts."""
    stubs: List[Dict[str, Any]] = []

    def _walk(folder: Dict[str, Any]) -> None:
        stubs.extend(folder.get("files", []))
        for sub in folder.get("subfolders", []):
            _walk(sub)

    for folder in folder_structure:
        _walk(folder)
    return stubs


def prepare_bug_fix_context(
    defect_record: Dict[str, Any],
    pcf_record: Dict[str, Any],
) -> Dict[str, Any]:
    """Fetch and assemble all context needed by the bug fixer chain.

    Retrieves the folder structure (no source code at this stage) from the
    Data Strategy base, plus the shared rules layer used by the code generator
    (IO format, field mappings, libraries, coding style, engineering standard).
    Source code is fetched later by the chain — only for the folders selected
    in Stage 1.
    """
    all_folder_structures = []

    def _apply_prefix(folders: List[Dict[str, Any]], prefix: str) -> None:
        for f in folders:
            current_path = f.get("folder_path", "")
            if not current_path.startswith(f"[{prefix}]"):
                f["folder_path"] = f"[{prefix}] {current_path}".strip()
            _apply_prefix(f.get("subfolders", []), prefix)

    # 1. Main PCF
    main_pcf_id = pcf_record["fields"].get("PCF ID")
    main_pcf_name = pcf_record["fields"].get("Name", main_pcf_id)
    if main_pcf_id:
        print(f"[BUG FIXER] Fetching folder structure for Main PCF '{main_pcf_name}' (ID: {main_pcf_id})...")
        try:
            payload = get_pcf_folder_structure(main_pcf_id, base_id=DATA_STRATEGY_BASE_ID)
            folders = payload.get("folders", [])
            _apply_prefix(folders, f"Main: {main_pcf_name}")
            all_folder_structures.extend(folders)
        except Exception as e:
            print(f"[BUG FIXER] Warning: failed to fetch folders for main PCF: {e}")

    # 2. Linked Features
    linked_features = pcf_record["fields"].get("Link to Features", [])
    if linked_features:
        print(f"[BUG FIXER] Found {len(linked_features)} Linked Feature(s). Fetching folders...")
        for feat_record_id in linked_features:
            try:
                feat_record = get_masters_project_pcf_record(feat_record_id, base_id=MASTERS_PROJECT_BASE_ID)
                feat_pcf_id = feat_record["fields"].get("PCF ID")
                feat_name = feat_record["fields"].get("Name", feat_pcf_id)
                if feat_pcf_id:
                    print(f"[BUG FIXER]   -> Fetching folder structure for feature '{feat_name}'...")
                    feat_payload = get_pcf_folder_structure(feat_pcf_id, base_id=DATA_STRATEGY_BASE_ID)
                    feat_folders = feat_payload.get("folders", [])
                    _apply_prefix(feat_folders, f"Feature: {feat_name}")
                    all_folder_structures.extend(feat_folders)
            except Exception as e:
                print(f"[BUG FIXER]   -> Warning: failed to fetch linked feature ({feat_record_id}): {e}")

    print("[BUG FIXER] Fetching rules layer (IO format, field mappings, libraries, standards)...")
    io_format_records = call_tool("get_code_generator_output_format")
    io_format = io_format_records[0] if io_format_records else {}

    field_mappings = call_tool("get_field_mappings_for_code_generator")
    populate_mappings = sorted(
        [m for m in field_mappings if m.get("fields", {}).get("Action Type") == "Populate"],
        key=lambda x: x.get("fields", {}).get("Field Order", 999),
    )

    libraries = call_tool("get_all_libraries")

    coding_style = ""
    coding_style_path = _DOCS_DIR / "CODING_STYLE.md"
    if coding_style_path.exists():
        coding_style = coding_style_path.read_text(encoding="utf-8")

    engineering_standard = ""
    engineering_standard_path = _DOCS_DIR / "ENGINEERING_STANDARD.md"
    if engineering_standard_path.exists():
        engineering_standard = engineering_standard_path.read_text(encoding="utf-8")

    return {
        "pcf_record": pcf_record,
        "defect": defect_record,
        "folder_structure": all_folder_structures,
        "io_format": io_format,
        "field_mappings": populate_mappings,
        "libraries": libraries,
        "coding_style": coding_style,
        "engineering_standard": engineering_standard,
    }


def run_bug_fix(defect_id: str, persist: bool = True) -> Dict[str, Any]:
    """End-to-end entry point for the bug fixer pipeline.

    Called by the LangGraph bug_fixer_node or directly from the CLI with a
    Defect ID (e.g. "Project Portal-QA Hub-bLI").

    Flow:
      1. Search Defects table (Master's Project) for defect_id.
      2. Follow Link to PCF → fetch PCF record.
      3. Use PCF ID as cross-base key → fetch folder structure from Data Strategy.
      4. Guard: abort if required Bug Fixer fields are missing.
      5. Run the 2-stage LLM chain.
      6. If persist=True and patch applied, update file records in Data Strategy.
    """
    print(f"\n{'='*60}")
    print(f"[BUG FIXER] Starting for defect ID: '{defect_id}'")
    print(f"{'='*60}")

    print(f"[BUG FIXER] Searching Defects table for ID '{defect_id}'...")
    defect_record = get_defect_record_by_id(defect_id, base_id=MASTERS_PROJECT_BASE_ID)
    print(f"[BUG FIXER] Found defect record: {defect_record['id']}")

    pcf_ids = defect_record["fields"].get("Link to PCF", [])
    if not pcf_ids:
        raise ValueError(f"[BUG FIXER] Defect '{defect_id}' has no linked PCF record.")
    pcf_record_id = pcf_ids[0]
    print(f"[BUG FIXER] Fetching linked PCF record ({pcf_record_id}) from Master's Project...")
    pcf_record = get_masters_project_pcf_record(pcf_record_id, base_id=MASTERS_PROJECT_BASE_ID)
    print(f"[BUG FIXER] PCF ID (Data Strategy key): {pcf_record['fields'].get('PCF ID')}")

    context = prepare_bug_fix_context(defect_record, pcf_record)

    defect_fields = defect_record["fields"]
    missing = [
        f for f in _REQUIRED_DEFECT_FIELDS
        if not defect_fields.get(f) or str(defect_fields.get(f)).strip() in ("", "N/A")
    ]
    if missing:
        missing_list = "\n".join(f"  - {f}" for f in missing)
        raise ValueError(
            f"[BUG FIXER] Aborting — required Bug Fixer fields missing on "
            f"defect '{defect_id}':\n{missing_list}"
        )

    folder_structure = context.get("folder_structure", [])
    total_files = sum(len(f.get("files", [])) for f in folder_structure)
    print(
        f"[BUG FIXER] Defect: '{defect_id}' | "
        f"Folders: {len(folder_structure)} | Files listed: {total_files}"
    )

    chain_result = run_bug_fixer_chain(context)

    phase2 = chain_result.get("phase_2_patch_application", {})
    fixed_files: Dict[str, str] = phase2.get("fixed_files", {})

    if persist and fixed_files:
        print(f"[BUG FIXER] Persisting {len(fixed_files)} fix(es) to Airtable...")
        all_file_stubs = _collect_all_file_stubs(folder_structure)
        persistence_summary = update_fixed_files_in_airtable(
            fixed_files,
            all_file_stubs,
            context.get("field_mappings", []),
        )
        chain_result["airtable_persistence"] = persistence_summary
    elif not fixed_files:
        print("[BUG FIXER] No fixed files produced — skipping Airtable update.")

    print(f"\n[BUG FIXER] Done.\n{'='*60}\n")
    return chain_result
