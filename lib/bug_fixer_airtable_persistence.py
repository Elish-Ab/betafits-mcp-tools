"""Airtable persistence for the bug fixer — selectively updates fixed file records."""
from typing import Dict, List, Any

from lib.airtable_client import batch_update_records
from lib.config import DATA_STRATEGY_BASE_ID


def update_fixed_files_in_airtable(
    fixed_files: Dict[str, str],
    existing_file_records: List[Dict[str, Any]],
    field_mappings: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Selectively update only files that have been fixed.

    Matching strategy (in priority order):
      1. "Relative File Path" field
      2. "File Name" field

    For each matched file:
      - Build an update payload containing the corrected Source Code
      - Batch-update via batch_update_records() from airtable_client

    Files not present in fixed_files are skipped entirely.

    Args:
        fixed_files:            { filepath: corrected_source_code }
        existing_file_records:  file records from get_pcf_context_from_data_strategy
        field_mappings:         field mapping records (used to identify Source Code field name)

    Returns:
        { updated: int, skipped: int, updated_ids: [str] }
    """
    # Determine the Airtable field name for "Source Code" from field mappings
    source_code_field = "Source Code"  # default — matches what the generator writes
    for mapping in field_mappings:
        name = mapping.get("fields", {}).get("Current Name Field", "")
        if "source" in name.lower() and "code" in name.lower():
            source_code_field = name
            break

    updates: List[Dict[str, Any]] = []
    skipped: List[str] = []

    for file_record in existing_file_records:
        # File stubs from get_pcf_folder_structure are flat dicts:
        # {id, file_name, relative_path, description} — no nested "fields" key.
        file_path = (
            file_record.get("relative_path")
            or file_record.get("file_name")
        )

        if file_path in fixed_files:
            updates.append({
                "id":     file_record["id"],
                "fields": {source_code_field: fixed_files[file_path]},
            })
        else:
            skipped.append(file_path or file_record["id"])

    print(f"[BUG FIXER PERSIST] Updating {len(updates)} file(s), skipping {len(skipped)}.")
    for u in updates:
        print(f"  ✓ {u['id']}")
    if skipped:
        print(f"  – Skipped: {skipped}")

    if updates:
        batch_update_records("Files", updates, base_id=DATA_STRATEGY_BASE_ID)

    return {
        "updated":     len(updates),
        "skipped":     len(skipped),
        "updated_ids": [u["id"] for u in updates],
    }
