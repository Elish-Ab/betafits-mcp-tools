# services/code_reviewer/chain.py
"""LangChain pipeline for code review with proper repository/folder/file relationships.
Data Flow:
- Files have "Repositories (From Folders)" field to get related repositories
- Folders have "Repositories (Link to Repositories)" field linking to repositories
- Files have "Folders (Link To Folders)" to link to their folder
- The reviewer selects ONE best repository based on user message
- Reviews at THREE levels: repository, folder, and file
- Uses: BETAFITS_CODE_GRADING_RUBRIC.md, CODING_STYLE.md, ENGINEERING_STANDARD.md
"""

from typing import Dict, Any, List, Optional
import json
from lib.llm_client import call_llm
from lib.context_engine import build_reviewer_context, DEFAULT_PCF_TABLE
from services.code_reviewer.persistence import (
    persist_files_core_fields,
    persist_repository_core_fields,
    persist_review_results,
)


def extract_json_from_text(text: str) -> Any:
    """Extract JSON from text response."""
    import re
    json_pattern = r'```json\s*(\{.*?\}|\[.*?\])\s*```'
    matches = re.findall(json_pattern, text, re.DOTALL)
    
    if matches:
        try:
            return json.loads(matches[0])
        except json.JSONDecodeError:
            pass
    
    try:
        start_idx = text.find('{')
        if start_idx != -1:
            depth = 0
            for i, char in enumerate(text[start_idx:], start_idx):
                if char == '{':
                    depth += 1
                elif char == '}':
                    depth -= 1
                    if depth == 0:
                        json_str = text[start_idx:i+1]
                        return json.loads(json_str)
    except json.JSONDecodeError:
        pass
    
    return None


def prepare_context(
    pcf_record_id: Optional[str] = None,
    pcf_table: str = DEFAULT_PCF_TABLE,
) -> Dict[str, Any]:
    """Prepare all context needed for code review."""
    return build_reviewer_context(pcf_record_id=pcf_record_id, pcf_table=pcf_table)


def build_repository_with_files(
    repo_record: Dict[str, Any],
    folders: List[Dict[str, Any]],
    files: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Build a complete repository structure with its related folders and files.
    
    Relationships used:
    - Folders have "Repositories (Link to Repositories)" field
    - Files have "Repositories (From Folders)" field
    - Files have "Folders (Link To Folders)" field
    """
    repo_id = repo_record.get("id")
    repo_fields = repo_record.get("fields", {})
    
    repo_name = None
    for name_field in ["Name", "Repository Name", "name", "repository_name"]:
        if name_field in repo_fields:
            repo_name = repo_fields[name_field]
            break
    
    # Find folders linked to this repository via "Repositories (Link to Repositories)"
    repo_folders = []
    folder_ids_in_repo = set()
    
    for folder in folders:
        folder_fields = folder.get("fields", {})
        folder_id = folder.get("id")
        
        linked_repos = folder_fields.get("Repositories (Link to Repositories)", [])
        if not isinstance(linked_repos, list):
            linked_repos = [linked_repos] if linked_repos else []
        
        if repo_id in linked_repos:
            folder_ids_in_repo.add(folder_id)
            repo_folders.append({
                "id": folder_id,
                "fields": folder_fields,
                "files": []  # Will be populated below
            })
    
    # Find files via "Repositories (From Folders)" field
    repo_files = []
    for file_record in files:
        file_fields = file_record.get("fields", {})
        file_id = file_record.get("id")
        
        repos_from_folders = file_fields.get("Repositories (From Folders)", [])
        if not isinstance(repos_from_folders, list):
            repos_from_folders = [repos_from_folders] if repos_from_folders else []
        
        if repo_id in repos_from_folders:
            repo_files.append({"id": file_id, "fields": file_fields})
            
            # Also add to folder's files list
            file_folder_link = file_fields.get("Folders (Link To Folders)", [])
            if not isinstance(file_folder_link, list):
                file_folder_link = [file_folder_link] if file_folder_link else []
            
            for folder in repo_folders:
                if folder["id"] in file_folder_link:
                    folder["files"].append({"id": file_id, "fields": file_fields})
    
    return {
        "id": repo_id,
        "name": repo_name,
        "fields": repo_fields,
        "folders": repo_folders,
        "files": repo_files,
    }


def step1_select_best_repository(message: str, context: Dict[str, Any]) -> Dict[str, Any]:
    """Step 1: Select the BEST (single) repository matching the user's message."""
    repositories = context.get("repositories", [])
    folders = context.get("folders", [])
    files = context.get("files", [])
    
    if not repositories:
        return {"error": "No repositories found in Airtable", "selected_repository": None}
    
    repo_summaries = []
    for repo in repositories:
        repo_fields = repo.get("fields", {})
        repo_id = repo.get("id")
        
        name = None
        for name_field in ["Name", "Repository Name", "name", "repository_name"]:
            if name_field in repo_fields:
                name = repo_fields[name_field]
                break
        
        description = repo_fields.get("Description", repo_fields.get("description", ""))
        
        repo_with_files = build_repository_with_files(repo, folders, files)
        folder_count = len(repo_with_files.get("folders", []))
        file_count = len(repo_with_files.get("files", []))
        
        repo_summaries.append({
            "id": repo_id,
            "name": name or "Unknown",
            "description": description[:200] if description else "",
            "folder_count": folder_count,
            "file_count": file_count,
        })

    pcf_context = context.get("pcf_context")
    pcf_context_text = json.dumps(pcf_context, indent=2, default=str) if pcf_context else "None provided."
    pcf_documents_summary = context.get("pcf_documents_summary", "") or "None provided."
    
    prompt = f"""You are a repository selection assistant. Select ONE repository that best matches the user's review request.

USER'S REQUEST:
{message}

PCF CONTEXT (OPTIONAL):
{pcf_context_text}

PCF DOCUMENTS (OPTIONAL):
{pcf_documents_summary}

AVAILABLE REPOSITORIES:
{json.dumps(repo_summaries, indent=2)}

INSTRUCTIONS:
1. Analyze the user's message to understand what they want to review
2. Match to the most relevant repository by name (exact or partial match)
3. Select ONLY ONE repository - the BEST match
4. If user mentions "ROI", prefer exact match "ROI" over partial matches like "ROI-Workbook-Platform"

Respond with ONLY JSON:
```json
{{
    "selected_repository_id": "<id>",
    "repository_name": "<name>",
    "selection_reason": "<reason>"
}}
```
"""
    
    response = call_llm(prompt, model="google/gemini-2.0-flash-001")
    selection = extract_json_from_text(response)
    
    if not selection or "selected_repository_id" not in selection:
        # Fallback: find exact name match first
        for repo in repo_summaries:
            repo_name_lower = (repo.get("name") or "").lower()
            msg_lower = message.lower().strip()
            if repo_name_lower == msg_lower or f"review {repo_name_lower}" in msg_lower or f"review this {repo_name_lower}" in msg_lower:
                selection = {
                    "selected_repository_id": repo["id"],
                    "repository_name": repo["name"],
                    "selection_reason": "Exact name match"
                }
                break
        
        if not selection:
            best_repo = max(repo_summaries, key=lambda r: r.get("file_count", 0))
            selection = {
                "selected_repository_id": best_repo["id"],
                "repository_name": best_repo["name"],
                "selection_reason": "Fallback selection"
            }
    
    selected_repo_id = selection["selected_repository_id"]
    selected_repo = None
    for repo in repositories:
        if repo.get("id") == selected_repo_id:
            selected_repo = repo
            break
    
    if not selected_repo:
        for repo in repositories:
            repo_fields = repo.get("fields", {})
            for name_field in ["Name", "Repository Name", "name", "repository_name"]:
                if name_field in repo_fields:
                    if repo_fields[name_field] == selection.get("repository_name"):
                        selected_repo = repo
                        break
            if selected_repo:
                break
    
    if not selected_repo and repositories:
        selected_repo = repositories[0]
        selection["selection_reason"] = "Fallback to first repository"
    
    complete_repo = build_repository_with_files(selected_repo, folders, files) if selected_repo else None
    
    return {
        "selected_repository_id": selected_repo.get("id") if selected_repo else None,
        "selected_repository": complete_repo,
        "selection_info": selection,
    }


def _build_file_loc_map(repo_files: List[Dict[str, Any]]) -> Dict[str, int]:
    """Compute lines-of-code for every file in the repo."""
    loc_map: Dict[str, int] = {}
    for file_record in repo_files:
        file_fields = file_record.get("fields", {})
        fid = file_record.get("id")
        loc_field = file_fields.get("Lines of Code")
        if isinstance(loc_field, int) and loc_field > 0:
            loc_map[fid] = loc_field
        else:
            src = (file_fields.get("Source Code") or file_fields.get("source_code") or "").strip()
            loc_map[fid] = sum(1 for line in src.splitlines() if line.strip())
    return loc_map


# Predefined options for the Airtable "Room for Improvement" select field.
ROOM_FOR_IMPROVEMENT_OPTIONS = [
    "Improve Error Handling",
    "Add Input Validation",
    "Refactor for Readability",
    "Add Documentation",
    "Add Logging",
    "Modularize Code",
    "Improve Performance",
    "Add Tests",
    "Enhance Security",
    "Secure Secrets",
    "Manage Dummy Data",
    "Use Native APIs",
]


def _call_a_structure_analysis(
    repo_name: str,
    repo_id: str,
    repo_description: str,
    folder_summaries: List[Dict[str, Any]],
    engineering_standard: str,
    grading_rubric: str,
    coding_style: str,
    preferred_lib_names: List[str],
    pcf_context_text: str,
    pcf_documents_summary: str,
) -> Dict[str, Any]:
    """
    Call A — Structure & folder analysis.

    Focuses exclusively on folder layout, naming conventions, and separation
    of concerns against the Engineering Standard. No file source code needed.
    Returns folder-level grades and overall structural findings.
    """
    prompt = f"""You are a software architect reviewing the folder structure of the '{repo_name}' repository.

=== BETAFITS ENGINEERING STANDARD ===
{engineering_standard[:3000]}

=== BETAFITS CODE GRADING RUBRIC ===
{grading_rubric[:1500]}

=== CODING STYLE GUIDELINES ===
{coding_style[:600] if coding_style else "Standard best practices"}

=== PREFERRED LIBRARIES ===
{json.dumps(preferred_lib_names[:10], indent=2)}

=== PCF CONTEXT (OPTIONAL) ===
{pcf_context_text}

=== PCF DOCUMENTS (OPTIONAL) ===
{pcf_documents_summary}

=== REPOSITORY ===
Name: {repo_name}
ID: {repo_id}
Description: {repo_description}

FOLDERS ({len(folder_summaries)} total):
{json.dumps(folder_summaries, indent=2)}

=== YOUR TASK ===
Analyse ONLY the folder structure and architecture. Do NOT assess individual file code.
Evaluate:
1. Do top-level folders match the Engineering Standard (apps/, services/, workflows/, lib/, tests/)?
2. Is there clear separation of concerns between layers?
3. Are folder names snake_case and self-descriptive?
4. Are there any misplaced files or responsibilities?

Grade each folder (A–F) with a 1-sentence explanation.

Respond with ONLY this JSON:
```json
{{
    "structure_summary": "<2-3 sentences on overall architecture quality>",
    "engineering_standard_compliance": {{
        "folder_structure": "<compliant|partial|non-compliant>",
        "separation_of_concerns": "<compliant|partial|non-compliant>",
        "naming_conventions": "<compliant|partial|non-compliant>",
        "notes": "<brief note>"
    }},
    "structure_grade": "<A-F>",
    "folders": [
        {{
            "folder_id": "<id>",
            "folder_path": "<path>",
            "overall_grade": "<A-F>",
            "summary": "<1 sentence: what this folder does and if it follows the standard>",
            "file_count": <num>
        }}
    ],
    "structural_issues": ["<issue 1>", "<issue 2>"]
}}
```
"""
    response = call_llm(prompt, model="google/gemini-2.0-flash-001")
    return extract_json_from_text(response) or {}


def _call_b_file_batch(
    repo_name: str,
    file_batch: List[Dict[str, Any]],
    coding_style: str,
    engineering_standard: str,
    batch_num: int,
    total_batches: int,
) -> List[Dict[str, Any]]:
    """
    Call B — Per-file analysis (batches of 15).

    For each file: assess Bugginess (High/Medium/Low) and identify which
    Room for Improvement categories apply based on the actual source code.
    Results map directly to the Airtable Files table columns.
    """
    MAX_PREVIEW = 500
    options_str = ", ".join(f'"{o}"' for o in ROOM_FOR_IMPROVEMENT_OPTIONS)

    file_entries = []
    for file_record in file_batch:
        ff = file_record.get("fields", {})
        src = (ff.get("Source Code") or ff.get("source_code") or "").strip()
        preview = src[:MAX_PREVIEW]
        if len(src) > MAX_PREVIEW:
            preview += f"\n...[{len(src) - MAX_PREVIEW} more chars]"
        file_entries.append({
            "file_id": file_record.get("id"),
            "file_name": ff.get("File Name", ff.get("Name", "unknown")),
            "file_path": ff.get("Relative File Path", ff.get("Path", "")),
            "language": ff.get("Language", ""),
            "source_code_excerpt": preview,
        })

    prompt = f"""You are a code reviewer assessing individual files in the '{repo_name}' repository (batch {batch_num}/{total_batches}).

=== CODING STYLE GUIDELINES ===
{coding_style[:800] if coding_style else "Standard best practices"}

=== ENGINEERING STANDARD (summary) ===
{engineering_standard[:800]}

=== AVAILABLE "Room for Improvement" OPTIONS ===
Choose one or more from this exact list (comma-separated):
{options_str}

=== FILES TO REVIEW ===
{json.dumps(file_entries, indent=2)}

=== YOUR TASK ===
For EACH file:
- **bugginess**: "High" if there are likely runtime errors or crashes, "Medium" if there are code smells or logic issues, "Low" if the code is clean.
- **room_for_improvement**: One or more options from the list above that apply to this file, as a comma-separated string (e.g. "Add Documentation, Add Tests"). Use the EXACT option names.

Respond with ONLY this JSON array:
```json
[
    {{
        "file_id": "<id>",
        "file_name": "<name>",
        "file_path": "<path>",
        "language": "<lang>",
        "bugginess": "<High|Medium|Low>",
        "room_for_improvement": "<option1, option2, ...>"
    }}
]
```
"""
    response = call_llm(prompt, model="google/gemini-2.0-flash-001")
    result = extract_json_from_text(response)
    return result if isinstance(result, list) else []


def _call_c_repo_summary(
    repo_name: str,
    repo_id: str,
    structure_analysis: Dict[str, Any],
    file_results: List[Dict[str, Any]],
    grading_rubric: str,
    preferred_lib_names: List[str],
) -> Dict[str, Any]:
    """
    Call C — Overall repo summary.

    Takes the structure analysis (Call A) and file-level findings (Call B)
    to produce overall grades and recommendations for the repository.
    """
    # Aggregate bugginess counts
    bug_counts = {"High": 0, "Medium": 0, "Low": 0}
    for f in file_results:
        b = (f.get("bugginess") or "").capitalize()
        if b in bug_counts:
            bug_counts[b] += 1

    # Top improvements (frequency)
    improvement_freq: Dict[str, int] = {}
    for f in file_results:
        raw = f.get("room_for_improvement") or ""
        for item in raw.split(","):
            item = item.strip()
            if item:
                improvement_freq[item] = improvement_freq.get(item, 0) + 1
    top_improvements = sorted(improvement_freq, key=lambda k: improvement_freq[k], reverse=True)[:5]

    prompt = f"""You are a senior engineering reviewer producing the final summary for the '{repo_name}' repository.

=== BETAFITS CODE GRADING RUBRIC ===
{grading_rubric}

=== PREFERRED LIBRARIES ===
{json.dumps(preferred_lib_names[:10], indent=2)}

=== STRUCTURE ANALYSIS RESULTS ===
{json.dumps(structure_analysis, indent=2)}

=== FILE ANALYSIS SUMMARY ===
Total files reviewed: {len(file_results)}
Bugginess breakdown: {json.dumps(bug_counts)}
Top improvement areas: {json.dumps(top_improvements)}

=== YOUR TASK ===
Based on the structure analysis and file findings, produce the overall repository grades and recommendations.
Be concise. Use the grading rubric for the 9 grade categories.

Respond with ONLY this JSON:
```json
{{
    "repo_id": "{repo_id}",
    "name": "{repo_name}",
    "overall_grade": "<A-F>",
    "summary": "<2-3 sentence overall assessment>",
    "suggestions": ["<top suggestion 1>", "<top suggestion 2>", "<top suggestion 3>"],
    "libraries_used": [],
    "security_flags": [],
    "grades": {{
        "repo_structure": "<A-F>",
        "code_quality": "<A-F>",
        "documentation": "<A-F>",
        "security_practices": "<A-F>",
        "modularity_testability": "<A-F>",
        "dependency_management": "<A-F>",
        "performance": "<A-F>",
        "error_handling": "<A-F>",
        "style_guide_compliance": "<A-F>"
    }}
}}
```
"""
    response = call_llm(prompt, model="google/gemini-2.0-flash-001")
    return extract_json_from_text(response) or {}


def step2_grade_repository(selected_repo: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
    """
    Step 2: Three-call grading pipeline.

    Call A — Structure & folder analysis (no source code).
    Call B  — Per-file Bugginess + Room for Improvement (batches of 15).
    Call C  — Overall repo summary combining A + B findings.
    """
    if not selected_repo:
        return {"error": "No repository selected for review"}

    grading_rubric = context.get("grading_rubric", "")
    coding_style = context.get("coding_style", "")
    engineering_standard = context.get("engineering_standard", "")
    preferred_libraries = context.get("preferred_libraries", [])
    pcf_context = context.get("pcf_context")
    pcf_context_text = json.dumps(pcf_context, indent=2, default=str) if pcf_context else "None provided."
    pcf_documents_summary = context.get("pcf_documents_summary", "") or "None provided."

    preferred_lib_names: List[str] = []
    for lib in preferred_libraries:
        fields = lib.get("fields", {})
        for name_field in ["Name", "Library Name", "Package Name", "name"]:
            if name_field in fields:
                preferred_lib_names.append(fields[name_field])
                break

    repo_name = selected_repo.get("name", "Unknown Repository")
    repo_id = selected_repo.get("id", "")
    repo_fields = selected_repo.get("fields", {})
    repo_folders = selected_repo.get("folders", [])
    repo_files = selected_repo.get("files", [])

    file_loc_map = _build_file_loc_map(repo_files)

    # Build folder summaries (path + file count + sample file names — no source code)
    folder_summaries: List[Dict[str, Any]] = []
    for folder in repo_folders:
        folder_fields = folder.get("fields", {})
        folder_files = folder.get("files", [])
        folder_path = (
            folder_fields.get("Folder Path")
            or folder_fields.get("Path")
            or folder_fields.get("Folder: ROI")
            or folder_fields.get("Folder")
            or "Unknown"
        )
        sample_files = [
            {
                "file_name": f.get("fields", {}).get("File Name", "unknown"),
                "language": f.get("fields", {}).get("Language", ""),
            }
            for f in folder_files[:3]
        ]
        folder_summaries.append({
            "folder_id": folder.get("id"),
            "path": folder_path,
            "description": (folder_fields.get("Description", "") or "")[:80],
            "file_count": len(folder_files),
            "sample_files": sample_files,
        })

    # ── Call A: structure & folder analysis ──────────────────────────────────
    print("  Call A: Analysing folder structure...")
    structure_analysis = _call_a_structure_analysis(
        repo_name=repo_name,
        repo_id=repo_id,
        repo_description=repo_fields.get("Description", "No description"),
        folder_summaries=folder_summaries,
        engineering_standard=engineering_standard,
        grading_rubric=grading_rubric,
        coding_style=coding_style,
        preferred_lib_names=preferred_lib_names,
        pcf_context_text=pcf_context_text,
        pcf_documents_summary=pcf_documents_summary,
    )
    print(f"    Structure grade: {structure_analysis.get('structure_grade', 'N/A')}")
    print(f"    Folders graded: {len(structure_analysis.get('folders', []))}")

    # ── Call B+: per-file analysis in batches of 15 ──────────────────────────
    FILE_BATCH_SIZE = 15
    all_file_results: List[Dict[str, Any]] = []
    batches = [repo_files[i:i + FILE_BATCH_SIZE] for i in range(0, len(repo_files), FILE_BATCH_SIZE)]
    total_batches = len(batches)
    print(f"  Call B: Reviewing {len(repo_files)} files in {total_batches} batch(es)...")

    for batch_num, batch in enumerate(batches, start=1):
        batch_results = _call_b_file_batch(
            repo_name=repo_name,
            file_batch=batch,
            coding_style=coding_style,
            engineering_standard=engineering_standard,
            batch_num=batch_num,
            total_batches=total_batches,
        )
        # Stamp LOC from our pre-computed map
        for entry in batch_results:
            fid = entry.get("file_id")
            if fid and fid in file_loc_map:
                entry["lines_of_code"] = file_loc_map[fid]
        # Ensure every file in the batch has an entry (fallback if LLM skipped it)
        returned_ids = {e.get("file_id") for e in batch_results}
        for file_record in batch:
            fid = file_record.get("id")
            if fid not in returned_ids:
                ff = file_record.get("fields", {})
                batch_results.append({
                    "file_id": fid,
                    "file_name": ff.get("File Name", ff.get("Name", "unknown")),
                    "file_path": ff.get("Relative File Path", ff.get("Path", "")),
                    "language": ff.get("Language", ""),
                    "bugginess": "Medium",
                    "room_for_improvement": "Refactor for Readability",
                    "lines_of_code": file_loc_map.get(fid, 0),
                })
        all_file_results.extend(batch_results)
        print(f"    Batch {batch_num}/{total_batches}: {len(batch_results)} files reviewed")

    # ── Call C: overall repo summary ─────────────────────────────────────────
    print("  Call C: Generating overall repo summary...")
    repo_summary = _call_c_repo_summary(
        repo_name=repo_name,
        repo_id=repo_id,
        structure_analysis=structure_analysis,
        file_results=all_file_results,
        grading_rubric=grading_rubric,
        preferred_lib_names=preferred_lib_names,
    )

    # ── Assemble final result ─────────────────────────────────────────────────
    folders_result = structure_analysis.get("folders") or [
        {
            "folder_id": f.get("id"),
            "folder_path": f.get("fields", {}).get("Folder Path", "Unknown"),
            "overall_grade": "C",
            "summary": "Review required",
            "file_count": len(f.get("files", [])),
        }
        for f in repo_folders
    ]

    return {
        "repo_id": repo_id,
        "name": repo_name,
        "overall_grade": repo_summary.get("overall_grade", "C"),
        "summary": repo_summary.get("summary", structure_analysis.get("structure_summary", "Review complete.")),
        "suggestions": repo_summary.get("suggestions", structure_analysis.get("structural_issues", [])),
        "libraries_used": repo_summary.get("libraries_used", []),
        "security_flags": repo_summary.get("security_flags", []),
        "engineering_standard_compliance": structure_analysis.get("engineering_standard_compliance", {
            "folder_structure": "unknown",
            "separation_of_concerns": "unknown",
            "naming_conventions": "unknown",
            "notes": "Review required",
        }),
        "grades": repo_summary.get("grades", {
            "repo_structure": "C", "code_quality": "C", "documentation": "C",
            "security_practices": "C", "modularity_testability": "C",
            "dependency_management": "C", "performance": "C",
            "error_handling": "C", "style_guide_compliance": "C",
        }),
        "folders": folders_result,
        "files": all_file_results,
    }


def run_code_reviewer_chain(
    message: str,
    persist_to_airtable: bool = True,
    pcf_record_id: Optional[str] = None,
    pcf_table: str = DEFAULT_PCF_TABLE,
) -> Dict[str, Any]:
    """
    Run the complete code reviewer chain.
    
    Reviews at THREE levels using:
    - BETAFITS_CODE_GRADING_RUBRIC.md
    - CODING_STYLE.md
    - ENGINEERING_STANDARD.md
    
    Levels:
    1. Repository level - overall grades + Engineering Standard compliance
    2. Folder level - grades and assessment per folder
    3. File level - bugginess and improvement suggestions
    """
    print("Code Reviewer: Preparing context...")
    context = prepare_context(pcf_record_id=pcf_record_id, pcf_table=pcf_table)
    
    print(f"  - Repositories: {len(context.get('repositories', []))}")
    print(f"  - Folders: {len(context.get('folders', []))}")
    print(f"  - Files: {len(context.get('files', []))}")
    print(f"  - Grading Rubric: {'Loaded' if context.get('grading_rubric') else 'Not found'}")
    print(f"  - Coding Style: {'Loaded' if context.get('coding_style') else 'Not found'}")
    print(f"  - Engineering Standard: {'Loaded' if context.get('engineering_standard') else 'Not found'}")
    print(f"  - PCF Context: {'Loaded' if context.get('pcf_context') else 'Not found'}")
    print(f"  - PCF Documents: {len(context.get('pcf_documents', []))}")
    
    print("\nStep 1: Selecting best repository...")
    selection_result = step1_select_best_repository(message, context)
    
    if selection_result.get("error"):
        return {
            "error": selection_result["error"],
            "selected_repository_ids": [],
            "review": None,
            "context_used": {}
        }
    
    selected_repo = selection_result.get("selected_repository")
    selection_info = selection_result.get("selection_info", {})
    
    print(f"  Selected: {selected_repo.get('name') if selected_repo else 'None'}")
    print(f"  Reason: {selection_info.get('selection_reason', 'N/A')}")
    print(f"  Folders in repo: {len(selected_repo.get('folders', [])) if selected_repo else 0}")
    print(f"  Files in repo: {len(selected_repo.get('files', [])) if selected_repo else 0}")
    
    print("\nStep 2: Grading repository (repo/folder/file levels)...")
    review = step2_grade_repository(selected_repo, context)

    if review.get("error"):
        return {
            "error": review["error"],
            "selected_repository_ids": [selection_result.get("selected_repository_id")],
            "review": None,
            "context_used": {}
        }

    print(f"  Overall Grade: {review.get('overall_grade', 'N/A')}")
    print(f"  Engineering Standard: {review.get('engineering_standard_compliance', {}).get('folder_structure', 'N/A')}")
    print(f"  Folders reviewed: {len(review.get('folders', []))}")
    print(f"  Files reviewed: {len(review.get('files', []))}")

    airtable_updates: Dict[str, int] = {}
    if persist_to_airtable:
        try:
            if persist_repository_core_fields(review):
                airtable_updates["repositories"] = airtable_updates.get("repositories", 0) + 1
        except Exception as exc:
            print(f"  Warning: Failed to persist repository core fields: {exc}")

        try:
            file_count = persist_files_core_fields(review)
            if file_count:
                airtable_updates["files"] = airtable_updates.get("files", 0) + file_count
        except Exception as exc:
            print(f"  Warning: Failed to persist file core fields: {exc}")

        try:
            mapping_updates = persist_review_results(review, context.get("field_mappings", []))
            if mapping_updates:
                for key, value in mapping_updates.items():
                    airtable_updates[key] = airtable_updates.get(key, 0) + value
        except Exception as exc:
            print(f"  Warning: Failed to persist review via field mappings: {exc}")

        if airtable_updates:
            print(f"  Airtable updates: {airtable_updates}")

    return {
        "selected_repository_ids": [selection_result.get("selected_repository_id")],
        "review": {
            "repositories": [review]
        },
        "context_used": {
            "repositories_count": len(context.get("repositories", [])),
            "total_folders_count": len(context.get("folders", [])),
            "total_files_count": len(context.get("files", [])),
            "standards_used": ["BETAFITS_CODE_GRADING_RUBRIC.md", "CODING_STYLE.md", "ENGINEERING_STANDARD.md"],
            "per_repository_filtered": {
                review.get("name", "Unknown"): {
                    "folders_count": len(selected_repo.get("folders", [])) if selected_repo else 0,
                    "files_count": len(selected_repo.get("files", [])) if selected_repo else 0,
                }
            },
            "airtable_updates": airtable_updates,
            "pcf_context_present": bool(context.get("pcf_context")),
            "pcf_context_error": context.get("pcf_context_error"),
            "pcf_documents_count": len(context.get("pcf_documents", [])),
            "documents_context_error": context.get("documents_context_error"),
        }
    }
