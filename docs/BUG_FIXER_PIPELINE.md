# Bug Fixer Pipeline

The bug fixer is a **parallel pipeline** inside the `services/code_generator` service.
It shares the same rules layer (IO format, field mappings, libraries, coding/engineering
standards) as the code generator and runs independently without touching the code
generator pipeline.

---

## Architecture

```
Input: Defect ID (formula field, e.g. "Project Portal-QA Hub-bLI")
       ↓
apps/bug_fixer_cli/main.py          ← CLI entry point (testing / local inspection)
       ↓
services/code_generator/run.py      ← run_bug_fix() / prepare_bug_fix_context()
       ↓
workflows/langgraph/orchestrator/
  chains/bug_fixer_chain.py         ← V3 2-stage chain (Stage 1 → Stage 2)
       ↓
lib/bug_fixer_airtable_persistence.py  ← writes fixed files back to Data Strategy
```

The same pipeline is also triggered via the **LangGraph graph** when a message is
classified as a defect fix:

```
LangGraph graph (graph.py)
  mcp_brain_node → [routes to] → bug_fixer_node
                                       ↓
                             services/code_generator/run.py
                                       ↓
                             workflows/.../chains/bug_fixer_chain.py
```

---

## Data Sources

| What | Airtable Base | Used for |
|---|---|---|
| Defect records | Master's Project (`MASTERS_PROJECT_BASE_ID`) | Defect details, diagnosis, patch code |
| PCF records | Master's Project | Cross-base key (PCF ID) linking defect → codebase |
| Folder/file structure | Data Strategy (`DATA_STRATEGY_BASE_ID`) | Fetched for main PCF + all linked features |
| File source code | Data Strategy | Fetched in Stage 2 for selected folders only |
| IO format / field mappings | Data Strategy | Airtable write-back field mapping |
| Libraries, coding style, engineering standard | Shared docs/Airtable | LLM context for quality rules |

---

## Pipeline Stages

### Stage 1 — Lenient Folder Selection

**Goal:** Identify which folders *possibly* contain files relevant to the defect.

**Input:**
- Full folder/file structure (descriptions only, no source code) — merged from main PCF and all linked features, each folder prefixed `[Main: <name>]` or `[Feature: <name>]` so the LLM knows which codebase it belongs to
- Defect details: title, module, severity, steps to reproduce, diagnosis, fix plan, patch code

**LLM call:** `build_folder_select_prompt` → `call_llm` (Gemini 2.0 Flash)

**Output:**
```json
{
  "selected": [{ "folder_path": "...", "reason": "..." }],
  "rejected": [{ "folder_path": "...", "reason": "..." }]
}
```

**Design principle:** Selection is intentionally **lenient** — it is far better to include
an irrelevant folder than to exclude the folder that contains the target file.
Every folder must receive a verdict (selected or rejected) with a reason.

---

### Stage 2 — Combined File Analysis & Patch Application

**Goal:** Given full source code of selected folders, apply the patch or decline.

**Input:**
- Full source code of all files in Stage 1 selected folders
- Annotated codebase overview (every folder tagged SELECTED / REJECTED with Stage 1 reasons)
- **Hard-constraint list of PERMITTED FILE PATHS** — the only paths allowed in `fixed_files`
- Defect details + verbatim patch code from Airtable
- Coding style and engineering standard

**LLM call:** `build_combined_patch_prompt` → `call_llm` (Gemini 2.0 Flash)

**Output (apply):**
```json
{
  "decision": "apply",
  "target_file_path": "relative/path/to/file",
  "fixed_files": { "relative/path/to/file": "complete corrected source" },
  "edit_thinking": "...",
  "changes_justification": []
}
```

**Output (decline):**
```json
{
  "decision": "decline",
  "target_file_path": "",
  "fixed_files": {},
  "edit_thinking": "...",
  "decline_reason": "...",
  "changes_justification": []
}
```

**Design principle:** A wrong patch is significantly worse than no patch. When in
doubt the LLM must decline rather than apply a speculative fix.

---

## Chain Result Structure

`run_bug_fixer_chain` returns:

```json
{
  "defect": { ... },                         // Original defect Airtable record
  "file_structure": { "folders": [...] },    // Full folder/file listing (no source)
  "phase_1_folder_selection": {
    "selected": [{ "folder_path": "...", "reason": "..." }],
    "rejected": [{ "folder_path": "...", "reason": "..." }]
  },
  "phase_2_patch_application": {
    "decision": "apply | decline",
    "target_file_path": "...",
    "fixed_files": { "path": "source" },
    "edit_thinking": "...",
    "changes_justification": [],
    "decline_reason": ""
  },
  "summary": {
    "defect_title": "...",
    "target_file": "...",
    "files_fixed": [],
    "decision": "apply | decline"
  }
}
```

---

## Persistence

`lib/bug_fixer_airtable_persistence.py` → `update_fixed_files_in_airtable`

- Matches each key in `fixed_files` (relative path) against all file stubs in the
  folder structure (by `Relative File Path` or `File Name`).
- Calls `batch_update_records` to write the corrected source code back to the
  Data Strategy Airtable base.

**Persistence status per entry point:**

| Entry point | `persist` value | Writes to Airtable? |
|---|---|---|
| CLI (`apps/bug_fixer_cli/main.py`) | `PERSIST_TO_AIRTABLE` flag (default `False`) | Only when flag is set to `True` |
| LangGraph (`bug_fixer_node.py`) | `True` (hardcoded) | **Yes — always** |

To enable Airtable write-back from the CLI, set `PERSIST_TO_AIRTABLE = True` in
`apps/bug_fixer_cli/main.py`. The LangGraph route always persists.

---

## File Layout

```
apps/
  bug_fixer_cli/
    main.py               ← CLI entry point (testing / local inspection)

services/
  code_generator/
    run.py                ← prepare_bug_fix_context(), run_bug_fix() (parallel pipeline)
    prompt.py             ← render_folder_overview, render_annotated_overview,
                            build_folder_select_prompt, build_combined_patch_prompt

workflows/
  langgraph/orchestrator/
    chains/
      bug_fixer_chain.py  ← V3 2-stage chain orchestrator
    nodes/
      bug_fixer_node.py   ← thin LangGraph node wrapper
    graph.py              ← wires bug_fixer_node into the graph
    nodes/
      brain_node.py       ← routes "bug_fixer" messages to bug_fixer_node

lib/
  bug_fixer_airtable_persistence.py  ← writes fixed files to Airtable
  airtable_client.py                 ← get_defect_record_by_id, get_pcf_folder_structure,
                                        get_files_source_code
  config.py                          ← DATA_STRATEGY_BASE_ID, MASTERS_PROJECT_BASE_ID
  state.py                           ← bug_fixer_output field in WorkflowState
```

---

## CLI Usage

```bash
# Run bug fixer for a specific defect (Airtable write disabled by default)
python -m apps.bug_fixer_cli.main "Project Portal-QA Hub-bLI"

# Output written to:
# bug_fixer_output/<sanitized_id>/result.json    — full chain result
# bug_fixer_output/<sanitized_id>/<file_path>    — patched source file(s)
```

To enable Airtable write-back from the CLI, set `PERSIST_TO_AIRTABLE = True` in
[apps/bug_fixer_cli/main.py](../apps/bug_fixer_cli/main.py).

---

## LangGraph Workflow Integration

### How the bug fixer connects to the LangGraph graph

The bug fixer is a first-class node in the LangGraph orchestrator graph. The flow is:

```
START
  │
  ▼
mcp_brain_node                          ← LLM classifies state["message"]
  │
  │  route_after_brain(state)
  │  reads state["next_node"]
  │
  ├── "code_generator" ──► code_generator_node ──► END
  ├── "bug_fixer"      ──► bug_fixer_node       ──► END   ← new
  ├── "code_reviewer"  ──► code_reviewer_node   ──► END
  └── anything else   ──────────────────────────────────► END
```

### Files changed to integrate the bug fixer

| File | Change |
|---|---|
| `lib/state.py` | Added `bug_fixer_output: Optional[Dict[str, Any]]` field to `WorkflowState` |
| `workflows/langgraph/orchestrator/nodes/brain_node.py` | Added `"bug_fixer"` to `AVAILABLE_NODES`; extended routing prompt with Defect ID description and examples |
| `workflows/langgraph/orchestrator/graph.py` | Imported `bug_fixer_node`; added `"bug_fixer"` branch to `route_after_brain`; registered node and edge in `create_graph()` |
| `workflows/langgraph/orchestrator/nodes/bug_fixer_node.py` | Implemented node: reads Defect ID from `state["message"]`, calls `run_bug_fix(persist=True)`, writes output to disk, stores result in `state["bug_fixer_output"]` |

### Input / Output contract

**Input** (how to invoke the graph):

```python
from workflows.langgraph.orchestrator.graph import workflow

result = workflow.invoke({
    "message": "Project Portal-Login -0lm",   # Defect ID
    "next_node": None,
    "code_generator_output": None,
    "bug_fixer_output": None,
    "error": None,
})
```

`state["message"]` is currently assumed to be the **Defect ID itself** — the formula
field value from the Master's Project Defects table (e.g. `"Project Portal-Login -0lm"`).

> **TODO:** If the workflow is later invoked with a richer natural language message
> (e.g. a Slack message like "please fix defect Project Portal-Login -0lm"), an LLM
> extraction step should be added at the top of `bug_fixer_node.py` to parse the
> Defect ID out of the message before passing it to `run_bug_fix()`. For now,
> `message == Defect ID` is the only supported format.

**Output** written to `state["bug_fixer_output"]`:

```json
{
  "defect": { ... },
  "file_structure": { "folders": [...] },
  "phase_1_folder_selection": {
    "selected": [{ "folder_path": "...", "reason": "..." }],
    "rejected": [{ "folder_path": "...", "reason": "..." }]
  },
  "phase_2_patch_application": {
    "decision": "apply | decline",
    "target_file_path": "...",
    "fixed_files": { "path": "corrected source" },
    "edit_thinking": "...",
    "changes_justification": [],
    "decline_reason": ""
  },
  "summary": {
    "defect_title": "...",
    "affected_module": "...",
    "target_file": "...",
    "files_fixed": [],
    "decision": "apply | decline"
  },
  "airtable_persistence": {
    "updated": 1,
    "skipped": 0,
    "updated_ids": ["recXXXXXX"]
  }
}
```

`state["error"]` is set to an error string if `run_bug_fix()` raises an exception;
`state["bug_fixer_output"]` will be `None` in that case.

### Disk output (same as CLI)

The LangGraph node writes identical output to the CLI:

```
bug_fixer_output/<sanitized_defect_id>/
    result.json          — full chain result dict
    <relative_file_path> — each patched source file (if decision == "apply")
```

### Brain node routing

The `mcp_brain_node` uses the following description to route to `bug_fixer`:

> "For fixing a defect or bug in an existing repository. The message will be a
> Defect ID — a compact identifier in the format `<Project>-<Module>-<ShortID>`
> where the short ID may contain letters, numbers, and spaces."

Examples used to guide the LLM: `"Project Portal-QA Hub-bLI"`, `"Project Portal-Login -0lm"`.

---

## Environment Variables

```
AIRTABLE_API_KEY=...
DATA_STRATEGY_BASE_ID=...        # Codebase (files, folders, PCF records)
MASTERS_PROJECT_BASE_ID=...      # Defects and PCF link records
OPENROUTER_API_KEY=...
```

See `.env.example` at the project root for all required values.
