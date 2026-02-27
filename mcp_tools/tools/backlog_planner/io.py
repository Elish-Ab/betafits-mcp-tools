"""I/O utilities for Backlog Planner."""

import json
from typing import Dict, Any


def parse_transcript_file(file_path: str) -> str:
    """Read transcript from file."""
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Try to parse as JSON
    try:
        data = json.loads(content)
        if isinstance(data, dict) and 'transcript' in data:
            return data['transcript']
    except json.JSONDecodeError:
        pass
    
    return content


def format_output(result: Dict[str, Any], as_json: bool = False) -> str:
    """Format result for output."""
    if as_json:
        return json.dumps(result, indent=2)
    
    lines = [
        f"Processed: {result['processed']}",
        f"Items found: {result['summary']['total']}",
        f"By type: {result['summary']['by_type']}"
    ]
    return "\n".join(lines)
