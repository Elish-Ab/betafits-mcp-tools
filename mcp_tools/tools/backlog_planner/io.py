"""I/O Adapters for Backlog Planner."""

from typing import Dict, List, Any
import json


def parse_transcript_file(file_path: str) -> str:
    """Parse a transcript file into plain text."""
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    try:
        data = json.loads(content)
        if isinstance(data, dict) and 'transcript' in data:
            return data['transcript']
    except json.JSONDecodeError:
        pass
    
    return content


def format_backlog_item_for_display(item: Dict[str, Any]) -> str:
    """Format a backlog item for display."""
    classification = item.get('classification', {})
    pcf = item.get('linked_pcf', {})
    
    return f"""📋 {item.get('text', '')[:100]}
   Type: {classification.get('type', 'unknown').upper()}
   Confidence: {classification.get('confidence', 0.0):.0%}
   PCF: {pcf.get('pcf_name', 'Unknown')}
   Status: {item.get('status', 'unknown')}
"""


def convert_to_airtable_format(item: Dict[str, Any]) -> Dict[str, Any]:
    """Convert internal format to Airtable record."""
    classification = item.get('classification', {})
    pcf = item.get('linked_pcf', {})
    
    return {
        "Title": item.get('text', '')[:100],
        "Description": item.get('text', ''),
        "Type": classification.get('type', 'task').capitalize(),
        "Status": item.get('status', 'New').replace('_', ' ').title(),
        "Linked PCF": [pcf.get('pcf_id')] if pcf.get('pcf_id') else [],
        "Confidence Score": classification.get('confidence', 0.0)
    }
