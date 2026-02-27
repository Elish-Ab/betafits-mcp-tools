"""Airtable service for backlog planner."""

import os
from typing import Dict, Optional, Any
from datetime import datetime

from dotenv import load_dotenv
load_dotenv() 
# Load from environment variables
BASE_ID = os.getenv("AIRTABLE_MASTER_PROJECTS_BASE_ID", "")
AIRTABLE_TOKEN = os.getenv("AIRTABLE_API_TOKEN", "")

BACKLOG_ITEMS_TABLE = "Backlog Items"
DEFECTS_TABLE = "Defects"


def create_backlog_item(item: Dict[str, Any], use_defects_table: bool = False, draft: bool = False) -> Optional[Dict[str, Any]]:
    """Create a backlog item record in Airtable."""
    classification = item.get("classification", {})
    pcf_link = item.get("linked_pcf", {})
    
    fields = {
        "Title": _generate_title(item),
        "Description": item.get("text", ""),
        "Type": classification.get("type", "task").capitalize(),
        "Status": "Draft" if draft else "New",
        "Priority": item.get("suggested_priority", "Medium").capitalize(),
        "Source Quote": item.get("extracted_from", ""),
        "Created At": datetime.now().isoformat()
    }
    
    if pcf_link.get("pcf_id"):
        fields["Linked PCF"] = [pcf_link["pcf_id"]]
    
    fields["Confidence Score"] = classification.get("confidence", 0.0)
    
    # Mock return - replace with actual Airtable API call
    return {
        "id": f"rec_{datetime.now().timestamp()}",
        "fields": fields
    }


def _generate_title(item: Dict[str, Any]) -> str:
    """Generate a concise title from item text."""
    text = item.get("text", "")
    prefixes = ["we need to", "we should", "let's", "i think we"]
    text_lower = text.lower()
    
    for prefix in prefixes:
        if text_lower.startswith(prefix):
            text = text[len(prefix):].strip()
            break
    
    text = text[0].upper() + text[1:] if text else "Untitled Item"
    return text[:100] + "..." if len(text) > 100 else text


def link_to_meeting(item_id: str, meeting_id: str) -> bool:
    """Link a backlog item to its source meeting."""
    return True


def update_item_status(item_id: str, status: str) -> bool:
    """Update the status of a backlog item."""
    return True


def get_items_by_pcf(pcf_id: str) -> list:
    """Get all backlog items linked to a PCF."""
    return []
