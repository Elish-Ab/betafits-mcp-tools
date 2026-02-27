"""Backlog Planner Service - Main entry point."""

from typing import Dict, List, Optional, Any
from datetime import datetime
import re
import os

from . import classifier, airtable_service


def process_meeting(
    source: Dict[str, Any],
    config: Optional[Dict[str, Any]] = None,
    context: Optional[Dict[str, Any]] = None,
    output: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Process a meeting transcript and create backlog items."""
    config = config or {}
    context = context or {}
    output = output or {}
    
    auto_classify = config.get("auto_classify", True)
    require_approval = config.get("require_approval", True)
    confidence_threshold = config.get("confidence_threshold", 0.7)
    default_project = config.get("default_project", "MCP Tools")
    use_defects_table = config.get("create_defects_table", False)
    
    try:
        transcript = source.get("transcript", "")
        if not transcript:
            return {"processed": False, "error": "No transcript", "items_created": [], "summary": {}}
        
        # Extract action items
        action_items = _extract_action_items(transcript, context)
        
        # Classify and link
        items_created = []
        for item in action_items:
            if auto_classify:
                item["classification"] = classifier.classify_item(item, context)
            item["linked_pcf"] = _link_to_pcf(item, context, default_project)
            
            # Create or queue
            conf = item["classification"].get("confidence", 0.0)
            if conf < confidence_threshold:
                item["status"] = "needs_review"
            elif require_approval and conf < 0.9:
                item["status"] = "pending_approval"
                record = airtable_service.create_backlog_item(item, use_defects_table, draft=True)
            else:
                item["status"] = "created"
                record = airtable_service.create_backlog_item(item, use_defects_table, draft=False)
            
            item["record_id"] = record.get("id") if record else None
            items_created.append(item)
        
        result = {
            "processed": True,
            "meeting_id": source.get("meeting_id"),
            "items_created": items_created,
            "summary": {
                "total_items_found": len(items_created),
                "by_type": _count_by_type(items_created)
            }
        }
        return result
        
    except Exception as e:
        return {"processed": False, "error": str(e), "items_created": [], "summary": {}}


def batch_process(meetings: List[Dict[str, Any]], config: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Process multiple meetings in batch."""
    return [process_meeting(m, config) for m in meetings]


def _extract_action_items(transcript: str, context: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract potential action items from transcript."""
    items = []
    segments = re.split(r'(?<=[.!?])\s+', transcript)
    
    for segment in segments:
        segment = segment.strip()
        if len(segment) < 20:
            continue
        if _is_action_item(segment):
            items.append({
                "text": segment,
                "extracted_from": segment,
                "timestamp": datetime.now().isoformat()
            })
    return items


def _is_action_item(text: str) -> bool:
    """Check if text represents an action item."""
    indicators = [
        r"\bneed\s+to\b", r"\bshould\b", r"\bmust\b",
        r"\bcreate\b", r"\bbuild\b", r"\bfix\b", r"\bupdate\b",
        r"\bbug\b", r"\bfeature\b", r"\bas\s+a\s+user\b"
    ]
    text_lower = text.lower()
    return any(re.search(p, text_lower) for p in indicators)


def _link_to_pcf(item: Dict[str, Any], context: Dict[str, Any], default_project: str) -> Dict[str, Any]:
    """Link item to appropriate PCF."""
    text = item.get("text", "").lower()
    active_pcfs = context.get("active_pcfs", [])
    
    pcf_keywords = {
        "pcf parser": "PCF-Parser",
        "pcf writer": "PCF-Writer",
        "code generator": "PCF-CodeGen",
        "code reviewer": "PCF-CodeReview",
        "slack bot": "PCF-SlackBot",
        "backlog planner": "PCF-BacklogPlanner",
        "project portal": "PCF-Portal",
        "data definer": "PCF-DataDefiner",
        "schema schemer": "PCF-SchemaSchemer",
        "field mapper": "PCF-FieldMapper",
        "langgraph": "PCF-LangGraph",
        "n8n": "PCF-N8N"
    }
    
    for keyword, pcf_id in pcf_keywords.items():
        if keyword in text:
            return {"pcf_id": pcf_id, "pcf_name": pcf_id, "confidence": 0.95}
    
    if active_pcfs:
        return {"pcf_id": active_pcfs[0], "pcf_name": "Unknown", "confidence": 0.6}
    
    return {"pcf_id": "PROJECT", "pcf_name": default_project, "confidence": 0.5}


def _count_by_type(items: List[Dict[str, Any]]) -> Dict[str, int]:
    """Count items by type."""
    counts = {}
    for item in items:
        item_type = item.get("classification", {}).get("type", "unknown")
        counts[item_type] = counts.get(item_type, 0) + 1
    return counts
