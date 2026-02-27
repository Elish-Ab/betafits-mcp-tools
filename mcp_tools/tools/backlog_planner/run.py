"""Backlog Planner Tool - Process meetings and create backlog items."""

import sys
import json
import argparse
import os
import re
from datetime import datetime
from typing import Dict, List, Optional, Any

# Load environment variables
from dotenv import load_dotenv
load_dotenv()


# Configuration from environment
BASE_ID = os.getenv("AIRTABLE_MASTER_PROJECTS_BASE_ID", "")
AIRTABLE_TOKEN = os.getenv("AIRTABLE_API_TOKEN", "")


# Classification rules
CLASSIFICATION_RULES = {
    "defect": {
        "keywords": ["bug", "error", "crash", "fix", "broken", "doesn't work", "failed"],
        "priority": 1
    },
    "user_story": {
        "keywords": ["as a user", "as an admin", "i want to", "so that i can"],
        "priority": 2
    },
    "feature": {
        "keywords": ["feature", "add", "create", "build", "implement", "should have"],
        "priority": 3
    },
    "task": {
        "keywords": ["need to", "update", "organize", "configure", "migrate"],
        "priority": 4
    }
}


def classify_item(text: str) -> Dict[str, Any]:
    """Classify item type based on content."""
    text_lower = text.lower()
    scores = {}
    
    for item_type, rules in CLASSIFICATION_RULES.items():
        score = sum(1 for kw in rules["keywords"] if kw in text_lower) * 0.3
        scores[item_type] = {"score": min(score, 1.0), "priority": rules["priority"]}
    
    # Find best match
    best_type = max(scores.keys(), key=lambda k: scores[k]["score"] + (0.1 * (5 - scores[k]["priority"])))
    best_score = scores[best_type]["score"]
    
    if best_score < 0.2:
        best_type = "task"
        best_score = 0.3
    
    return {"type": best_type, "confidence": round(best_score, 2)}


def link_to_pcf(text: str, active_pcfs: List[str] = None) -> Dict[str, Any]:
    """Link item to PCF."""
    text_lower = text.lower()
    active_pcfs = active_pcfs or []
    
    pcf_map = {
        "backlog planner": "PCF-BacklogPlanner",
        "pcf parser": "PCF-Parser",
        "code generator": "PCF-CodeGen",
        "slack bot": "PCF-SlackBot",
        "project portal": "PCF-Portal"
    }
    
    for keyword, pcf_id in pcf_map.items():
        if keyword in text_lower:
            return {"pcf_id": pcf_id, "confidence": 0.95}
    
    if active_pcfs:
        return {"pcf_id": active_pcfs[0], "confidence": 0.6}
    
    return {"pcf_id": "PROJECT", "confidence": 0.5}


def extract_action_items(transcript: str) -> List[Dict[str, Any]]:
    """Extract action items from transcript."""
    items = []
    segments = re.split(r'(?<=[.!?])\s+', transcript)
    
    action_indicators = [
        r"\bneed\s+to\b", r"\bshould\b", r"\bfix\b",
        r"\bcreate\b", r"\bbuild\b", r"\bbug\b", r"\bfeature\b"
    ]
    
    for segment in segments:
        segment = segment.strip()
        if len(segment) < 20:
            continue
        text_lower = segment.lower()
        if any(re.search(p, text_lower) for p in action_indicators):
            items.append({"text": segment, "extracted_from": segment})
    
    return items


def create_backlog_item(item: Dict[str, Any]) -> Dict[str, Any]:
    """Create item in Airtable (mock for now)."""
    # TODO: Implement actual Airtable API call
    return {"id": f"rec_{datetime.now().timestamp()}"}


def process_meeting(source: Dict[str, Any], config: Dict[str, Any] = None) -> Dict[str, Any]:
    """Process meeting transcript and create backlog items."""
    config = config or {}
    transcript = source.get("transcript", "")
    
    if not transcript:
        return {"processed": False, "error": "No transcript", "items": []}
    
    # Extract items
    action_items = extract_action_items(transcript)
    
    # Process each item
    items_created = []
    for item in action_items:
        item["classification"] = classify_item(item["text"])
        item["linked_pcf"] = link_to_pcf(item["text"], config.get("active_pcfs", []))
        
        # Determine status
        conf = item["classification"]["confidence"]
        if conf < config.get("confidence_threshold", 0.7):
            item["status"] = "needs_review"
        elif config.get("require_approval", True) and conf < 0.9:
            item["status"] = "pending_approval"
            create_backlog_item(item)
        else:
            item["status"] = "created"
            create_backlog_item(item)
        
        items_created.append(item)
    
    # Count by type
    by_type = {}
    for item in items_created:
        t = item["classification"].get("type", "unknown")
        by_type[t] = by_type.get(t, 0) + 1
    
    return {
        "processed": True,
        "meeting_id": source.get("meeting_id"),
        "items_created": items_created,
        "summary": {"total": len(items_created), "by_type": by_type}
    }


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(description='Backlog Planner - Process meetings')
    parser.add_argument('--meeting-id', help='Meeting record ID')
    parser.add_argument('--transcript-file', required=True, help='Path to transcript file')
    parser.add_argument('--output-json', action='store_true', help='Output as JSON')
    
    args = parser.parse_args()
    
    # Read transcript
    with open(args.transcript_file, 'r') as f:
        transcript = f.read()
    
    # Process
    result = process_meeting(
        source={"type": "meeting_transcript", "meeting_id": args.meeting_id, "transcript": transcript},
        config={"auto_classify": True, "require_approval": True}
    )
    
    # Output
    if args.output_json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Processed: {result['processed']}")
        print(f"Items found: {result['summary']['total']}")
        print(f"By type: {result['summary']['by_type']}")
        for i, item in enumerate(result['items_created'][:5], 1):
            print(f"  {i}. [{item['classification']['type'].upper()}] {item['text'][:60]}...")


if __name__ == "__main__":
    main()
