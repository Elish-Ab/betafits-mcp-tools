"""Prompt templates for Backlog Planner tool."""


def create_review_prompt(title: str, item_type: str, description: str) -> str:
    """Create prompt for reviewing a backlog item."""
    return f"""Review this backlog item:

Title: {title}
Type: {item_type}
Description: {description}

Respond with JSON:
{{
    "approved": true/false,
    "feedback": "review comments",
    "suggested_changes": {{
        "title": "improved title if needed",
        "priority": "suggested priority"
    }}
}}"""


def create_extraction_prompt(transcript: str) -> str:
    """Create prompt for extracting items from transcript."""
    return f"""Extract all action items from this meeting transcript:

{transcript}

For each item, identify:
1. The action item text
2. Type: defect/feature/user_story/task
3. Who mentioned it (if clear)

Respond with JSON array of items."""
