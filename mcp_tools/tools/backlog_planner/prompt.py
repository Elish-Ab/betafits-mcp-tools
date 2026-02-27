"""Prompt templates for Backlog Planner."""


def create_classification_prompt(text: str) -> str:
    """Create prompt for LLM classification."""
    return f"""Classify this text into: DEFECT, FEATURE, USER_STORY, or TASK.

Text: "{text}"

Respond with JSON:
{{
    "type": "defect|feature|user_story|task",
    "confidence": 0.0-1.0
}}"""


def create_extraction_prompt(transcript: str) -> str:
    """Create prompt for extracting items."""
    return f"""Extract action items from this meeting transcript:

{transcript}

Respond with JSON array of items with text and type."""
