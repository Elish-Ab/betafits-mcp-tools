"""Prompt templates for backlog planner LLM interactions."""

from typing import Dict, Any


def build_classification_prompt(text: str) -> str:
    """Build prompt for classifying a single item."""
    return f"""Classify this text into: DEFECT, FEATURE, USER_STORY, or TASK.

Text: "{text}"

Respond with JSON:
{{
    "type": "defect|feature|user_story|task",
    "confidence": 0.0-1.0,
    "reasoning": "explanation"
}}"""


def build_extraction_prompt(transcript: str, active_pcfs: list = None) -> str:
    """Build prompt for extracting items from transcript."""
    return f"""Extract action items from this meeting transcript.

Transcript:
{transcript}

Respond with JSON:
{{
    "items": [
        {{
            "text": "action item",
            "type": "defect|feature|user_story|task",
            "confidence": 0.0-1.0
        }}
    ]
}}"""


def build_pcf_linking_prompt(item_text: str, available_pcfs: list) -> str:
    """Build prompt for linking item to PCF."""
    return f"""Link this item to the most relevant PCF.

Item: "{item_text}"
Available PCFs: {available_pcfs}

Respond with JSON:
{{
    "pcf_id": "PCF-ID or UNKNOWN",
    "confidence": 0.0-1.0
}}"""
