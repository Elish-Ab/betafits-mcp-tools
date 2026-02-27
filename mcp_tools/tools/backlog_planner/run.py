"""Backlog Planner Tool - CLI entry point."""

import sys
import json
import argparse
import os

# Add parent to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from mcp_tools.services.backlog_planner import process_meeting


def main():
    parser = argparse.ArgumentParser(description='Backlog Planner - Process meetings and create backlog items')
    parser.add_argument('--meeting-id', help='Meeting record ID')
    parser.add_argument('--transcript-file', help='Path to transcript file')
    parser.add_argument('--transcript', help='Transcript text directly')
    parser.add_argument('--config', help='JSON config string')
    parser.add_argument('--output-json', action='store_true', help='Output as JSON')
    
    args = parser.parse_args()
    
    # Get transcript
    transcript = args.transcript or ""
    if args.transcript_file:
        with open(args.transcript_file, 'r') as f:
            transcript = f.read()
    
    if not transcript:
        print("Error: No transcript provided. Use --transcript or --transcript-file")
        sys.exit(1)
    
    # Parse config
    config = {"auto_classify": True, "require_approval": True}
    if args.config:
        config.update(json.loads(args.config))
    
    # Process
    result = process_meeting(
        source={
            "type": "meeting_transcript",
            "meeting_id": args.meeting_id or "manual",
            "transcript": transcript,
            "date": None
        },
        config=config
    )
    
    # Output
    if args.output_json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Processed: {result['processed']}")
        print(f"Items found: {result['summary'].get('total_items_found', 0)}")
        print(f"By type: {result['summary'].get('by_type', {})}")


if __name__ == "__main__":
    main()
