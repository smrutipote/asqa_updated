"""Shared helpers for parsing JSON out of LLM responses."""

import json
import re


def parse_json_response(text: str):
    """Parse JSON from an LLM response that may be wrapped in markdown fences.

    Handles:
      - ```json\\n{...}\\n```
      - ```\\n{...}\\n```
      - {...} raw
      - text preamble or trailing whitespace around the JSON block
    """
    if text is None:
        raise ValueError("Empty response from model")

    stripped = text.strip()

    fence = re.search(r"```(?:json)?\s*\n(.*?)\n```", stripped, re.DOTALL)
    if fence:
        stripped = fence.group(1).strip()

    if not stripped.startswith("{") or not stripped.endswith("}"):
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start != -1 and end > start:
            stripped = stripped[start:end + 1]

    return json.loads(stripped)
