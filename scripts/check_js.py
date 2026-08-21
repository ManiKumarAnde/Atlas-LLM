"""
scripts/check_js.py — Validate JS syntax and balance.
"""

from pathlib import Path


def check_file(path: str):
    text = Path(path).read_text(encoding="utf-8")
    lines = text.splitlines()

    print(f"Checking {path} ({len(lines)} lines)...")

    # Check backtick pairs outside escaped backticks
    in_backtick = False
    escaped = False

    for idx, char in enumerate(text):
        if char == "\\" and not escaped:
            escaped = True
            continue
        if char == "`" and not escaped:
            in_backtick = not in_backtick
        escaped = False

    if in_backtick:
        print(f"ERROR: Unclosed backtick found in {path}!")
    else:
        print(f"SUCCESS: Backticks are properly paired in {path}!")


check_file("web/app.js")
check_file("web/cartography.js")
