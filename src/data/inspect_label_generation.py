
from pathlib import Path
import re

ROOT = Path(".")

skip_dirs = {
    ".git", ".venv", "venv", "node_modules",
    "__pycache__", ".idea"
}

pattern = re.compile(
    r"is_suspicious|suspicious.*=|=.*suspicious",
    re.IGNORECASE
)

print("Searching project files for suspicious-label generation...\n")

for path in ROOT.rglob("*"):
    if not path.is_file():
        continue

    if any(part in skip_dirs for part in path.parts):
        continue

    if path.suffix not in {".py", ".ipynb"}:
        continue

    try:
        content = path.read_text(encoding="utf-8")
    except Exception:
        continue

    lines = content.splitlines()

    matches = [
        (i, line.strip())
        for i, line in enumerate(lines, start=1)
        if pattern.search(line)
    ]

    if matches:
        print(f"\nFILE: {path}")

        for line_no, line in matches[:30]:
            print(f"Line {line_no}: {line[:250]}")
