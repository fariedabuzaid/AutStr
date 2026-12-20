"""Print the CHANGELOG.md section of one version (the release notes).

Usage: python3 .github/release_notes.py 4.1.0

The section runs from its heading "## v4.1.0 — ..." to the next `---`
separator or the next "## " heading. The heading itself is left out (the
release has its own title).
"""
import re
import sys

version = sys.argv[1].lstrip("v")
lines = open("CHANGELOG.md", encoding="utf-8").read().splitlines()
start = next((i for i, line in enumerate(lines)
              if re.match(rf"## v{re.escape(version)}(\s|$)", line)), None)
if start is None:
    sys.exit(f"CHANGELOG.md has no section for v{version}")
body = []
for line in lines[start + 1:]:
    if line.strip() == "---" or line.startswith("## "):
        break
    body.append(line)
print("\n".join(body).strip())
