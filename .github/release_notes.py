"""Print the release notes or the announcement of one version.

Usage: python3 -I .github/release_notes.py [--title | --body] 4.1.0

Without an option: the CHANGELOG.md section of the version (the release
notes). The section runs from its heading "## v4.1.0 — ..." to the next `---`
separator or the next "## " heading. The heading itself is left out (the
release has its own title).

With --title: the title of the announcement docs/announcements/v4.1.0.md
(its first line "# <title>" without the "# "), empty if the file is missing
or has no such line. With --body: the rest of the announcement, unchanged
(indentation and trailing newline kept), empty if the file is missing.

The files come from a commit the release agent prepared, and the release
workflows (release.yml, announce.yml) run this script with a write token in
their environment. So a file is read only if it is a regular file inside the
checkout and no part of its path is a symlink: a link to /proc/self/environ
would otherwise put the token into a PR, a release or a public Discussions
post (#87).
"""
import os
import re
import stat
import sys

ROOT = os.path.realpath(os.getcwd())


def safe_read(path):
    """Text of `path` (relative to the checkout), refusing symlinks and paths outside it."""
    full = os.path.join(ROOT, path)
    if os.path.realpath(full) != os.path.normpath(full):
        sys.exit(f"{path}: refusing a path that contains a symlink or leaves the checkout")
    # O_NONBLOCK: a FIFO must not block the open before the check below.
    fd = os.open(full, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        sys.exit(f"{path}: not a regular file")
    with os.fdopen(fd, encoding="utf-8") as f:
        return f.read()


def announcement(version):
    """(title, body) of the announcement of `version`; empty strings if there is none."""
    path = f"docs/announcements/v{version}.md"
    # lexists: a dangling symlink must reach safe_read and fail, not count as
    # "no announcement".
    if not os.path.lexists(os.path.join(ROOT, path)):
        return "", ""
    text = safe_read(path)
    first, _, rest = text.partition("\n")
    if first.startswith("# "):
        return first[2:].strip(), rest
    return "", text


def changelog_section(version):
    lines = safe_read("CHANGELOG.md").splitlines()
    start = next((i for i, line in enumerate(lines)
                  if re.match(rf"## v{re.escape(version)}(\s|$)", line)), None)
    if start is None:
        sys.exit(f"CHANGELOG.md has no section for v{version}")
    body = []
    for line in lines[start + 1:]:
        if line.strip() == "---" or line.startswith("## "):
            break
        body.append(line)
    return "\n".join(body).strip()


def main(argv):
    options = [a for a in argv if a.startswith("--")]
    args = [a for a in argv if not a.startswith("--")]
    if len(args) != 1 or len(options) > 1 or not set(options) <= {"--title", "--body"}:
        sys.exit("usage: release_notes.py [--title | --body] X.Y.Z")
    version = args[0].lstrip("v")
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        sys.exit(f"not a version: {version!r}")
    if options == ["--title"]:
        print(announcement(version)[0])
    elif options == ["--body"]:
        sys.stdout.write(announcement(version)[1])
    else:
        print(changelog_section(version))


if __name__ == "__main__":
    main(sys.argv[1:])
