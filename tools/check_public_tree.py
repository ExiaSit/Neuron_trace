#!/usr/bin/env python3
"""Check the complete Git index (including unchanged tracked blobs) before publishing."""
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = {
    ".py",
    ".js",
    ".txt",
    ".md",
    ".json",
    ".css",
    ".html",
    ".sh",
    ".gdb",
    ".example",
}
PRIVATE = re.compile(
    r"(?i)(^|/)(local|private|data|models|weights|outputs|runs|results|\.env[^/]*)(/|$)|\.local\.|(^|/)config\.json$"
)
RULES = {
    "address": re.compile(
        r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])|\[[0-9a-fA-F]*:[0-9a-fA-F:]+\]:(?=\d)"
    ),
    "host path": re.compile(
        r"(?i)/(?:home|media|mnt|users|volumes|srv|opt|root|data[/]disk\d*)/|[a-z]:\\\\(?:Users|data)\\\\"
    ),
    "secret": re.compile(
        r"(?i)-----BEGIN [A-Z ]*PRIVATE KEY|(?:gh[pousr]_|github_pat_)[A-Za-z0-9_]{20,}|(?:password|api_key|access_token)\s*[:=]\s*['\"][^'\"]{4,}"
    ),
    "remote": re.compile(r"(?i)\b(?:ssh|sftp|smb|nfs)://|\b[\w.-]+@[\w.-]+:[/\w]"),
    "section identifier": re.compile(r"\bP\d{5}-T\d{3}-R\d{3}-S\d{3}"),
}


def inspect(name, blob):
    path = Path(name)
    if PRIVATE.search(name) or (
        path.suffix not in SOURCE
        and name
        not in {
            ".gitignore",
            "tools/vaa3d-cnn3",
            "vendor/TRACEFLOW_LICENSE",
            "vendor/gcut/LICENSE",
        }
    ):
        yield "not a release source file"
    if b"\0" in blob:
        yield "binary content"
        return
    try:
        text = blob.decode("utf-8")
    except UnicodeDecodeError:
        yield "invalid UTF-8"
        return
    for number, line in enumerate(text.splitlines(), 1):
        if name == "requirements.txt" and re.fullmatch(r"[\w.-]+==[\d.]+", line):
            continue
        for label, rule in RULES.items():
            if rule.search(line):
                yield f"{number}: {label}"


def main():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)

    records = git("ls-files", "-s", "-z").split(b"\0")[:-1]
    bad = False
    for record in records:
        header, raw = record.split(b"\t", 1)
        mode, oid, stage = header.decode().split()
        name = raw.decode()
        if mode not in ("100644", "100755") or stage != "0":
            print(name, "unmerged entry, symlink or submodule")
            bad = True
            continue
        for problem in inspect(name, git("cat-file", "blob", oid)):
            print(f"{name}: {problem}")
            bad = True
    print("Checked", len(records), "staged files")
    return int(bad or not records)


if __name__ == "__main__":
    sys.exit(main())
