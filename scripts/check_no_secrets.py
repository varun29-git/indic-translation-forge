#!/usr/bin/env python3
"""Fail if tracked source files appear to contain a credential or private key."""
from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

PATTERNS = {
    "AWS access key": re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    "Hugging Face token": re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    "Bedrock bearer token": re.compile(r"(?i)AWS_BEARER_TOKEN_BEDROCK\s*=\s*[^\s#]{8,}"),
    "private key": re.compile(r"-----BEGIN(?: [A-Z]+)? PRIVATE KEY-----"),
    "assigned secret": re.compile(r"(?i)(?:aws_secret_access_key|password|api[_-]?key|token)\\s*=\\s*['\\\"][^'\\\"]{12,}['\\\"]"),
    "quoted credential assignment": re.compile(
        r"""(?i)\b(?:aws_secret_access_key|password|api[_-]?key|token)\b\s*=\s*["'][^"']{12,}["']"""
    ),
}

def tracked(root: Path) -> list[Path]:
    result = subprocess.run(["git", "ls-files", "-z"], cwd=root, check=True, capture_output=True)
    return [root / value.decode() for value in result.stdout.split(b"\0") if value]

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracked", action="store_true", help="scan only Git-tracked text files")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    files = tracked(root) if args.tracked else [p for p in root.rglob("*") if p.is_file()]
    findings: list[str] = []
    for path in files:
        if path.name == Path(__file__).name or path.suffix in {".parquet", ".gz", ".bin"}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for label, pattern in PATTERNS.items():
            for match in pattern.finditer(text):
                line = text.count("\n", 0, match.start()) + 1
                findings.append(f"{path.relative_to(root)}:{line}: apparent {label}")
    if findings:
        raise SystemExit("Credential scan failed:\n" + "\n".join(findings))
    print(f"Credential scan passed: {len(files)} files inspected.")

if __name__ == "__main__":
    main()
