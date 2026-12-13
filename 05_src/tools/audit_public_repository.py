#!/usr/bin/env python3
"""Audit the files that the current .gitignore would expose publicly.

The script does not create a Git repository in the project.  It uses temporary
Git metadata to apply the real ignore rules, then reports size, symlink,
machine-path and secret-pattern findings without printing any matched value.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPORT_RELATIVE = Path(
    "08_logs/qa_20260724_public_repository_boundary.json"
)
MAX_PUBLIC_FILE_BYTES = 50 * 1024 * 1024
MAX_TEXT_SCAN_BYTES = 20 * 1024 * 1024

SECRET_PATTERNS = {
    "aws_access_key_id": re.compile(rb"AKIA[0-9A-Z]{16}"),
    "openai_style_key": re.compile(rb"sk-[A-Za-z0-9_-]{20,}"),
    "github_token": re.compile(rb"gh[pousr]_[A-Za-z0-9]{30,}"),
    "slack_token": re.compile(rb"xox[baprs]-[A-Za-z0-9-]{20,}"),
    "google_api_key": re.compile(rb"AIza[0-9A-Za-z_-]{30,}"),
    "private_key_block": re.compile(
        rb"BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY"
    ),
}
MACHINE_PATH_PATTERNS = {
    "macos_user_home": re.compile(
        rb"(?<![A-Za-z0-9_])/" rb"Users/[^/\s\"'`<>]+(?:/|$)"
    ),
    "linux_user_home": re.compile(
        rb"(?<![A-Za-z0-9_])/" rb"home/[^/\s\"'`<>]+(?:/|$)"
    ),
    "linux_root_home": re.compile(
        rb"(?<![A-Za-z0-9_])/" rb"root(?:/|(?=[\s\"'`<>]))"
    ),
    "macos_external_volume": re.compile(
        rb"(?<![A-Za-z0-9_])/" rb"Volumes/[^/\s\"'`<>]+(?:/|$)"
    ),
    "linux_external_mount": re.compile(
        rb"(?<![A-Za-z0-9_])/"
        rb"(?:mnt/[^/\s\"'`<>]+|media/[^/\s\"'`<>]+/[^/\s\"'`<>]+)"
        rb"(?:/|$)"
    ),
    "research_compute_mount": re.compile(
        rb"(?<![A-Za-z0-9_])/"
        rb"(?:data|scratch|work|workspace|gpfs|lustre|cluster|shared)"
        rb"/[^/\s\"'`<>]+(?:/|$)"
    ),
    "macos_private_runtime": re.compile(
        rb"(?<![A-Za-z0-9_])/" rb"(?:private/var/folders|var/folders)/"
    ),
    "local_software_prefix": re.compile(
        rb"(?<![A-Za-z0-9_])/" rb"(?:opt|usr/local)/[^/\s\"'`<>]+(?:/|$)"
    ),
    "macos_application": re.compile(
        rb"(?<![A-Za-z0-9_])/" rb"Applications/[^\"'`\r\n<>]+"
    ),
}

TECHNICAL_CHECK_NAMES = (
    "no_public_symlinks",
    "no_public_file_over_50_mib",
    "no_secret_pattern_findings",
    "no_machine_specific_paths",
)
RELEASE_POLICY_CHECK_NAMES = (
    "code_or_document_license_present",
    "all_data_rights_reviews_closed",
)


def discover_paths(root: Path) -> tuple[list[str], list[str]]:
    files: list[str] = []
    symlinks: list[str] = []
    for current, directory_names, file_names in os.walk(root, followlinks=False):
        current_path = Path(current)
        kept_directories: list[str] = []
        for name in directory_names:
            path = current_path / name
            relative = path.relative_to(root).as_posix()
            if name == ".git":
                continue
            if path.is_symlink():
                symlinks.append(relative)
            else:
                kept_directories.append(name)
        directory_names[:] = kept_directories
        for name in file_names:
            path = current_path / name
            relative = path.relative_to(root).as_posix()
            if path.is_symlink():
                symlinks.append(relative)
            elif path.is_file():
                files.append(relative)
    return sorted(files), sorted(symlinks)


def ignored_paths(root: Path, paths: list[str]) -> set[str]:
    if not paths:
        return set()
    with tempfile.TemporaryDirectory(prefix="china_tc_gitignore_") as temporary:
        subprocess.run(
            ["git", "init", "-q", temporary],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        command = [
            "git",
            f"--git-dir={Path(temporary) / '.git'}",
            f"--work-tree={root}",
            "check-ignore",
            "--no-index",
            "-z",
            "--stdin",
        ]
        completed = subprocess.run(
            command,
            input=("\0".join(paths) + "\0").encode(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if completed.returncode not in {0, 1}:
            raise RuntimeError(completed.stderr.decode(errors="replace"))
        return {
            value.decode()
            for value in completed.stdout.split(b"\0")
            if value
        }


def is_probably_text(data: bytes) -> bool:
    return b"\0" not in data[:8192]


def machine_path_pattern_names(data: bytes) -> list[str]:
    """Return path-policy matches without exposing the matched path values."""
    return [
        name
        for name, pattern in MACHINE_PATH_PATTERNS.items()
        if pattern.search(data)
    ]


def rights_status(root: Path) -> Counter[str]:
    rights_review = root / "00_admin/data_publication_review.csv"
    if not rights_review.is_file():
        return Counter({"missing_review_table": 1})
    with rights_review.open(newline="", encoding="utf-8-sig") as stream:
        return Counter(
            row["rights_review_status"] for row in csv.DictReader(stream)
        )


def audit(root: Path) -> dict[str, object]:
    files, symlinks = discover_paths(root)
    ignored = ignored_paths(root, files + symlinks)
    public_files = [path for path in files if path not in ignored]
    public_symlinks = [path for path in symlinks if path not in ignored]

    large_files: list[dict[str, object]] = []
    secret_findings: list[dict[str, str]] = []
    machine_path_findings: list[dict[str, str]] = []
    total_bytes = 0
    scanned_text_files = 0
    largest: list[tuple[int, str]] = []

    for relative in public_files:
        path = root / relative
        size = path.stat().st_size
        total_bytes += size
        largest.append((size, relative))
        if size > MAX_PUBLIC_FILE_BYTES:
            large_files.append({"path": relative, "size_bytes": size})
        if size > MAX_TEXT_SCAN_BYTES:
            continue
        data = path.read_bytes()
        if not is_probably_text(data):
            continue
        scanned_text_files += 1
        for pattern_name in machine_path_pattern_names(data):
            machine_path_findings.append(
                {"path": relative, "pattern": pattern_name}
            )
        for name, pattern in SECRET_PATTERNS.items():
            if pattern.search(data):
                secret_findings.append({"path": relative, "pattern": name})

    machine_path_files = sorted(
        {finding["path"] for finding in machine_path_findings}
    )
    rights = rights_status(root)
    license_files = [
        name
        for name in ("LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING")
        if (root / name).is_file()
    ]
    checks = {
        "no_public_symlinks": not public_symlinks,
        "no_public_file_over_50_mib": not large_files,
        "no_secret_pattern_findings": not secret_findings,
        "no_machine_specific_paths": not machine_path_files,
        "code_or_document_license_present": bool(license_files),
        "all_data_rights_reviews_closed": bool(rights)
        and set(rights).issubset({"cleared_include", "cleared_reference_only"}),
    }
    technical_checks = {
        name: checks[name] for name in TECHNICAL_CHECK_NAMES
    }
    release_policy_checks = {
        name: checks[name] for name in RELEASE_POLICY_CHECK_NAMES
    }
    largest = sorted(largest, reverse=True)[:10]
    return {
        "project_root_token": "PROJECT_ROOT",
        "candidate_file_count": len(public_files),
        "candidate_total_bytes": total_bytes,
        "ignored_file_count": len(files) - len(public_files),
        "text_files_scanned": scanned_text_files,
        "largest_candidate_files": [
            {"path": path, "size_bytes": size} for size, path in largest
        ],
        "public_symlinks": public_symlinks,
        "large_files": large_files,
        "secret_pattern_findings": secret_findings,
        "machine_path_files": machine_path_files,
        "machine_path_findings": machine_path_findings,
        "license_files": license_files,
        "data_rights_review_status": dict(sorted(rights.items())),
        "checks": checks,
        "checks_passed": int(sum(checks.values())),
        "checks_total": len(checks),
        "technical_checks": technical_checks,
        "technical_checks_passed": int(sum(technical_checks.values())),
        "technical_checks_total": len(technical_checks),
        "release_policy_checks": release_policy_checks,
        "release_policy_checks_passed": int(sum(release_policy_checks.values())),
        "release_policy_checks_total": len(release_policy_checks),
        "technical_boundary_pass": bool(all(technical_checks.values())),
        "public_release_ready": bool(all(checks.values())),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    report_group = parser.add_mutually_exclusive_group()
    report_group.add_argument(
        "--report",
        type=Path,
        help=(
            "Write the JSON report to this path. If omitted, the default report "
            "is written below --root."
        ),
    )
    report_group.add_argument(
        "--no-report",
        action="store_true",
        help="Print the report without writing a file (used by CI).",
    )
    parser.add_argument(
        "--require-release-ready",
        action="store_true",
        help=(
            "Also fail when license or data-rights checks are open. The default "
            "exit gate covers only technical publication safety."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    report = audit(root)
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    print(text, end="")
    report_path = None
    if not args.no_report:
        report_path = (
            args.report
            if args.report is not None
            else root / DEFAULT_REPORT_RELATIVE
        )
    if report_path:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        if (
            not report_path.is_file()
            or report_path.read_text(encoding="utf-8") != text
        ):
            report_path.write_text(text, encoding="utf-8")
    if not report["technical_boundary_pass"]:
        raise SystemExit(1)
    if args.require_release_ready and not report["public_release_ready"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
