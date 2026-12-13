#!/usr/bin/env python3
"""Check the registered paper-pipeline entry points without running the models."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import re
import tokenize
from pathlib import Path, PurePosixPath


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY = PROJECT_ROOT / "05_src/paper_pipeline/code_registry.csv"
REQUIRED_COLUMNS = {
    "stage_id",
    "scientific_role",
    "stable_entrypoint",
    "validated_backend",
    "status",
    "normal_rerun_required",
}
ALLOWED_STATUS = {
    "canonical_entrypoint",
    "canonical_entrypoint_no_current_rerun",
    "frozen_validated_kernel",
}


def safe_relative_file(
    base: Path,
    project_root: Path,
    value: str,
    field: str,
    stage_id: str,
    errors: list[str],
) -> Path | None:
    """Resolve one repository-relative file and record a precise error."""
    if not value or "\\" in value:
        errors.append(f"stage {stage_id}: {field} is empty or not POSIX-style")
        return None
    relative = PurePosixPath(value)
    if (
        relative.is_absolute()
        or value != relative.as_posix()
        or "." in relative.parts
        or ".." in relative.parts
    ):
        errors.append(f"stage {stage_id}: unsafe {field}: {value}")
        return None
    path = base.joinpath(*relative.parts)
    try:
        path.resolve().relative_to(project_root.resolve())
    except ValueError:
        errors.append(f"stage {stage_id}: {field} resolves outside the project: {value}")
        return None
    if not path.is_file():
        errors.append(f"stage {stage_id}: missing {field}: {value}")
        return None
    if path.is_symlink():
        errors.append(f"stage {stage_id}: {field} must not be a symlink: {value}")
        return None
    return path


def compile_source(path: Path, errors: list[str]) -> None:
    """Compile source text only; do not import it or execute top-level code."""
    try:
        with tokenize.open(path) as stream:
            source = stream.read()
        compile(source, str(path), "exec")
    except (OSError, SyntaxError, UnicodeError) as exc:
        errors.append(f"{path}: source compilation failed: {exc}")


def backend_targets(wrapper: Path, errors: list[str]) -> list[str]:
    """Return literal ``run_backend`` targets found in a stable wrapper."""
    try:
        with tokenize.open(wrapper) as stream:
            tree = ast.parse(stream.read(), filename=str(wrapper))
    except (OSError, SyntaxError, UnicodeError) as exc:
        errors.append(f"{wrapper}: wrapper parsing failed: {exc}")
        return []

    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "run_backend"
    ]

    guarded_calls: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        is_main_guard = (
            isinstance(test, ast.Compare)
            and isinstance(test.left, ast.Name)
            and test.left.id == "__name__"
            and len(test.ops) == 1
            and isinstance(test.ops[0], ast.Eq)
            and len(test.comparators) == 1
            and isinstance(test.comparators[0], ast.Constant)
            and test.comparators[0].value == "__main__"
        )
        if is_main_guard:
            for statement in node.body:
                guarded_calls.update(
                    id(candidate)
                    for candidate in ast.walk(statement)
                    if isinstance(candidate, ast.Call)
                    and isinstance(candidate.func, ast.Name)
                    and candidate.func.id == "run_backend"
                )

    if any(id(call) not in guarded_calls for call in calls):
        errors.append(f"{wrapper}: run_backend must only run under a __main__ guard")

    targets: list[str] = []
    for node in calls:
        if not node.args or not isinstance(node.args[0], ast.Constant):
            errors.append(f"{wrapper}: run_backend target must be a literal string")
            continue
        target = node.args[0].value
        if not isinstance(target, str):
            errors.append(f"{wrapper}: run_backend target must be a literal string")
            continue
        targets.append(target)
    return targets


def validate_registry(registry: Path, project_root: Path) -> dict[str, object]:
    """Validate paths, wrappers and syntax for every registered stage."""
    registry = registry.resolve()
    project_root = project_root.resolve()
    errors: list[str] = []

    try:
        with registry.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            fieldnames = set(reader.fieldnames or [])
            missing_columns = sorted(REQUIRED_COLUMNS - fieldnames)
            if missing_columns:
                errors.append(
                    "registry is missing columns: " + ", ".join(missing_columns)
                )
                rows: list[dict[str, str]] = []
            else:
                rows = [
                    {key: (value or "").strip() for key, value in row.items()}
                    for row in reader
                ]
    except OSError as exc:
        return {
            "registry": str(registry),
            "stages": 0,
            "source_files_compiled": 0,
            "errors": [f"registry cannot be read: {exc}"],
            "all_pass": False,
        }

    if not rows:
        errors.append("registry has no stage rows")

    stage_ids = [row["stage_id"] for row in rows]
    if len(stage_ids) != len(set(stage_ids)):
        errors.append("stage_id values are not unique")
    if stage_ids and all(re.fullmatch(r"\d{2}", value) for value in stage_ids):
        numeric_ids = sorted(int(value) for value in stage_ids)
        expected_ids = list(range(1, max(numeric_ids) + 1))
        if numeric_ids != expected_ids:
            errors.append("stage_id values are not a contiguous sequence starting at 01")
    elif stage_ids:
        errors.append("stage_id values must be two digits")

    compiled: set[Path] = set()
    wrapper_count = 0
    for row in rows:
        stage_id = row["stage_id"] or "?"
        if not row["scientific_role"]:
            errors.append(f"stage {stage_id}: scientific_role is empty")
        if row["status"] not in ALLOWED_STATUS:
            errors.append(f"stage {stage_id}: unknown status: {row['status']}")
        if row["normal_rerun_required"] not in {"yes", "no"}:
            errors.append(
                f"stage {stage_id}: normal_rerun_required must be yes or no"
            )

        entrypoint = safe_relative_file(
            registry.parent,
            project_root,
            row["stable_entrypoint"],
            "stable_entrypoint",
            stage_id,
            errors,
        )
        backend: Path | None = None
        if row["validated_backend"]:
            backend = safe_relative_file(
                project_root,
                project_root,
                row["validated_backend"],
                "validated_backend",
                stage_id,
                errors,
            )

        for source in (entrypoint, backend):
            if source is not None and source not in compiled:
                compile_source(source, errors)
                compiled.add(source)

        if entrypoint is not None and backend is not None:
            wrapper_count += 1
            targets = backend_targets(entrypoint, errors)
            expected_target = row["validated_backend"]
            if targets != [expected_target]:
                errors.append(
                    f"stage {stage_id}: wrapper target {targets!r} does not match "
                    f"{expected_target!r}"
                )

    return {
        "registry": str(registry),
        "stages": len(rows),
        "wrappers_checked": wrapper_count,
        "source_files_compiled": len(compiled),
        "errors": errors,
        "all_pass": not errors,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = validate_registry(args.registry, args.project_root)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
