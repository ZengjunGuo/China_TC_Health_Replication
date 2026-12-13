#!/usr/bin/env python3
"""Extract the city-level health-supply table from scanned city yearbooks.

The 2016--2025 China City Statistical Yearbooks are image-only PDFs.  This
entry point turns the relevant table pages into a structured OCR precursor.
It deliberately writes below ``build/`` by default and never edits ``01_raw``
or the reviewed tables under ``02_extract`` and ``03_clean``.

The OCR implementation uses Apple's Vision framework, so extraction is
macOS-only.  A pre-existing precursor can be supplied with ``--reference`` to
obtain an exact key/value regression report for the current OCR runtime.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CITY_LIST = PROJECT_ROOT / "00_admin" / "city_53_list.csv"
DEFAULT_YEARBOOK_DIR = PROJECT_ROOT / "01_raw" / "04_health" / "city_yearbooks"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "build" / "city_yearbook_health_ocr"
PROTECTED_OUTPUT_ROOTS = [
    PROJECT_ROOT / "01_raw",
    PROJECT_ROOT / "02_extract",
    PROJECT_ROOT / "03_clean",
    PROJECT_ROOT / "04_model",
    PROJECT_ROOT / "06_results",
    PROJECT_ROOT / "release",
]

YEARBOOK_YEARS = tuple(range(2016, 2026))
SEARCH_RANGE = range(170, 321)
PAGE_HINTS = {
    2016: 284,
    2017: 289,
    2018: 294,
    2019: 284,
    2020: 281,
    2021: 218,
    2022: 226,
    2023: 223,
    2024: 196,
    2025: 196,
}

OCR_NAME_CORRECTIONS = {
    "奎皇岛市": "秦皇岛市",
    "泰皇岛市": "秦皇岛市",
    "邢合市": "邢台市",
}
IGNORE_NAME_TOKENS = {"城", "市", "城市合计", "Prefecture Cities", "city"}

OUTPUT_COLUMNS = [
    "source_file",
    "yearbook_year",
    "data_year",
    "page_no",
    "city_name_cn",
    "raw_city_name_ocr",
    "table_name_ocr",
    "hospital_indicator_raw",
    "hospital_indicator_group",
    "beds_indicator_raw",
    "beds_series_segment",
    "doctor_indicator_raw",
    "doctor_indicator_group",
    "hospital_count_raw",
    "hospital_beds_raw",
    "doctor_count_raw",
]
KEY_COLUMNS = ["data_year", "city_name_cn"]
NUMERIC_COLUMNS = ["hospital_count_raw", "hospital_beds_raw", "doctor_count_raw"]

TEXT_OCR_SWIFT = r"""
import Foundation
import Vision
import AppKit

func nsImage(from path: String) -> NSImage? { NSImage(contentsOfFile: path) }
func cgImage(from image: NSImage) -> CGImage? {
    var rect = CGRect(origin: .zero, size: image.size)
    return image.cgImage(forProposedRect: &rect, context: nil, hints: nil)
}

for path in CommandLine.arguments.dropFirst() {
    guard let image = nsImage(from: path), let cg = cgImage(from: image) else {
        fputs("ERR\t\(path)\n", stderr)
        continue
    }
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.recognitionLanguages = ["zh-Hans", "en-US"]
    request.usesLanguageCorrection = false
    let handler = VNImageRequestHandler(cgImage: cg, options: [:])
    try handler.perform([request])
    print("===FILE===\t\(path)")
    for obs in (request.results ?? []) {
        guard let cand = obs.topCandidates(1).first else { continue }
        print(cand.string)
    }
}
"""

BOX_OCR_SWIFT = r"""
import Foundation
import Vision
import AppKit

func nsImage(from path: String) -> NSImage? { NSImage(contentsOfFile: path) }
func cgImage(from image: NSImage) -> CGImage? {
    var rect = CGRect(origin: .zero, size: image.size)
    return image.cgImage(forProposedRect: &rect, context: nil, hints: nil)
}

for path in CommandLine.arguments.dropFirst() {
    guard let image = nsImage(from: path), let cg = cgImage(from: image) else {
        fputs("ERR\t\(path)\n", stderr)
        continue
    }
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.recognitionLanguages = ["zh-Hans", "en-US"]
    request.usesLanguageCorrection = false
    let handler = VNImageRequestHandler(cgImage: cg, options: [:])
    try handler.perform([request])
    print("===FILE===\t\(path)")
    for obs in (request.results ?? []) {
        guard let cand = obs.topCandidates(1).first else { continue }
        let b = obs.boundingBox
        let txt = cand.string
            .replacingOccurrences(of: "\t", with: " ")
            .replacingOccurrences(of: "\n", with: " ")
        print("\(txt)\t\(b.origin.x)\t\(b.origin.y)\t\(b.size.width)\t\(b.size.height)")
    }
}
"""


@dataclass(frozen=True)
class TableLayout:
    full_top: int = 250
    full_bottom_cap: int = 3450
    name_box: tuple[int, int, int] = (20, 500, 420)
    value_boxes: tuple[tuple[str, tuple[int, int, int]], ...] = (
        ("hospital_count_raw", (840, 500, 1120)),
        ("hospital_beds_raw", (1280, 500, 1610)),
        ("doctor_count_raw", (1720, 500, 2060)),
    )


class VisionOCR:
    """Temporary, isolated Apple Vision OCR binaries and page cache."""

    def __init__(self, work_dir: Path, swift_sdk: str | None = None) -> None:
        self.work_dir = work_dir
        self.text_binary = work_dir / "text_ocr"
        self.box_binary = work_dir / "box_ocr"
        self.requested_swift_sdk = swift_sdk
        self.selected_swift_sdk = ""

    def sdk_candidates(self) -> list[tuple[str, str | None]]:
        names = (
            [self.requested_swift_sdk]
            if self.requested_swift_sdk
            else ["macosx", "macosx15.4", "macosx15"]
        )
        candidates: list[tuple[str, str | None]] = []
        for name in names:
            completed = subprocess.run(
                ["xcrun", "--sdk", str(name), "--show-sdk-path"],
                capture_output=True,
                text=True,
                check=False,
            )
            if completed.returncode == 0 and completed.stdout.strip():
                pair = (str(name), completed.stdout.strip())
                if pair not in candidates:
                    candidates.append(pair)
        if not candidates:
            candidates.append(("compiler-default", None))
        return candidates

    def compile(self) -> None:
        if platform.system() != "Darwin":
            raise RuntimeError("City-yearbook OCR requires macOS Apple Vision.")
        for executable in ("swiftc", "xcrun", "pdftoppm"):
            if shutil.which(executable) is None:
                raise RuntimeError(f"Required executable not found: {executable}")
        sources = (
            (self.work_dir / "text_ocr.swift", TEXT_OCR_SWIFT, self.text_binary),
            (self.work_dir / "box_ocr.swift", BOX_OCR_SWIFT, self.box_binary),
        )
        for source, code, _ in sources:
            source.write_text(code, encoding="utf-8")
        failure_summaries: list[str] = []
        for sdk_name, sdk_path in self.sdk_candidates():
            all_succeeded = True
            for source, _, binary in sources:
                command = [
                    "swiftc",
                    "-module-cache-path",
                    str(self.work_dir / "swift-module-cache"),
                ]
                if sdk_path:
                    command.extend(["-sdk", sdk_path])
                command.extend(
                    [
                        str(source),
                        "-framework",
                        "Vision",
                        "-framework",
                        "AppKit",
                        "-o",
                        str(binary),
                    ]
                )
                completed = subprocess.run(
                    command,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if completed.returncode != 0:
                    all_succeeded = False
                    final_line = (completed.stderr.strip().splitlines() or ["unknown swiftc error"])[-1]
                    failure_summaries.append(f"{sdk_name}: {final_line}")
                    break
            if all_succeeded:
                self.selected_swift_sdk = sdk_name
                return
        raise RuntimeError(
            "Unable to compile the Apple Vision OCR helpers with the installed Swift SDKs. "
            + " | ".join(failure_summaries)
        )

    def render_page(self, pdf_path: Path, page_no: int, dpi: int) -> Path:
        prefix = self.work_dir / f"yb_{pdf_path.stem}_{dpi}_{page_no}"
        expected = Path(f"{prefix}-1.png")
        if not expected.exists():
            subprocess.run(
                [
                    "pdftoppm",
                    "-f",
                    str(page_no),
                    "-l",
                    str(page_no),
                    "-r",
                    str(dpi),
                    "-singlefile",
                    "-png",
                    str(pdf_path),
                    str(prefix),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            generated = Path(f"{prefix}.png")
            if generated.exists():
                return generated
        return expected if expected.exists() else Path(f"{prefix}.png")

    def text(self, image_path: Path, *, numeric: bool = False) -> str:
        ocr_input = image_path
        if numeric:
            ocr_input = self.work_dir / f"{image_path.stem}_bw.png"
            with Image.open(image_path) as image:
                image.convert("L").point(lambda value: 255 if value > 200 else 0).save(ocr_input)
        completed = subprocess.run(
            [str(self.text_binary), str(ocr_input)],
            capture_output=True,
            text=True,
            check=True,
        )
        return "\n".join(
            line.strip()
            for line in completed.stdout.splitlines()
            if line.strip() and not line.startswith("===FILE===")
        )

    def boxes(self, image_path: Path) -> pd.DataFrame:
        completed = subprocess.run(
            [str(self.box_binary), str(image_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        rows: list[dict[str, float | str]] = []
        for line in completed.stdout.splitlines():
            if line.startswith("===FILE==="):
                continue
            parts = line.split("\t")
            if len(parts) != 5:
                continue
            text, x, y, width, height = parts
            rows.append(
                {
                    "text": text.strip(),
                    "x": float(x),
                    "y": float(y),
                    "width": float(width),
                    "height": float(height),
                    "yc": float(y) + float(height) / 2,
                }
            )
        return pd.DataFrame(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def display_path(path: Path) -> str:
    lexical = path.expanduser().absolute()
    try:
        return lexical.relative_to(PROJECT_ROOT.absolute()).as_posix()
    except ValueError:
        return f"<external>/{lexical.name}"


def file_record(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return {
        "path": display_path(path),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city-list", type=Path, default=DEFAULT_CITY_LIST)
    parser.add_argument("--yearbook-dir", type=Path, default=DEFAULT_YEARBOOK_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--reference",
        type=Path,
        help="Optional prior OCR precursor used only for a regression comparison.",
    )
    parser.add_argument(
        "--yearbook-years",
        nargs="+",
        type=int,
        default=list(YEARBOOK_YEARS),
        help="Yearbook volumes to process; default: 2016 through 2025.",
    )
    parser.add_argument(
        "--swift-sdk",
        help="Optional xcrun SDK name, for example macosx15.4.",
    )
    return parser.parse_args()


def normalize_name(value: str) -> str:
    compact = re.sub(r"\s+", "", str(value))
    return OCR_NAME_CORRECTIONS.get(compact, compact)


def load_study_cities(path: Path) -> set[str]:
    frame = pd.read_csv(path)
    required = {"standard_city_name_cn"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{path} missing required columns: {missing}")
    cities = set(frame["standard_city_name_cn"].astype(str).str.strip())
    if len(cities) != 53:
        raise ValueError(f"Expected 53 study cities, found {len(cities)}")
    return cities


def ensure_safe_output_dir(output_dir: Path) -> None:
    """Refuse candidate OCR writes below any reviewed or formal data root."""

    resolved = output_dir.resolve()
    for protected in PROTECTED_OUTPUT_ROOTS:
        protected_resolved = protected.resolve()
        if resolved == protected_resolved or protected_resolved in resolved.parents:
            raise ValueError(
                "refusing to write the H10 OCR candidate under protected "
                f"directory: {protected.name}"
            )


def ordered_search_pages(yearbook_year: int) -> list[int]:
    hint = PAGE_HINTS.get(yearbook_year)
    if hint is None:
        return list(SEARCH_RANGE)
    nearby = range(max(SEARCH_RANGE.start, hint - 15), min(SEARCH_RANGE.stop - 1, hint + 15) + 1)
    return list(nearby) + [page for page in SEARCH_RANGE if page not in nearby]


def find_start_page(ocr: VisionOCR, pdf_path: Path, yearbook_year: int) -> tuple[int, str]:
    for page_no in ordered_search_pages(yearbook_year):
        page_text = ocr.text(ocr.render_page(pdf_path, page_no, 120))
        compact = re.sub(r"\s+", "", page_text)
        if (
            "医院" in compact
            and "床位" in compact
            and "医生" in compact
        ) or "NumberofHospitals,BedsandDoctors" in compact:
            return page_no, page_text
    raise RuntimeError(f"Health-supply table not found in {pdf_path.name}")


def table_metadata(header_text: str, data_year: int) -> dict[str, str]:
    compact = re.sub(r"\s+", "", header_text)
    hospitals = "医院、卫生院数" if "医院、卫生院数" in compact else "医院数"
    beds = "医院床位数" if "医院床位数" in compact else "床位数"
    if "执业（助理）医师数" in compact or "执业(助理)医师数" in compact:
        doctors = "执业（助理）医师数"
        doctor_group = "licensed_assistant_doctors"
    elif "医生数" in compact:
        doctors = "医生数"
        doctor_group = "doctors_unspecified"
    else:
        doctors = "unknown"
        doctor_group = "unknown"
    return {
        "table_name_ocr": "医院、床位和医生数",
        "hospital_indicator_raw": hospitals,
        "hospital_indicator_group": (
            "hospitals_plus_health_centers" if hospitals == "医院、卫生院数" else "hospitals"
        ),
        "beds_indicator_raw": beds,
        "beds_series_segment": "2015_2016" if data_year <= 2016 else "2017_2024",
        "doctor_indicator_raw": doctors,
        "doctor_indicator_group": doctor_group,
    }


def prepare_table_image(ocr: VisionOCR, pdf_path: Path, page_no: int, layout: TableLayout) -> Image.Image:
    with Image.open(ocr.render_page(pdf_path, page_no, 300)) as page_image:
        bottom = min(page_image.size[1] - 40, layout.full_bottom_cap)
        return page_image.crop((0, layout.full_top, page_image.size[0], bottom)).copy()


def extract_name_rows(ocr: VisionOCR, table_image: Image.Image, layout: TableLayout) -> list[dict[str, object]]:
    x0, y0, x1 = layout.name_box
    name_image = table_image.crop((x0, y0, x1, table_image.size[1] - 20))
    name_path = ocr.work_dir / "name_rows.png"
    name_image.save(name_path)
    boxes = ocr.boxes(name_path)
    if boxes.empty:
        return []
    boxes = boxes[boxes["text"].str.contains(r"[\u4e00-\u9fff]", regex=True)].copy()
    boxes["normalized_name"] = boxes["text"].map(normalize_name)
    boxes = boxes[~boxes["normalized_name"].isin(IGNORE_NAME_TOKENS)]
    boxes = boxes[~boxes["normalized_name"].str.fullmatch(r"\d+")]
    return boxes.sort_values("yc", ascending=False)[["text", "normalized_name", "yc"]].to_dict("records")


def extract_numeric_value(ocr: VisionOCR, column_image: Image.Image, yc: float, label: str) -> str | None:
    center_y = (1 - yc) * column_image.size[1]
    y0 = max(int(center_y - 28), 0)
    y1 = min(int(center_y + 28), column_image.size[1])
    band_path = ocr.work_dir / f"numeric_{label}.png"
    column_image.crop((0, y0, column_image.size[0], y1)).save(band_path)
    values = re.findall(r"\d{1,9}", ocr.text(band_path, numeric=True))
    return max(values, key=len) if values else None


def extract_page(
    ocr: VisionOCR,
    pdf_path: Path,
    page_no: int,
    yearbook_year: int,
    metadata: dict[str, str],
    study_cities: set[str],
    layout: TableLayout,
) -> tuple[list[dict[str, object]], bool]:
    table_image = prepare_table_image(ocr, pdf_path, page_no, layout)
    names = extract_name_rows(ocr, table_image, layout)
    stop_after_page = any(row["normalized_name"] == "重庆市" for row in names)
    value_images = {
        key: table_image.crop((x0, y0, x1, table_image.size[1] - 20))
        for key, (x0, y0, x1) in layout.value_boxes
    }
    records: list[dict[str, object]] = []
    for row_number, row in enumerate(names):
        city_name = str(row["normalized_name"])
        if city_name not in study_cities:
            continue
        record: dict[str, object] = {
            "source_file": f"01_raw/04_health/city_yearbooks/{pdf_path.name}",
            "yearbook_year": yearbook_year,
            "data_year": yearbook_year - 1,
            "page_no": page_no,
            "city_name_cn": city_name,
            "raw_city_name_ocr": str(row["text"]),
            **metadata,
        }
        for field_name, column_image in value_images.items():
            record[field_name] = extract_numeric_value(
                ocr,
                column_image,
                float(row["yc"]),
                f"{page_no}_{row_number}_{field_name}",
            )
        records.append(record)
    return records, stop_after_page


def validate_yearbook_inputs(directory: Path, years: Iterable[int]) -> list[tuple[int, Path]]:
    resolved: list[tuple[int, Path]] = []
    for year in years:
        if year not in YEARBOOK_YEARS:
            raise ValueError(f"Unsupported yearbook year: {year}")
        path = directory / f"中国城市统计年鉴{year}.pdf"
        if not path.is_file():
            raise FileNotFoundError(path)
        resolved.append((year, path))
    return resolved


def extract_all(
    ocr: VisionOCR,
    yearbooks: list[tuple[int, Path]],
    study_cities: set[str],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    layout = TableLayout()
    for yearbook_year, pdf_path in yearbooks:
        start_page, header = find_start_page(ocr, pdf_path, yearbook_year)
        metadata = table_metadata(header, yearbook_year - 1)
        for page_no in range(start_page, start_page + 20):
            page_rows, stop_after_page = extract_page(
                ocr,
                pdf_path,
                page_no,
                yearbook_year,
                metadata,
                study_cities,
                layout,
            )
            rows.extend(page_rows)
            if stop_after_page:
                break
    frame = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    for column in NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.sort_values(["data_year", "page_no", "city_name_cn"]).reset_index(drop=True)
    resolved, duplicate_report = resolve_duplicate_ocr_rows(frame)
    resolved.attrs["duplicate_resolution"] = duplicate_report
    return resolved


def resolve_duplicate_ocr_rows(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    """Apply the recorded predecessor rule while exposing every discarded row.

    The historical extractor continued scanning after the target table when
    the final-page marker was missed, then retained the first city-year
    occurrence.  Replaying that rule is necessary for comparison with the
    registered OCR precursor.  Because OCR is not the reviewed authority, the
    discarded count and affected keys are made explicit rather than silently
    hidden.
    """

    duplicate_mask = frame.duplicated(KEY_COLUMNS, keep=False)
    duplicate_rows = frame.loc[duplicate_mask].copy()
    duplicate_keys = (
        duplicate_rows[KEY_COLUMNS]
        .drop_duplicates()
        .sort_values(KEY_COLUMNS)
        .to_dict("records")
    )
    resolved = frame.drop_duplicates(KEY_COLUMNS, keep="first").reset_index(drop=True)
    report: dict[str, object] = {
        "rule": "sort_by_data_year_page_city_then_keep_first_city_year",
        "duplicate_key_count": int(len(duplicate_keys)),
        "duplicate_row_count_before_resolution": int(len(duplicate_rows)),
        "rows_discarded": int(len(frame) - len(resolved)),
        "affected_keys": duplicate_keys,
    }
    return resolved, report


def normalized_for_comparison(frame: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(OUTPUT_COLUMNS).difference(frame.columns))
    if missing:
        raise ValueError(f"OCR table missing columns: {missing}")
    out = frame[OUTPUT_COLUMNS].copy()
    out["source_file"] = out["source_file"].map(lambda value: Path(str(value)).name)
    for column in NUMERIC_COLUMNS + ["yearbook_year", "data_year", "page_no"]:
        out[column] = pd.to_numeric(out[column], errors="coerce")
    return out.sort_values(KEY_COLUMNS).reset_index(drop=True)


def compare_reference(
    candidate: pd.DataFrame,
    reference_path: Path,
    expected_data_years: Iterable[int] | None = None,
) -> dict[str, object]:
    reference = normalized_for_comparison(pd.read_csv(reference_path))
    candidate = normalized_for_comparison(candidate)
    if expected_data_years is not None:
        years = sorted(set(int(year) for year in expected_data_years))
        reference = reference[reference["data_year"].isin(years)].reset_index(drop=True)

    for label, frame in (("candidate", candidate), ("reference", reference)):
        duplicate_mask = frame.duplicated(KEY_COLUMNS, keep=False)
        if duplicate_mask.any():
            duplicate_keys = (
                frame.loc[duplicate_mask, KEY_COLUMNS]
                .drop_duplicates()
                .head(10)
                .to_dict("records")
            )
            raise ValueError(
                f"{label} OCR table contains duplicate city-year keys: "
                f"{duplicate_keys}"
            )

    candidate_keys = set(map(tuple, candidate[KEY_COLUMNS].itertuples(index=False, name=None)))
    reference_keys = set(map(tuple, reference[KEY_COLUMNS].itertuples(index=False, name=None)))
    common_keys = candidate_keys & reference_keys
    merged = candidate.merge(
        reference,
        on=KEY_COLUMNS,
        how="inner",
        suffixes=("_candidate", "_reference"),
        validate="one_to_one",
    )
    column_mismatches: dict[str, int] = {}
    for column in (value for value in OUTPUT_COLUMNS if value not in KEY_COLUMNS):
        left = merged[f"{column}_candidate"]
        right = merged[f"{column}_reference"]
        equal = left.eq(right) | (left.isna() & right.isna())
        column_mismatches[column] = int((~equal).sum())
    exact = (
        len(candidate) == len(reference) == len(common_keys)
        and len(merged) == len(common_keys)
        and candidate_keys == reference_keys
        and all(count == 0 for count in column_mismatches.values())
    )
    return {
        "candidate_rows": int(len(candidate)),
        "reference_rows": int(len(reference)),
        "common_key_rows": int(len(common_keys)),
        "candidate_only_keys": int(len(candidate_keys - reference_keys)),
        "reference_only_keys": int(len(reference_keys - candidate_keys)),
        "column_mismatch_counts": column_mismatches,
        "exact_semantic_match": bool(exact),
    }


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    ensure_safe_output_dir(output_dir)
    output_csv = output_dir / "health_supply_city_year_raw.csv"
    report_path = output_dir / "ocr_regression_report.json"
    collisions = [path for path in (output_csv, report_path) if path.exists()]
    if collisions:
        raise FileExistsError("Refusing to overwrite existing outputs: " + "; ".join(map(str, collisions)))
    yearbooks = validate_yearbook_inputs(args.yearbook_dir, args.yearbook_years)
    study_cities = load_study_cities(args.city_list)
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="china_tc_health_yearbook_ocr_") as temporary:
        ocr = VisionOCR(Path(temporary), swift_sdk=args.swift_sdk)
        ocr.compile()
        result = extract_all(ocr, yearbooks, study_cities)
    result.to_csv(output_csv, index=False)
    report: dict[str, object] = {
        "yearbook_years": [year for year, _ in yearbooks],
        "row_count": int(len(result)),
        "city_count": int(result["city_name_cn"].nunique()),
        "data_year_min": int(result["data_year"].min()),
        "data_year_max": int(result["data_year"].max()),
        "ocr_backend": "Apple Vision accurate zh-Hans,en-US language_correction=false",
        "swift_sdk": ocr.selected_swift_sdk,
        "duplicate_resolution": result.attrs.get("duplicate_resolution", {}),
        "inputs": {
            "city_list": file_record(args.city_list),
            "yearbooks": [
                {"yearbook_year": year, **file_record(path)}
                for year, path in yearbooks
            ],
        },
        "outputs": {"ocr_csv": file_record(output_csv)},
    }
    if args.reference:
        report["inputs"]["reference"] = file_record(args.reference)
        report["reference_comparison"] = compare_reference(
            result,
            args.reference,
            expected_data_years=[year - 1 for year, _ in yearbooks],
        )
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.reference and not report["reference_comparison"]["exact_semantic_match"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
