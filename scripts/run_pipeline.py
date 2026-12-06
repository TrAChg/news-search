"""Batch and single issue ingestion pipeline for 1914 historical newspapers."""

import argparse
import sys
import time
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_collection.gallica_client import GallicaClient  # noqa: E402
from src.data_processing.pipeline import IngestionPipeline  # noqa: E402

# BnF Gallica series ARK for Le Petit Journal. Supplément illustré (1884-1920)
PETIT_JOURNAL_SERIES_ARK = "ark:/12148/cb32836564q/date"

# Curated verified 1914 issues of Le Petit Journal. Supplément illustré
CURATED_1914_ARKS = [
    "ark:/12148/bpt6k717093t",  # Jan 4, 1914
    "ark:/12148/bpt6k7170946",  # Jan 11, 1914
    "ark:/12148/bpt6k717095k",  # Jan 18, 1914
    "ark:/12148/bpt6k717096z",  # Jan 25, 1914
    "ark:/12148/bpt6k717097b",  # Feb 1, 1914
]


def count_existing_crops(processed_dir: Path) -> int:
    """Count extracted illustration crops currently saved in processed_dir."""
    if not processed_dir.exists():
        return 0
    return len(list(processed_dir.glob("*_crop_*.jpg")))


def run_batch_ingestion(
    ark_list: list[str],
    max_pages: int = 4,
    pages: list[int] | None = None,
    target_crops: int | None = None,
    save_debug: bool = True,
    sleep_between_issues: float = 0.5,
) -> int:
    """Run ingestion pipeline over a list of historical newspaper ARKs."""
    pipeline = IngestionPipeline()
    processed_dir = PROJECT_ROOT / "data" / "processed"
    total_issues = len(ark_list)

    print(f"\n{'=' * 70}")
    print(f"Starting Batch Ingestion for up to {total_issues} periodical issues")
    if pages is not None:
        print(f"Target pages per issue: {pages}")
    else:
        print(f"Max pages per issue: {max_pages}")
    if target_crops is not None:
        print(f"Target total crops: {target_crops}")
    print(f"{'=' * 70}\n")

    for idx, ark in enumerate(ark_list, start=1):
        current_crops = count_existing_crops(processed_dir)
        if target_crops is not None and current_crops >= target_crops:
            print(
                f"Reached target crop count ({current_crops}/{target_crops}). Stopping."
            )
            break

        clean_name = ark.strip("/").split("/")[-1]
        print(
            f"[{idx}/{total_issues}] Processing issue: {ark} ({clean_name}) "
            f"[crops so far: {current_crops}]..."
        )
        try:
            extracted = pipeline.process_issue(
                ark,
                max_pages=max_pages,
                pages=pages,
                save_debug=save_debug,
            )
            print(f"[{idx}/{total_issues}] Extracted {extracted} crops from {ark}\n")
        except Exception as exc:
            print(f"[{idx}/{total_issues}] Error processing {ark}: {exc}\n")

        if idx < total_issues:
            time.sleep(sleep_between_issues)

    final_crops = count_existing_crops(processed_dir)
    print(f"{'=' * 70}")
    print(f"Batch Ingestion Completed. Total crops in processed/: {final_crops}")
    print("Run `uv run python scripts/index_illustrations.py` to index new crops.")
    print(f"{'=' * 70}\n")
    return final_crops


def discover_series_arks(series_ark: str, years: list[int]) -> list[str]:
    """Fetch valid issue ARKs for a periodical series across the given years."""
    client = GallicaClient()
    arks: list[str] = []
    for year in years:
        issues = client.list_periodical_issues(series_ark, year)
        # Prioritize late-1914 wartime issues first when harvesting 1914
        if year == 1914:
            issues = list(reversed(issues))
        print(f"Discovered {len(issues)} issues for {series_ark} in {year}.")
        arks.extend(issue["ark_id"] for issue in issues)
    return arks


def _parse_int_csv(raw: str) -> list[int]:
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Ingest historical newspapers from BnF Gallica."
    )
    parser.add_argument(
        "--ark",
        type=str,
        default=None,
        help="Single ARK identifier (e.g. ark:/12148/bpt6k717093t)",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=8,
        help="Max pages to extract per issue (default: 8)",
    )
    parser.add_argument(
        "--pages",
        type=str,
        default=None,
        help="Comma-separated page numbers to extract per issue (e.g. '1,8')",
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Process the curated list of 1914 illustrated issues",
    )
    parser.add_argument(
        "--target-crops",
        type=int,
        default=None,
        help="Discover issues from Gallica until this many total crops exist",
    )
    parser.add_argument(
        "--series-ark",
        type=str,
        default=PETIT_JOURNAL_SERIES_ARK,
        help="Gallica periodical series ARK for --target-crops discovery",
    )
    parser.add_argument(
        "--years",
        type=str,
        default="1914,1915",
        help="Comma-separated years for --target-crops discovery (default: 1914,1915)",
    )
    parser.add_argument(
        "--no-debug",
        action="store_true",
        help="Skip writing intermediate CV debug stage images",
    )

    args = parser.parse_args()
    selected_pages = _parse_int_csv(args.pages) if args.pages else None
    save_debug = not args.no_debug

    if args.ark:
        run_batch_ingestion(
            [args.ark],
            max_pages=args.max_pages,
            pages=selected_pages,
            save_debug=save_debug,
        )
    elif args.target_crops is not None:
        years = _parse_int_csv(args.years)
        discovered_arks = discover_series_arks(args.series_ark, years)
        run_batch_ingestion(
            discovered_arks,
            max_pages=args.max_pages,
            pages=selected_pages or [1, 8],
            target_crops=args.target_crops,
            save_debug=save_debug,
        )
    elif args.batch:
        run_batch_ingestion(
            CURATED_1914_ARKS,
            max_pages=args.max_pages,
            pages=selected_pages,
            save_debug=save_debug,
        )
    else:
        run_batch_ingestion(
            ["ark:/12148/bpt6k717093t"],
            max_pages=args.max_pages,
            pages=selected_pages,
            save_debug=save_debug,
        )
