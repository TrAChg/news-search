"""Definitely the data pipe_line to download all the papers from Gallica."""

from pathlib import Path

from src.data_collection.gallica_client import GallicaClient
from src.data_processing.layout_detector import LayoutDetector

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class IngestionPipeline:
    """Download the paper depend on it's ark_id and max pages."""

    def __init__(
        self,
        gallica_client: GallicaClient | None = None,
        layout_detector: LayoutDetector | None = None,
    ) -> None:
        self.gallica_client = gallica_client or GallicaClient()
        self.layout_detector = layout_detector or LayoutDetector()

    def process_issue(
        self,
        ark_id: str,
        max_pages: int = 1,
        pages: list[int] | None = None,
        save_debug: bool = True,
    ) -> int:
        raw_dir = PROJECT_ROOT / "data" / "raw"
        processed_dir = PROJECT_ROOT / "data" / "processed"
        debug_dir = processed_dir / "pipeline_steps"

        page_numbers = pages if pages is not None else list(range(1, max_pages + 1))
        total_crops = 0

        client = self.gallica_client
        for page in page_numbers:
            iiif_url = client.build_iiif_url(ark_id, page=page, width=1024)
            clean_name = ark_id.strip("/").split("/")[-1]
            page_path = raw_dir / f"{clean_name}_p{page}.jpg"
            if not page_path.exists() or page_path.stat().st_size == 0:
                try:
                    import time

                    time.sleep(0.5)
                    client.download_page_img(iiif_url, page_path)
                except Exception as exc:
                    print(f"Skipping page {page} due to download error: {exc}")
                    continue

            detector = self.layout_detector
            list_illus = detector.detect(page_path)
            for index, illu in enumerate(list_illus):
                print(
                    f"Id: #{index + 1}| "
                    f"Bound box: {illu.bbox}|"
                    f"Confidence: {illu.confidence}"
                )

            prefix = f"{clean_name}_p{page}"
            saved = detector.save_illustrations(
                list_illus, processed_dir, prefix=prefix
            )
            total_crops += len(saved)
            if save_debug:
                detector.save_intermediate_stages(page_path, debug_dir, prefix=prefix)
        return total_crops
