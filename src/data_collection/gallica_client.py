"""Client for querying the BnF Gallica SRU search and IIIF image APIs."""

from pathlib import Path

from bs4 import BeautifulSoup
from curl_cffi import requests


class GallicaClient:
    """Base Architecture for GallicaClient"""

    def __init__(
        self,
        base_sru_url: str = "https://gallica.bnf.fr/SRU",
        base_iiif_url: str = "https://gallica.bnf.fr/iiif",
        base_issues_url: str = "https://gallica.bnf.fr/services/Issues",
    ) -> None:
        self.base_sru_url = base_sru_url.rstrip("/")
        self.base_iiif_url = base_iiif_url.rstrip("/")
        self.base_issues_url = base_issues_url.rstrip("/")

    def build_iiif_url(self, ark_id: str, page: int = 1, width: int = 1024) -> str:
        """Cleans and formats the IIIF URL"""
        clean_ark_id = ark_id.strip("/")
        return f"{self.base_iiif_url}/{clean_ark_id}/f{page}/full/{width},/0/native.jpg"

    def search_newspaper(
        self, title: str, year: int, max_records: int = 5
    ) -> list[dict[str, str]]:
        """Queries Gallica SRU and extracts title, publication date, and ARK ID."""
        list_dict_infor = []
        cql_query = (
            f'dc.type all "fascicule" and dc.title all "{title}" and '
            f'gallicapublication_date >= "{year}" and '
            f'gallicapublication_date <= "{year}"'
        )
        params = {
            "operation": "searchRetrieve",
            "version": "1.2",
            "query": cql_query,
            "maximumRecords": max_records,
        }
        response = requests.get(
            self.base_sru_url, params=params, impersonate="chrome120", timeout=15
        )
        response.raise_for_status()

        soup = BeautifulSoup(response.content, "xml")
        records = soup.find_all("srw:record")
        for record in records:
            dict_infor = {}

            title_tag = record.find("dc:title")
            record_title = title_tag.get_text(strip=True) if title_tag else "N/A"
            dict_infor["title"] = record_title

            date_tag = record.find("dc:date")
            date = date_tag.get_text(strip=True) if date_tag else "N/A"
            dict_infor["date"] = date

            ark_id = ""
            for id_tag in record.find_all("dc:identifier"):
                id_text = id_tag.get_text(strip=True)
                if "ark:/" in id_text:
                    ark_id = id_text[id_text.find("ark:/") :]
                    break
            dict_infor["ark_id"] = ark_id
            list_dict_infor.append(dict_infor)
        return list_dict_infor

    def list_periodical_issues(
        self, series_ark: str, year: int
    ) -> list[dict[str, str]]:
        """List individual issue ARKs for a Gallica periodical series in a year."""
        params = {
            "ark": series_ark.strip("/"),
            "date": str(year),
        }
        response = requests.get(
            self.base_issues_url, params=params, impersonate="chrome120", timeout=15
        )
        response.raise_for_status()

        soup = BeautifulSoup(response.content, "xml")
        issues: list[dict[str, str]] = []
        for issue_tag in soup.find_all("issue"):
            raw_ark = str(issue_tag.get("ark") or "").strip("/")
            if not raw_ark:
                continue
            ark_id = raw_ark if raw_ark.startswith("ark:/") else f"ark:/12148/{raw_ark}"
            issues.append(
                {
                    "ark_id": ark_id,
                    "date": issue_tag.get_text(strip=True),
                }
            )
        return issues

    def download_page_img(
        self,
        iiif_url: str,
        out_path: Path,
        max_retries: int = 3,
        retry_delay: float = 2.0,
    ) -> Path:
        """Download img from an IIIF URL with retry backoff and save to out_path."""
        import time

        out_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = out_path.with_suffix(f"{out_path.suffix}.part")
        last_exc: Exception | None = None

        for attempt in range(1, max_retries + 1):
            response = None
            try:
                response = requests.get(
                    iiif_url, stream=True, impersonate="chrome120", timeout=30
                )
                response.raise_for_status()
                with open(temp_path, "wb") as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
                temp_path.replace(out_path)
                return out_path
            except Exception as exc:
                last_exc = exc
                if temp_path.exists():
                    temp_path.unlink(missing_ok=True)
                if attempt < max_retries:
                    time.sleep(retry_delay * attempt)
            finally:
                if response is not None:
                    response.close()

        if last_exc is not None:
            raise last_exc
        return out_path
