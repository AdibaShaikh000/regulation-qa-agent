"""Async eCFR API client with automatic retry, XML parsing, and cross-reference extraction."""

import re
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING
from xml.etree import ElementTree

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from app.core.config import get_settings
from app.core.logging import get_logger

if TYPE_CHECKING:
    from app.rag.chroma_store import ChromaStore

logger = get_logger(__name__)

_http_client: httpx.AsyncClient | None = None


def _get_client() -> httpx.AsyncClient:
    """Return the shared httpx.AsyncClient, creating it on first call."""
    global _http_client
    if _http_client is None or _http_client.is_closed:
        settings = get_settings()
        _http_client = httpx.AsyncClient(
            timeout=settings.ecfr_timeout,
            headers={"User-Agent": "RegQ/0.1 (regulatory-qa-system)"},
            follow_redirects=True,
        )
    return _http_client


async def close_client() -> None:
    """Close the shared httpx client — call this on application shutdown."""
    global _http_client
    if _http_client and not _http_client.is_closed:
        await _http_client.aclose()
        _http_client = None
        logger.info("eCFR HTTP client closed")


def _extract_text_from_xml(xml_content: str) -> str:
    """Extract plain text from eCFR XML response, stripping all tags."""
    try:
        root = ElementTree.fromstring(xml_content)
        parts: list[str] = []
        for elem in root.iter():
            if elem.text and elem.text.strip():
                parts.append(elem.text.strip())
            if elem.tail and elem.tail.strip():
                parts.append(elem.tail.strip())
        return " ".join(parts)
    except ElementTree.ParseError:
        # Fall back to naive tag stripping when XML is malformed
        return re.sub(r"<[^>]+>", " ", xml_content).strip()


class ECFRClient:
    """Async client for the eCFR versioner and search APIs."""

    def __init__(self) -> None:
        """Initialise with settings — no I/O performed here."""
        self._settings = get_settings()
        self._chroma_store: "ChromaStore | None" = None

    def set_chroma_store(self, store: "ChromaStore") -> None:
        """Inject the ChromaDB store used to cache fetched sections."""
        self._chroma_store = store

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8))
    async def get_titles(self) -> list[dict]:
        """Return all CFR titles with number and name from the eCFR API."""
        url = f"{self._settings.ecfr_base_url}/titles"
        resp = await _get_client().get(url)
        resp.raise_for_status()
        data = resp.json()
        titles = data.get("titles", data) if isinstance(data, dict) else data
        return [{"number": str(t.get("number", "")), "name": t.get("name", "")} for t in titles]

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8))
    async def get_structure(self, title: str, part: str) -> dict:
        """Return the table of contents for a CFR part."""
        url = f"{self._settings.ecfr_base_url}/structure/{title}/chapter/I/part/{part}.json"
        resp = await _get_client().get(url)
        resp.raise_for_status()
        return resp.json()

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8))
    async def get_section(self, title: str, part: str, section: str) -> dict:
        """Fetch and return the full text of a specific CFR section, caching in ChromaDB."""
        section_id = f"{title}-{part}-{section}"

        # Serve from semantic cache when available
        if self._chroma_store and await self._chroma_store.section_cached(section_id):
            logger.debug("ChromaDB cache hit for section %s", section_id)
            results = await self._chroma_store.search(
                query=f"CFR {title} part {part} section {section}",
                top_k=1,
                filter_part=part,
            )
            if results:
                doc = results[0]
                return {
                    "title": title,
                    "part": part,
                    "section": section,
                    "text": doc.page_content,
                    "url": f"https://www.ecfr.gov/current/title-{title}/part-{part}/section-{part}.{section}",
                    "fetched_at": doc.metadata.get("cached_at", ""),
                    "source": "chroma_cache",
                }

        url = (
            f"{self._settings.ecfr_base_url}/full/{title}/chapter/I/part/{part}/section/{section}"
        )
        resp = await _get_client().get(url, headers={"Accept": "application/xml"})
        resp.raise_for_status()

        text = _extract_text_from_xml(resp.text)
        fetched_at = datetime.now(timezone.utc).isoformat()
        result = {
            "title": title,
            "part": part,
            "section": section,
            "text": text,
            "url": f"https://www.ecfr.gov/current/title-{title}/part-{part}/section-{part}.{section}",
            "fetched_at": fetched_at,
            "source": "api",
        }

        if self._chroma_store:
            try:
                await self._chroma_store.add_section(
                    section_id=section_id,
                    text=text,
                    metadata={
                        "title": title,
                        "part": part,
                        "section": section,
                        "cached_at": fetched_at,
                    },
                )
            except Exception as exc:
                logger.warning("Failed to cache section %s in ChromaDB: %s", section_id, exc)

        return result

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8))
    async def get_part(self, title: str, part: str) -> dict:
        """Fetch the full text of a CFR part, truncated to 12000 chars for LLM context."""
        url = f"{self._settings.ecfr_base_url}/full/{title}/chapter/I/part/{part}"
        resp = await _get_client().get(url, headers={"Accept": "application/xml"})
        resp.raise_for_status()

        text = _extract_text_from_xml(resp.text)[:12000]
        return {
            "title": title,
            "part": part,
            "text": text,
            "url": f"https://www.ecfr.gov/current/title-{title}/part-{part}",
            "fetched_at": datetime.now(timezone.utc).isoformat(),
        }

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8))
    async def get_versions(self, title: str) -> list[dict]:
        """Return parts amended in the last 90 days for a given CFR title."""
        url = f"{self._settings.ecfr_base_url}/versions/title-{title}.json"
        resp = await _get_client().get(url)
        resp.raise_for_status()

        data = resp.json()
        versions = data.get("content_versions", data) if isinstance(data, dict) else data

        cutoff = datetime.now(timezone.utc) - timedelta(days=90)
        recent: list[dict] = []
        for v in versions:
            date_str = v.get("amendment_date") or v.get("date", "")
            try:
                amended = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
                if amended >= cutoff:
                    recent.append(
                        {
                            "part": str(v.get("part", "")),
                            "amendment_date": date_str,
                            "date": date_str,
                        }
                    )
            except (ValueError, AttributeError):
                continue

        recent.sort(key=lambda x: x["amendment_date"], reverse=True)
        return recent

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8))
    async def search(
        self, query: str, title: str = "12", per_page: int = 10
    ) -> list[dict]:
        """Full-text search across eCFR, returning matching sections with excerpts."""
        url = f"{self._settings.ecfr_search_url}/results"
        params = {"query": query, "per_page": per_page, "title": title}
        resp = await _get_client().get(url, params=params)
        resp.raise_for_status()

        data = resp.json()
        results = data.get("results", []) if isinstance(data, dict) else data
        out: list[dict] = []
        for r in results:
            hierarchy = r.get("hierarchy", {})
            out.append(
                {
                    "title": str(r.get("title", title)),
                    "part": str(hierarchy.get("part", "")),
                    "section": str(hierarchy.get("section", "")),
                    "label": r.get("label", ""),
                    "excerpt": r.get("full_text_excerpt", r.get("excerpt", "")),
                    "url": r.get("url", ""),
                }
            )
        return out

    def extract_cross_references(self, text: str) -> list[dict]:
        """Extract CFR cross-references from regulation text using regex patterns."""
        patterns = [
            # "12 CFR 1026.19" or "12 CFR § 1026.19(a)"
            r"(\d{1,2})\s+CFR\s+[§§\s]*(\d+)\.(\d+[\w\(\)\.]*)",
            # "§ 1026.19" or "§§ 1026.18, 1026.19"
            r"[§§]+\s*(\d+)\.(\d+[\w\(\)\.]*)",
            # "part 1024" or "Part 226"
            r"[Pp]art\s+(\d+)",
        ]

        refs: list[dict] = []
        seen: set[str] = set()

        for pat in patterns[:2]:
            for m in re.finditer(pat, text):
                groups = m.groups()
                if len(groups) == 3:
                    t, p, s = groups
                else:
                    t, p, s = "12", groups[0], groups[1]
                key = f"{t}-{p}-{s}"
                if key not in seen:
                    seen.add(key)
                    refs.append(
                        {"raw_text": m.group(0), "title": t, "part": p, "section": s}
                    )

        for m in re.finditer(patterns[2], text):
            p = m.group(1)
            key = f"12-{p}"
            if key not in seen:
                seen.add(key)
                refs.append(
                    {"raw_text": m.group(0), "title": "12", "part": p, "section": ""}
                )

        return refs


# Module-level singleton
_ecfr_client: ECFRClient | None = None


def get_ecfr_client() -> ECFRClient:
    """Return the shared ECFRClient singleton, creating it on first call."""
    global _ecfr_client
    if _ecfr_client is None:
        _ecfr_client = ECFRClient()
    return _ecfr_client
