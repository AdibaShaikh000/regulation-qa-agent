"""Tests for the eCFR API async client."""

import json
import pytest
import respx
import httpx

from app.ecfr.client import ECFRClient


@pytest.fixture
def client():
    """Return a fresh ECFRClient for each test."""
    return ECFRClient()


@respx.mock
@pytest.mark.asyncio
async def test_get_titles_returns_list(client: ECFRClient):
    """get_titles() should return a non-empty list of dicts with number and name."""
    respx.get("https://www.ecfr.gov/api/versioner/v1/titles").mock(
        return_value=httpx.Response(
            200,
            json={"titles": [{"number": 12, "name": "Banks and Banking"}]},
        )
    )

    result = await client.get_titles()

    assert isinstance(result, list)
    assert len(result) == 1
    assert result[0]["number"] == "12"
    assert result[0]["name"] == "Banks and Banking"


def test_extract_cross_references_finds_section_refs(client: ECFRClient):
    """extract_cross_references() should find explicit § references in regulation text."""
    text = (
        "As provided in § 1026.19(a)(1), the creditor must also comply with "
        "12 CFR 1026.18 and part 1024 of this chapter."
    )

    refs = client.extract_cross_references(text)

    assert isinstance(refs, list)
    section_refs = [r for r in refs if r.get("section")]
    assert len(section_refs) >= 1
    parts = [r["part"] for r in refs]
    assert "1026" in parts or "1024" in parts


@respx.mock
@pytest.mark.asyncio
async def test_get_section_returns_structured_dict(client: ECFRClient):
    """get_section() should return a dict with title, part, section, text, url, fetched_at."""
    xml_body = "<DIV8><HEAD>§ 1026.19</HEAD><P>Creditor requirements.</P></DIV8>"
    respx.get(
        "https://www.ecfr.gov/api/versioner/v1/full/12/chapter/I/part/1026/section/19"
    ).mock(return_value=httpx.Response(200, text=xml_body))

    result = await client.get_section(title="12", part="1026", section="19")

    assert isinstance(result, dict)
    assert result["title"] == "12"
    assert result["part"] == "1026"
    assert result["section"] == "19"
    assert "text" in result
    assert "url" in result
    assert "fetched_at" in result
    assert len(result["text"]) > 0
