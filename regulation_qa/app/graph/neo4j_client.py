"""Neo4j async client for the CFR citation graph — nodes, edges, and Cypher helpers."""

import asyncio
from typing import Any

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

_neo4j_client: "Neo4jClient | None" = None


def _section_id(title: str, part: str, section: str) -> str:
    """Build the canonical section node ID."""
    return f"{title}-{part}-{section}"


def _part_id(title: str, part: str) -> str:
    """Build the canonical part node ID."""
    return f"{title}-{part}"


class Neo4jClient:
    """Thin async wrapper around the neo4j driver for citation-graph operations."""

    def __init__(self) -> None:
        """Prepare settings; driver is created lazily on first use."""
        self._settings = get_settings()
        self._driver: Any = None

    async def _get_driver(self) -> Any:
        """Return the async Neo4j driver, initialising it on first call."""
        if self._driver is None:
            try:
                from neo4j import AsyncGraphDatabase

                self._driver = AsyncGraphDatabase.driver(
                    self._settings.neo4j_uri,
                    auth=(self._settings.neo4j_user, self._settings.neo4j_password),
                )
                await self._ensure_constraints()
                logger.info("Neo4j driver connected to %s", self._settings.neo4j_uri)
            except Exception as exc:
                logger.error("Neo4j connection failed: %s", exc)
                self._driver = None
                raise
        return self._driver

    async def _ensure_constraints(self) -> None:
        """Create uniqueness constraints for the CFR graph schema."""
        constraints = [
            "CREATE CONSTRAINT IF NOT EXISTS FOR (t:CfrTitle) REQUIRE t.number IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (p:CfrPart) REQUIRE p.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (s:CfrSection) REQUIRE s.id IS UNIQUE",
        ]
        driver = self._driver
        async with driver.session() as session:
            for cypher in constraints:
                try:
                    await session.run(cypher)
                except Exception as exc:
                    logger.warning("Constraint creation issue (may already exist): %s", exc)

    async def is_connected(self) -> bool:
        """Return True if the Neo4j driver can reach the database."""
        try:
            driver = await self._get_driver()
            await driver.verify_connectivity()
            return True
        except Exception:
            return False

    async def close(self) -> None:
        """Close the Neo4j driver connection."""
        if self._driver:
            await self._driver.close()
            self._driver = None

    async def upsert_section(self, section_data: dict) -> None:
        """Merge a CfrSection node, creating or updating all properties."""
        title = section_data.get("title", "")
        part = section_data.get("part", "")
        section = section_data.get("section", "")
        sid = _section_id(title, part, section)
        pid = _part_id(title, part)

        cypher = """
        MERGE (t:CfrTitle {number: $title})
        MERGE (p:CfrPart {id: $part_id})
          ON CREATE SET p.title = $title, p.part = $part, p.short_name = ''
        MERGE (s:CfrSection {id: $sid})
          ON CREATE SET s.title = $title, s.part = $part, s.section = $section,
                        s.text_snippet = $snippet, s.url = $url,
                        s.version_hash = $version_hash, s.cached_at = $cached_at
          ON MATCH SET  s.text_snippet = $snippet, s.url = $url,
                        s.version_hash = $version_hash, s.cached_at = $cached_at
        MERGE (t)-[:CONTAINS]->(p)
        MERGE (p)-[:CONTAINS]->(s)
        """
        text = section_data.get("text", "")
        try:
            driver = await self._get_driver()
            async with driver.session() as sess:
                await sess.run(
                    cypher,
                    title=title,
                    part_id=pid,
                    part=part,
                    sid=sid,
                    section=section,
                    snippet=text[:500],
                    url=section_data.get("url", ""),
                    version_hash=section_data.get("version_hash", ""),
                    cached_at=section_data.get("fetched_at", ""),
                )
        except Exception as exc:
            logger.error("upsert_section failed for %s: %s", sid, exc)

    async def upsert_reference(self, from_id: str, to_id: str) -> None:
        """Create a REFERENCES edge between two CfrSection nodes if it does not exist."""
        cypher = """
        MERGE (a:CfrSection {id: $from_id})
        MERGE (b:CfrSection {id: $to_id})
        MERGE (a)-[:REFERENCES]->(b)
        """
        try:
            driver = await self._get_driver()
            async with driver.session() as sess:
                await sess.run(cypher, from_id=from_id, to_id=to_id)
        except Exception as exc:
            logger.error("upsert_reference failed %s -> %s: %s", from_id, to_id, exc)

    async def get_references(self, title: str, part: str, section: str) -> list[dict]:
        """Return all sections that this section directly references."""
        sid = _section_id(title, part, section)
        cypher = """
        MATCH (s:CfrSection {id: $sid})-[:REFERENCES]->(ref:CfrSection)
        RETURN ref
        """
        try:
            driver = await self._get_driver()
            async with driver.session() as sess:
                result = await sess.run(cypher, sid=sid)
                records = await result.data()
                return [dict(r["ref"]) for r in records]
        except Exception as exc:
            logger.error("get_references failed for %s: %s", sid, exc)
            return []

    async def get_referenced_by(self, title: str, part: str, section: str) -> list[dict]:
        """Return all sections that reference this section."""
        sid = _section_id(title, part, section)
        cypher = """
        MATCH (s:CfrSection)<-[:REFERENCES]-(source:CfrSection)
        WHERE s.id = $sid
        RETURN source
        """
        try:
            driver = await self._get_driver()
            async with driver.session() as sess:
                result = await sess.run(cypher, sid=sid)
                records = await result.data()
                return [dict(r["source"]) for r in records]
        except Exception as exc:
            logger.error("get_referenced_by failed for %s: %s", sid, exc)
            return []

    async def get_citation_chain(
        self, title: str, part: str, max_hops: int = 3
    ) -> list[dict]:
        """Return sections reachable from a part via REFERENCES edges, up to max_hops deep."""
        pid = _part_id(title, part)
        cypher = f"""
        MATCH path = (p:CfrPart {{id: $pid}})-[:CONTAINS]->(s:CfrSection)
                     -[:REFERENCES*1..{max_hops}]->(connected:CfrSection)
        RETURN connected, length(path) as hops
        ORDER BY hops ASC
        """
        try:
            driver = await self._get_driver()
            async with driver.session() as sess:
                result = await sess.run(cypher, pid=pid)
                records = await result.data()
                return [{"section": dict(r["connected"]), "hops": r["hops"]} for r in records]
        except Exception as exc:
            logger.error("get_citation_chain failed for %s: %s", pid, exc)
            return []

    async def section_exists(self, title: str, part: str, section: str) -> bool:
        """Return True if a CfrSection node exists in the graph."""
        sid = _section_id(title, part, section)
        cypher = "MATCH (s:CfrSection {id: $sid}) RETURN count(s) AS n"
        try:
            driver = await self._get_driver()
            async with driver.session() as sess:
                result = await sess.run(cypher, sid=sid)
                record = await result.single()
                return bool(record and record["n"] > 0)
        except Exception as exc:
            logger.error("section_exists failed for %s: %s", sid, exc)
            return False

    async def get_all_parts_for_title(self, title: str) -> list[dict]:
        """Return all CfrPart nodes for a given title number."""
        cypher = """
        MATCH (t:CfrTitle {number: $title})-[:CONTAINS]->(p:CfrPart)
        RETURN p
        ORDER BY p.part
        """
        try:
            driver = await self._get_driver()
            async with driver.session() as sess:
                result = await sess.run(cypher, title=title)
                records = await result.data()
                return [dict(r["p"]) for r in records]
        except Exception as exc:
            logger.error("get_all_parts_for_title failed for title %s: %s", title, exc)
            return []

    async def get_citation_subgraph(self, title: str, part: str) -> dict:
        """Return nodes and edges for the citation subgraph of a CFR part."""
        pid = _part_id(title, part)
        cypher = """
        MATCH (p:CfrPart {id: $pid})-[:CONTAINS]->(s:CfrSection)
        OPTIONAL MATCH (s)-[:REFERENCES]->(ref:CfrSection)
        RETURN s, ref
        """
        nodes: dict[str, dict] = {}
        edges: list[dict] = []
        try:
            driver = await self._get_driver()
            async with driver.session() as sess:
                result = await sess.run(cypher, pid=pid)
                records = await result.data()
                for r in records:
                    src = dict(r["s"])
                    nodes[src["id"]] = src
                    if r["ref"]:
                        tgt = dict(r["ref"])
                        nodes[tgt["id"]] = tgt
                        edges.append({"from": src["id"], "to": tgt["id"]})
        except Exception as exc:
            logger.error("get_citation_subgraph failed for %s: %s", pid, exc)

        return {"nodes": list(nodes.values()), "edges": edges}


def get_neo4j_client() -> Neo4jClient:
    """Return the shared Neo4jClient singleton, creating it on first call."""
    global _neo4j_client
    if _neo4j_client is None:
        _neo4j_client = Neo4jClient()
    return _neo4j_client
