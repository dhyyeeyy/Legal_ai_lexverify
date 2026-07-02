"""
courtlistener_verifier.py
--------------------------
CourtListener API v4 integration for flowZint Legal AI.

Three endpoints used:
    1. /api/rest/v4/citation-lookup/  — POST blob of text, returns all citations found
    2. /api/rest/v4/search/           — GET search by case name / keyword
    3. /api/rest/v4/clusters/{id}/    — GET full cluster detail by ID

Citation Lookup response format (per docs):
    [
        {
            "citation"            : "576 U.S. 644",
            "normalized_citations": [...],
            "start_index"         : 0,
            "end_index"           : 12,
            "status"              : 200,       # 200=found, 404=not found, 300=ambiguous, 429=too many
            "error_message"       : "",
            "clusters"            : [          # list of matching cluster objects
                {
                    "id"            : 2812209,
                    "case_name"     : "Obergefell v. Hodges",
                    "date_filed"    : "2015-06-26",
                    "court"         : "scotus",
                    "absolute_url"  : "/opinion/2812209/obergefell-v-hodges/",
                    "citations"     : [{"volume":576,"reporter":"U.S.","page":"644"}],
                    ...
                }
            ]
        }
    ]

Search response format:
    {
        "count"  : 8282593,
        "results": [
            {
                "caseName"     : "Miranda v. Arizona",
                "court"        : "Supreme Court of the United States",
                "dateFiled"    : "1966-06-13",
                "absolute_url" : "/opinion/107384/miranda-v-arizona/",
                "cluster_id"   : 107384,
                "snippet"      : "...",
                "citation"     : ["384 U.S. 436"],
                ...
            }
        ]
    }

Rate limits (free tier):
    5 requests/sec  |  250 citations per citation-lookup request
    Text limit      :  64,000 characters per citation-lookup request
"""

import os
import re
import time
import requests
from dataclasses import dataclass, field
from typing import List, Optional


BASE_URL     = "https://www.courtlistener.com/api/rest/v4"
CASE_URL     = "https://www.courtlistener.com"
TIMEOUT      = 20
MIN_DELAY    = 0.5   # 0.5s between requests — well under 5/sec limit


# ── Data classes ──────────────────────────────────────────────

@dataclass
class ClusterResult:
    """Represents a single matching case cluster from CourtListener."""
    cluster_id  : int
    case_name   : str
    court       : str
    date_filed  : str
    url         : str
    citations   : List[str] = field(default_factory=list)   # e.g. ["384 U.S. 436"]
    snippet     : str = ""


@dataclass
class VerificationResult:
    """Result of verifying a single citation or case name."""
    citation    : str
    found       : bool
    status_code : int   = 200
    clusters    : List[ClusterResult] = field(default_factory=list)
    error       : str   = ""
    source      : str   = "CourtListener"

    @property
    def best(self) -> Optional[ClusterResult]:
        """Return the best matching cluster (first result)."""
        return self.clusters[0] if self.clusters else None

    def to_dict(self) -> dict:
        """Flat dict for pipeline consumption."""
        best = self.best
        return {
            "citation"  : self.citation,
            "found"     : self.found,
            "case_name" : best.case_name  if best else "",
            "court"     : best.court      if best else "",
            "date_filed": best.date_filed if best else "",
            "url"        : f"{CASE_URL}{best.url}" if best else "",
            "snippet"   : best.snippet    if best else "",
            "citations" : best.citations  if best else [],
            "note"      : self.error or (f"Matched {len(self.clusters)} cluster(s)" if self.found else "Not found in CourtListener"),
            "source"    : self.source,
        }


# ── Verifier ──────────────────────────────────────────────────

class CourtListenerVerifier:

    def __init__(self, api_token: str):
        if not api_token:
            raise ValueError("CourtListener API token required.")

        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Token {api_token}",
            "Content-Type" : "application/x-www-form-urlencoded",
            "Accept"       : "application/json",
        })
        self._cache        : dict  = {}
        self._last_request : float = 0.0

    # ── Rate limiter ──────────────────────────────────────────

    def _wait(self):
        elapsed = time.time() - self._last_request
        if elapsed < MIN_DELAY:
            time.sleep(MIN_DELAY - elapsed)
        self._last_request = time.time()

    def _get(self, url: str, params: dict = None) -> Optional[dict]:
        self._wait()
        try:
            r = self.session.get(url, params=params, timeout=TIMEOUT)
            if r.status_code == 200:
                return r.json()
            elif r.status_code == 429:
                retry_after = int(r.headers.get("Retry-After", 60))
                print(f"  [CourtListener] Rate limited — waiting {retry_after}s")
                time.sleep(retry_after)
                return self._get(url, params)
            else:
                print(f"  [CourtListener] GET {r.status_code}: {url}")
                return None
        except requests.exceptions.Timeout:
            print(f"  [CourtListener] Timeout on GET: {url}")
            return None
        except Exception as e:
            print(f"  [CourtListener] GET error: {e}")
            return None

    def _post(self, url: str, data: str) -> Optional[list]:
        """
        POST to citation-lookup.
        data must be form-encoded string: "text=<your text here>"
        Returns list of citation objects or None on error.
        """
        self._wait()
        try:
            r = self.session.post(
                url,
                data    = data,
                headers = {**self.session.headers, "Content-Type": "application/x-www-form-urlencoded"},
                timeout = TIMEOUT,
            )
            if r.status_code == 200:
                return r.json()
            elif r.status_code == 429:
                retry_after = int(r.headers.get("Retry-After", 60))
                print(f"  [CourtListener] Rate limited — waiting {retry_after}s")
                time.sleep(retry_after)
                return self._post(url, data)
            else:
                print(f"  [CourtListener] POST {r.status_code}: {r.text[:300]}")
                return None
        except requests.exceptions.Timeout:
            print(f"  [CourtListener] Timeout on POST")
            return None
        except Exception as e:
            print(f"  [CourtListener] POST error: {e}")
            return None

    # ── Parse cluster object ──────────────────────────────────

    def _parse_cluster(self, raw: dict, snippet: str = "") -> ClusterResult:
        """Parse a cluster dict from citation-lookup or search response."""
        # citations field is a list of dicts like {"volume":384,"reporter":"U.S.","page":"436"}
        citations = []
        for c in raw.get("citations", []):
            if isinstance(c, dict):
                vol  = c.get("volume", "")
                rep  = c.get("reporter", "")
                page = c.get("page", "")
                if vol and rep and page:
                    citations.append(f"{vol} {rep} {page}")
            elif isinstance(c, str):
                citations.append(c)

        return ClusterResult(
            cluster_id = raw.get("id", 0),
            case_name  = raw.get("case_name", "") or raw.get("caseName", ""),
            court      = raw.get("court", "") or raw.get("court_citation_string", ""),
            date_filed = raw.get("date_filed", "") or raw.get("dateFiled", ""),
            url        = raw.get("absolute_url", ""),
            citations  = citations,
            snippet    = snippet or raw.get("snippet", "")[:300],
        )

    # ── 1. Citation Lookup (main method) ──────────────────────

    def verify_citations(self, text: str) -> List[VerificationResult]:
        """
        Send a blob of text to CourtListener citation-lookup API.
        It extracts and verifies ALL US citations found in the text.

        Uses POST with form-encoded body: text=<your text>
        Returns list of VerificationResult — one per citation found.

        Status codes per citation:
            200 → found and matched to exactly one cluster
            300 → found but matched multiple clusters (ambiguous)
            404 → citation parsed but not found in CourtListener
            429 → too many citations (> 250) — parsed but not matched
        """
        # Truncate to 64k char limit
        text = text[:64000]

        # Cache check
        cache_key = f"lookup:{hash(text)}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        print(f"  [CourtListener] Citation lookup ({len(text)} chars)…")

        raw_results = self._post(
            f"{BASE_URL}/citation-lookup/",
            data=f"text={requests.utils.quote(text)}",
        )

        if not raw_results:
            return []

        results = []
        for item in raw_results:
            citation   = item.get("citation", "")
            status     = item.get("status", 404)
            error_msg  = item.get("error_message", "")
            raw_clusters = item.get("clusters", [])

            if status == 200 and raw_clusters:
                clusters = [self._parse_cluster(c) for c in raw_clusters]
                result   = VerificationResult(
                    citation    = citation,
                    found       = True,
                    status_code = status,
                    clusters    = clusters,
                )
                icon = "✅"

            elif status == 300 and raw_clusters:
                # Ambiguous — multiple matches, still useful
                clusters = [self._parse_cluster(c) for c in raw_clusters]
                result   = VerificationResult(
                    citation    = citation,
                    found       = True,
                    status_code = status,
                    clusters    = clusters,
                    error       = f"Ambiguous — matched {len(clusters)} cases",
                )
                icon = "⚠️"

            elif status == 404:
                result = VerificationResult(
                    citation    = citation,
                    found       = False,
                    status_code = 404,
                    error       = error_msg or "Not found in CourtListener database",
                )
                icon = "❌"

            else:
                result = VerificationResult(
                    citation    = citation,
                    found       = False,
                    status_code = status,
                    error       = error_msg or f"Status {status}",
                )
                icon = "❓"

            results.append(result)
            best = result.best
            case = best.case_name if best else ""
            print(f"    {icon} [{status}] {citation}" + (f" → {case}" if case else ""))

        self._cache[cache_key] = results
        return results

    # ── 2. Search by case name / keyword ──────────────────────

    def search_opinions(
        self,
        query      : str,
        max_results: int = 3,
        court      : str = None,   # e.g. "scotus", "ca9", "dcd"
    ) -> List[VerificationResult]:
        """
        Search CourtListener opinions by case name or keyword.
        Uses /api/rest/v4/search/?type=o&q=<query>

        Best for: case name lookups when no reporter citation is present.
        e.g. "Brown v Board of Education"
        """
        cache_key = f"search:{query.lower().strip()}:{court}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        print(f"  [CourtListener] Searching opinions: '{query}'")

        params = {
            "q"        : query,
            "type"     : "o",           # opinions
            "order_by" : "score desc",
        }
        if court:
            params["court"] = court

        data = self._get(f"{BASE_URL}/search/", params=params)
        if not data:
            return []

        raw_results = data.get("results", [])[:max_results]
        if not raw_results:
            result = VerificationResult(
                citation = query,
                found    = False,
                error    = "No results found in CourtListener search",
            )
            self._cache[cache_key] = [result]
            return [result]

        results = []
        for raw in raw_results:
            cluster  = self._parse_cluster(raw, snippet=raw.get("snippet", ""))
            citation = ", ".join(raw.get("citation", [])) or query

            result = VerificationResult(
                citation = citation,
                found    = True,
                clusters = [cluster],
            )
            results.append(result)
            print(f"    ✅ {cluster.case_name} ({cluster.date_filed}) — {cluster.court}")

        self._cache[cache_key] = results
        return results

    # ── 3. Get cluster detail by ID ───────────────────────────

    def get_cluster(self, cluster_id: int) -> Optional[ClusterResult]:
        """
        Fetch full details of a specific cluster by ID.
        Useful after citation-lookup returns a cluster_id to get more info.
        """
        cache_key = f"cluster:{cluster_id}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        data = self._get(f"{BASE_URL}/clusters/{cluster_id}/")
        if not data:
            return None

        result = self._parse_cluster(data)
        self._cache[cache_key] = result
        return result

    # ── Smart verify — auto-routes ────────────────────────────

    def verify(self, citation: str) -> dict:
        """
        Main entry point for pipeline.
        Auto-routes to citation-lookup or search based on citation format.

        Returns flat dict compatible with pipeline's verifications list.
        """
        citation = citation.strip()

        # Reporter pattern → citation lookup (most accurate)
        # e.g. "384 U.S. 436", "576 U.S. 644", "347 U.S. 483"
        if re.search(r'\d+\s+[A-Z][A-Za-z.]+\s+\d+', citation):
            results = self.verify_citations(citation)
            if results:
                return results[0].to_dict()

        # Case name → search
        results = self.search_opinions(citation, max_results=1)
        if results:
            return results[0].to_dict()

        return {
            "citation": citation,
            "found"   : False,
            "note"    : "Could not verify — no results returned",
            "source"  : "CourtListener",
        }

    @property
    def cache_size(self) -> int:
        return len(self._cache)


# ── Quick test ────────────────────────────────────────────────

if __name__ == "__main__":
    token = os.getenv("COURTLISTENER_API_TOKEN", "4157f1c4ffb675161261f413b07d64a4446f3ac0")
    if not token:
        print("Set COURTLISTENER_API_TOKEN env var to test")
        exit(1)

    verifier = CourtListenerVerifier(api_token=token)

    print("\n" + "="*60)
    print("  CourtListener Verifier — Test Suite")
    print("="*60)

    # ── Test 1: Citation lookup on text blob ──────────────────
    print("\n[Test 1] Citation lookup — mix of real and fabricated")
    sample = (
        "The court relied on Miranda v. Arizona, 384 U.S. 436 (1966) "
        "and Brown v. Board of Education, 347 U.S. 483 (1954). "
        "It also cited the fabricated case Smith v. Jones, 999 U.S. 999 (2099) "
        "and Varghese v. China Southern Airlines Co., 925 F.3d 1339 (11th Cir. 2019)."
    )
    results = verifier.verify_citations(sample)
    for r in results:
        d = r.to_dict()
        print(f"\n  Citation  : {d['citation']}")
        print(f"  Found     : {d['found']}")
        if d['found']:
            print(f"  Case      : {d['case_name']}")
            print(f"  Court     : {d['court']}")
            print(f"  Date      : {d['date_filed']}")
            print(f"  URL       : {d['url']}")

    # ── Test 2: Case name search ──────────────────────────────
    print("\n\n[Test 2] Case name search")
    results2 = verifier.search_opinions("Roe v. Wade abortion", max_results=2)
    for r in results2:
        d = r.to_dict()
        print(f"  Case : {d['case_name']} | Date: {d['date_filed']}")
        print(f"  URL  : {d['url']}")

    # ── Test 3: Smart verify ──────────────────────────────────
    print("\n\n[Test 3] Smart verify")
    for c in ["576 U.S. 644", "Citizens United v. FEC", "925 F.3d 1339"]:
        r = verifier.verify(c)
        icon = "✅" if r["found"] else "❌"
        print(f"  {icon} {c}")
        if r["found"]:
            print(f"     → {r['case_name']} ({r['date_filed']})")

    print(f"\n  Cache: {verifier.cache_size} entries")