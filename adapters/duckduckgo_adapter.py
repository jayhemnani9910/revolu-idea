"""DuckDuckGo Search Adapter (Free & Open Source)."""
import asyncio
from datetime import datetime
from typing import List

from ports.search import SearchPort
from domain.models import Citation
from domain.exceptions import AdapterError


class DuckDuckGoSearchAdapter(SearchPort):
    """
    Adapter for DuckDuckGo Search.
    
    COMPLETELY FREE. No API key required.
    Uses the 'ddgs' library (successor of duckduckgo_search) to scrape results.
    """

    def __init__(self, max_retries: int = 3, delay: float = 1.0):
        try:
            from ddgs import DDGS
            from ddgs.exceptions import DDGSException
        except ImportError as e:
            raise ImportError(
                "ddgs is required for DuckDuckGoSearchAdapter. "
                "Install with: pip install ddgs"
            ) from e

        self._ddgs = DDGS()
        self._ddgs_error = DDGSException
        self._max_retries = max_retries
        self._delay = delay
        # Red and blue teams search at the same time; one DDGS client, one call at a time.
        self._lock = asyncio.Lock()

    async def _ddg_call(self, fn):
        """Run one blocking DDGS call in a thread, one at a time, `delay` seconds apart."""
        async with self._lock:
            try:
                return await asyncio.to_thread(fn)
            except self._ddgs_error as e:
                # ddgs raises instead of returning [] when nothing matched.
                if str(e) == "No results found.":
                    return []
                raise
            finally:
                await asyncio.sleep(self._delay)  # be polite before the next call

    @property
    def provider_name(self) -> str:
        return "duckduckgo"

    async def search(
        self,
        query: str,
        max_results: int = 5,
        search_depth: str = "basic",
        allow_fallback: bool = True,
    ) -> List[Citation]:
        """
        Execute a standard web search using DuckDuckGo.
        allow_fallback: on no results, retry with keywords, then Wikipedia.
        """
        # DuckDuckGo rate limiting handling (simple backoff)
        last_error: Exception | None = None
        for attempt in range(self._max_retries):
            try:
                # DDGS operations are synchronous (and often generator-based), so run in a thread and materialize.
                results = await self._ddg_call(
                    lambda: list(self._ddgs.text(query=query, max_results=max_results))
                )

                # Fallback: if no results, try aggressive keyword extraction
                simplified_query = ""
                if not results and allow_fallback:
                    words = query.split()
                    # simple stoplist
                    stoplist = {"the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by", "is", "are", "was", "were", "be", "been", "that", "which", "who", "whom", "this", "these", "those", "hypothesis", "causal", "relationship", "between", "leading", "contributes", "indicates"}
                    keywords = [w for w in words if w.lower().strip(".,:;") not in stoplist]
                    # take up to 6 key terms
                    simplified_query = " ".join(keywords[:6])
                    
                    if simplified_query and simplified_query != query:
                        print(f"  -> Fallback search (DDG): '{simplified_query}'")
                        results = await self._ddg_call(
                            lambda: list(
                                self._ddgs.text(query=simplified_query, max_results=max_results)
                            )
                        )

                # Final Fallback: Wikipedia
                if not results and allow_fallback:
                    try:
                        wiki_query = simplified_query or query
                        print(f"  -> Fallback search (Wikipedia): '{wiki_query}'")
                        # The wikipedia package does blocking HTTP, keep it off the event loop.
                        results = await asyncio.to_thread(self._wikipedia_lookup, wiki_query)
                    except Exception as e:
                        print(f"Wikipedia fallback failed: {e}")
                
                citations = []
                for res in results:
                    citations.append(Citation(
                        url=res.get("href", ""),
                        title=res.get("title", "Untitled"),
                        snippet=res.get("body", "")[:1000],  # DDG returns 'body' as snippet
                        credibility_score=self.calculate_credibility(res.get("href", ""), res.get("title", "")),
                        access_date=datetime.now(),
                        domain=self._extract_domain(res.get("href", ""))
                    ))

                return citations

            except Exception as e:
                print(f"DDG Search warning (attempt {attempt+1}): {e}")
                last_error = e
                if attempt + 1 < self._max_retries:
                    await asyncio.sleep(2 * (attempt + 1))

        # Every attempt failed: say so, instead of looking like an empty result.
        raise AdapterError("DuckDuckGoSearchAdapter", "search", last_error)

    @staticmethod
    def _wikipedia_lookup(query: str) -> list[dict]:
        """Top Wikipedia page for the query, shaped like a DDG result."""
        import wikipedia

        page_titles = wikipedia.search(query, results=1)
        if not page_titles:
            return []
        page = wikipedia.page(page_titles[0], auto_suggest=False)
        return [{"href": page.url, "title": page.title, "body": page.summary[:1000]}]

    async def search_news(
        self,
        query: str,
        max_results: int = 5,
        days_back: int = 7,
    ) -> List[Citation]:
        """
        Execute a news search using DuckDuckGo.
        """
        last_error: Exception | None = None
        for attempt in range(self._max_retries):
            try:
                # 'd' parameter controls time range (e.g., 'w' for week, 'm' for month)
                # We map days_back to roughly 'w' or 'm'
                time_range = "w" if days_back <= 7 else "m"
                
                results = await self._ddg_call(
                    lambda: list(
                        self._ddgs.news(
                            query=query,
                            max_results=max_results,
                            timelimit=time_range,
                        )
                    )
                )

                citations = []
                for res in results:
                    citations.append(Citation(
                        url=res.get("url", ""),
                        title=res.get("title", "Untitled"),
                        snippet=res.get("body", "")[:1000],
                        credibility_score=self.calculate_credibility(res.get("url", ""), res.get("title", "")),
                        access_date=datetime.now(),
                        domain=res.get("source", "News")
                    ))

                return citations

            except Exception as e:
                print(f"DDG News warning (attempt {attempt+1}): {e}")
                last_error = e
                if attempt + 1 < self._max_retries:
                    await asyncio.sleep(2 * (attempt + 1))

        # Every attempt failed: say so, instead of looking like an empty result.
        raise AdapterError("DuckDuckGoSearchAdapter", "search_news", last_error)

    async def search_academic(
        self,
        query: str,
        max_results: int = 5,
    ) -> List[Citation]:
        """
        Simulate academic search by appending 'site:arxiv.org OR site:edu ...'
        """
        academic_query = f"{query} (site:arxiv.org OR site:edu OR site:ac.uk OR filetype:pdf)"
        # No keyword or Wikipedia fallback: those would pass off general pages as academic.
        return await self.search(academic_query, max_results, allow_fallback=False)

    def _extract_domain(self, url: str) -> str:
        try:
            return url.split("//")[-1].split("/")[0]
        except Exception:
            return "unknown"
