import feedparser
from typing import List, Dict
import requests
from pydantic import BaseModel
from typing import Literal


class AcademicEvidenceQuery(BaseModel):
    intent: Literal[
        "search_papers",
        "paper_metadata",
        "paper_citations",
        "paper_references",
        "related_papers",
        "author_profile",
        "full_paper_context",
    ]

    query: str | None = None
    paper_id: str | None = None
    author_id: str | None = None
    max_results: int = 10

# arXiv client
def _arxiv_search(
    query: str,
    max_results: int = 10,
) -> List[Dict]:
    url = (
        "http://export.arxiv.org/api/query"
        f"?search_query=all:{query}"
        f"&start=0&max_results={max_results}"
    )

    feed = feedparser.parse(url)
    if not feed.entries:
        raise ArxivAPIError("No arXiv results")

    results = []
    for entry in feed.entries:
        results.append({
            "id": entry.id,
            "title": entry.title,
            "summary": entry.summary,
            "authors": [a.name for a in entry.authors],
            "published": entry.published,
            "categories": [t["term"] for t in entry.tags],
            "pdf_url": next(
                l.href for l in entry.links if l.type == "application/pdf"
            ),
        })

    return results

# semantic scholar client
SEMANTIC_SCHOLAR_BASE = "https://api.semanticscholar.org/graph/v1"


def _semantic_scholar_get(path: str, params: dict) -> dict:
    url = f"{SEMANTIC_SCHOLAR_BASE}{path}"
    r = requests.get(url, params=params, timeout=10)
    r.raise_for_status()
    return r.json()

def fetch_arxiv_papers(
    query: str,
    max_results: int = 10,
) -> List[Dict]:
    """
    Search arXiv for preprints and return metadata + PDF URLs.
    """
    return _arxiv_search(query, max_results)

def fetch_paper_metadata(paper_id: str) -> dict:
    """
    Fetch full paper metadata from Semantic Scholar.
    """
    return _semantic_scholar_get(
        f"/paper/{paper_id}",
        params={
            "fields": (
                "title,abstract,year,authors,"
                "venue,citationCount,referenceCount,"
                "influentialCitationCount"
            )
        },
    )

def fetch_paper_citations(paper_id: str, limit: int = 20) -> dict:
    """
    Fetch papers that cite this paper.
    """
    return _semantic_scholar_get(
        f"/paper/{paper_id}/citations",
        params={
            "limit": limit,
            "fields": "title,year,authors,venue,citationCount",
        },
    )


def fetch_paper_references(paper_id: str, limit: int = 20) -> dict:
    """
    Fetch references cited by this paper.
    """
    return _semantic_scholar_get(
        f"/paper/{paper_id}/references",
        params={
            "limit": limit,
            "fields": "title,year,authors,venue,citationCount",
        },
    )

def fetch_author_profile(author_id: str) -> dict:
    """
    Fetch author metadata and influence metrics.
    """
    return _semantic_scholar_get(
        f"/author/{author_id}",
        params={
            "fields": (
                "name,affiliations,paperCount,"
                "citationCount,hIndex"
            )
        },
    )

def fetch_related_papers(paper_id: str, limit: int = 10) -> dict:
    """
    Fetch papers semantically related to a given paper.
    """
    return _semantic_scholar_get(
        f"/paper/{paper_id}/related",
        params={
            "limit": limit,
            "fields": "title,year,authors,venue,citationCount",
        },
    )


def fetch_academic_evidence(query: AcademicEvidenceQuery) -> dict:
    """
    Unified academic evidence capability.
    Routes to arXiv or Semantic Scholar as appropriate.
    """

    if query.intent == "search_papers":
        if not query.query:
            raise ValueError("query required for search_papers")

        return {
            "source": "arXiv",
            "data": fetch_arxiv_papers(
                query=query.query,
                max_results=query.max_results,
            ),
        }

    if query.intent == "paper_metadata":
        return {
            "source": "SemanticScholar",
            "data": fetch_paper_metadata(query.paper_id),
        }

    if query.intent == "paper_citations":
        return {
            "source": "SemanticScholar",
            "data": fetch_paper_citations(
                query.paper_id,
                limit=query.max_results,
            ),
        }

    if query.intent == "paper_references":
        return {
            "source": "SemanticScholar",
            "data": fetch_paper_references(
                query.paper_id,
                limit=query.max_results,
            ),
        }

    if query.intent == "related_papers":
        return {
            "source": "SemanticScholar",
            "data": fetch_related_papers(
                query.paper_id,
                limit=query.max_results,
            ),
        }

    if query.intent == "author_profile":
        return {
            "source": "SemanticScholar",
            "data": fetch_author_profile(query.author_id),
        }

    if query.intent == "full_paper_context":
        return {
            "source": "SemanticScholar",
            "data": {
                "metadata": fetch_paper_metadata(query.paper_id),
                "citations": fetch_paper_citations(query.paper_id),
                "references": fetch_paper_references(query.paper_id),
                "related": fetch_related_papers(query.paper_id),
            },
        }

    raise ValueError(f"Unsupported academic intent: {query.intent}")
