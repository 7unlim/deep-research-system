import requests
from typing import Dict, Optional, Literal
from pydantic import BaseModel

class MacroLaborQuery(BaseModel):
    intent: Literal[
        # BLS — labor & compensation
        "inflation",
        "wage_baseline",
        "occupation_employment",
        "unemployment_rate",
        "total_compensation_growth",
        "labor_productivity",

        # World Bank — macro & institutional
        "macro_indicator",
        "macro_projects",
        "macro_documents",
        "macro_countries",
        "macro_topics",
        "macro_data_catalog",
    ]

    # common parameters
    geography: Optional[str] = "US"
    occupation: Optional[str] = None
    indicator: Optional[str] = None
    query: Optional[str] = None

    start_year: int
    end_year: int 

# world bank apis
def world_bank_indicators_api(indicator: str,
    country: str,
    start_year: int,
    end_year: int,
    timeout: int,
) -> Dict[str, Optional[float]]:
    # country-level numeric time series (GDP, labor, education)
    url = f"https://api.worldbank.org/v2/country/{country}/indicator/{indicator}"
    params = {
        "format": "json",
        "per_page": 100,
        "date": f"{start_year}:{end_year}",
    }

    r = requests.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    data = r.json()

    if not isinstance(data, list) or len(data) < 2:
        raise WorldBankAPIError("Unexpected response")

    return {row["date"]: row["value"] for row in data[1] or []}


def world_bank_documents_api(query: str,
    rows: int = 20,
    offset: int = 0,
    timeout: int = 10,
) -> dict:
    # world bank published reports, strategy documents, policy papers, etc
    url = "https://search.worldbank.org/api/v3/wds"
    params = {
        "format": "json",
        "qterm": query,
        "rows": rows,
        "os": offset,
    }

    r = requests.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    return r.json()

def world_bank_projects_api(country: str,
    rows: int = 50,
    page: int = 1,
    timeout: int = 10,
) -> dict:
    # development projects, funding, and sector data
    url = "https://api.worldbank.org/v2/projects"
    params = {
        "format": "json",
        "countrycode": country,
        "per_page": rows,
        "page": page,
    }

    r = requests.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    return r.json()

def world_bank_countries_api(timeout: int = 10) -> dict:
    # country-level metadata
    url = "https://api.worldbank.org/v2/country"
    params = {"format": "json", "per_page": 400}

    r = requests.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    return r.json()

def world_bank_topics_api(timeout: int = 10) -> dict:
    # topic-level metadata
    url = "https://api.worldbank.org/v2/topic"
    params = {"format": "json"}

    r = requests.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    return r.json()

def world_bank_data_catalog_api(timeout: int = 10) -> dict:
    # metadata about the world bank's data catalog
    url = "https://api.worldbank.org/v2/datacatalog"
    params = {"format": "json"}

    r = requests.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    return r.json()


# bureau of labor stats apis

def _bls_fetch_series(
    series_ids: List[str],
    start_year: int,
    end_year: int,
    timeout: int = 10,
) -> Dict[str, dict]:
    """
    Low-level BLS API client.
    Returns raw time-series data keyed by series ID.
    """
    url = "https://api.bls.gov/publicAPI/v2/timeseries/data/"
    payload = {
        "seriesid": series_ids,
        "startyear": str(start_year),
        "endyear": str(end_year),
    }

    r = requests.post(url, json=payload, timeout=timeout)
    r.raise_for_status()
    data = r.json()

    if data.get("status") != "REQUEST_SUCCEEDED":
        raise BLSAPIError(data.get("message", "BLS request failed"))

    result = {}
    for series in data["Results"]["series"]:
        series_id = series["seriesID"]
        result[series_id] = {
            item["year"]: item["value"] for item in series["data"]
        }

    return result

def fetch_bls_cpi(
    start_year: int = 2010,
    end_year: int = 2024,
) -> Dict[str, float]:
    """
    Fetch CPI-U (All Urban Consumers).
    Used for inflation adjustment.
    """
    CPI_SERIES = "CUUR0000SA0"

    raw = _bls_fetch_series([CPI_SERIES], start_year, end_year)
    return raw[CPI_SERIES]


def fetch_bls_occupation_wages(
    occupation_series_id: str,
    start_year: int = 2018,
    end_year: int = 2024,
) -> Dict[str, float]:
    """
    Fetch median wage data for a specific occupation.
    Caller supplies a validated occupation series ID.
    """
    raw = _bls_fetch_series(
        [occupation_series_id], start_year, end_year
    )
    return raw[occupation_series_id]


def fetch_bls_occupation_employment(
    occupation_series_id: str,
    start_year: int = 2015,
    end_year: int = 2024,
) -> Dict[str, float]:
    """
    Fetch employment counts for an occupation.
    """
    raw = _bls_fetch_series(
        [occupation_series_id], start_year, end_year
    )
    return raw[occupation_series_id]

def fetch_bls_unemployment_rate(
    start_year: int = 2010,
    end_year: int = 2024,
) -> Dict[str, float]:
    """
    Fetch U.S. unemployment rate.
    """
    UNEMPLOYMENT_SERIES = "LNS14000000"

    raw = _bls_fetch_series(
        [UNEMPLOYMENT_SERIES], start_year, end_year
    )
    return raw[UNEMPLOYMENT_SERIES]


def fetch_bls_employment_cost_index(
    start_year: int = 2010,
    end_year: int = 2024,
) -> Dict[str, float]:
    """
    Fetch Employment Cost Index (total compensation).
    """
    ECI_SERIES = "CIU2010000000000I"

    raw = _bls_fetch_series(
        [ECI_SERIES], start_year, end_year
    )
    return raw[ECI_SERIES]

def fetch_bls_productivity(
    start_year: int = 2010,
    end_year: int = 2024,
) -> Dict[str, float]:
    """
    Fetch nonfarm business labor productivity.
    """
    PRODUCTIVITY_SERIES = "PRS85006092"

    raw = _bls_fetch_series(
        [PRODUCTIVITY_SERIES], start_year, end_year
    )
    return raw[PRODUCTIVITY_SERIES]

def fetch_macro_labor_data(query: MacroLaborQuery) -> dict:
    """
    Unified macro labor data capability.
    Routes requests to BLS or World Bank adapters.
    """

    # -------------------------
    # BLS — Labor & Compensation
    # -------------------------

    if query.intent == "inflation":
        return {
            "source": "BLS",
            "data": fetch_bls_cpi(
                start_year=query.start_year,
                end_year=query.end_year,
            ),
        }

    if query.intent == "wage_baseline":
        if not query.occupation:
            raise ValueError("occupation required for wage_baseline")

        return {
            "source": "BLS",
            "data": fetch_bls_occupation_wages(
                occupation_series_id=OCCUPATION_SERIES_MAP[query.occupation],
                start_year=query.start_year,
                end_year=query.end_year,
            ),
        }

    if query.intent == "occupation_employment":
        if not query.occupation:
            raise ValueError("occupation required for occupation_employment")

        return {
            "source": "BLS",
            "data": fetch_bls_occupation_employment(
                occupation_series_id=OCCUPATION_SERIES_MAP[query.occupation],
                start_year=query.start_year,
                end_year=query.end_year,
            ),
        }

    if query.intent == "unemployment_rate":
        return {
            "source": "BLS",
            "data": fetch_bls_unemployment_rate(
                start_year=query.start_year,
                end_year=query.end_year,
            ),
        }

    if query.intent == "total_compensation_growth":
        return {
            "source": "BLS",
            "data": fetch_bls_employment_cost_index(
                start_year=query.start_year,
                end_year=query.end_year,
            ),
        }

    if query.intent == "labor_productivity":
        return {
            "source": "BLS",
            "data": fetch_bls_productivity(
                start_year=query.start_year,
                end_year=query.end_year,
            ),
        }

    # -------------------------
    # World Bank — Macro Context
    # -------------------------

    if query.intent == "macro_indicator":
        if not query.indicator:
            raise ValueError("indicator required for macro_indicator")

        return {
            "source": "WorldBank",
            "data": wb_fetch_indicator(
                indicator=query.indicator,
                country=query.geography,
                start_year=query.start_year,
                end_year=query.end_year,
            ),
        }

    if query.intent == "macro_projects":
        return {
            "source": "WorldBank",
            "data": wb_fetch_projects(
                country=query.geography,
            ),
        }

    if query.intent == "macro_documents":
        if not query.query:
            raise ValueError("query required for macro_documents")

        return {
            "source": "WorldBank",
            "data": wb_search_documents(
                query=query.query,
            ),
        }

    if query.intent == "macro_countries":
        return {
            "source": "WorldBank",
            "data": wb_fetch_countries(),
        }

    if query.intent == "macro_topics":
        return {
            "source": "WorldBank",
            "data": wb_fetch_topics(),
        }

    if query.intent == "macro_data_catalog":
        return {
            "source": "WorldBank",
            "data": wb_fetch_data_catalog(),
        }

    # -------------------------
    # Unsupported
    # -------------------------

    raise ValueError(f"Unsupported macro labor intent: {query.intent}")
