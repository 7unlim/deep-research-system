import requests
from typing import Dict

from typing import Literal
from pydantic import BaseModel


class CompanyFinancialQuery(BaseModel):
    intent: Literal[
        "revenue",
        "research_and_development",
        "stock_based_compensation",
        "operating_income",
        "shares_outstanding",
        "operating_cashflow",
        "full_financial_snapshot",
    ]

    ticker: str
    start_year: int 
    end_year: int 


HEADERS = {
    "User-Agent": "AcademicResearchBot/1.0 (contact: juneyballooney123@gmail.com)"
}


def _edgar_get_json(url: str, timeout: int = 10) -> dict:
    r = requests.get(url, headers=HEADERS, timeout=timeout)
    r.raise_for_status()
    return r.json()

def resolve_cik(ticker: str) -> str:
    """
    Resolve a stock ticker to a zero-padded CIK.
    """
    ticker = ticker.upper()
    mapping = _edgar_get_json(
        "https://www.sec.gov/files/company_tickers.json"
    )

    for entry in mapping.values():
        if entry["ticker"] == ticker:
            return str(entry["cik_str"]).zfill(10)

    raise EdgarAPIError(f"CIK not found for ticker {ticker}")

def fetch_company_facts(cik: str) -> dict:
    """
    Fetch all XBRL company facts for a firm.
    """
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    return _edgar_get_json(url)

def fetch_company_revenue(
    ticker: str,
    start_year: int = 2015,
    end_year: int = 2024,
) -> Dict[str, float]:
    cik = resolve_cik(ticker)
    facts = fetch_company_facts(cik)

    revenue_facts = facts["facts"]["us-gaap"]["Revenues"]["units"]["USD"]

    return {
        item["fy"]: item["val"]
        for item in revenue_facts
        if start_year <= item["fy"] <= end_year
    }

def fetch_company_rnd(
    ticker: str,
    start_year: int = 2015,
    end_year: int = 2024,
) -> Dict[str, float]:
    cik = resolve_cik(ticker)
    facts = fetch_company_facts(cik)

    rnd_facts = facts["facts"]["us-gaap"]["ResearchAndDevelopmentExpense"]["units"]["USD"]

    return {
        item["fy"]: item["val"]
        for item in rnd_facts
        if start_year <= item["fy"] <= end_year
    }

def fetch_company_stock_comp(
    ticker: str,
    start_year: int = 2015,
    end_year: int = 2024,
) -> Dict[str, float]:
    cik = resolve_cik(ticker)
    facts = fetch_company_facts(cik)

    sbc_facts = facts["facts"]["us-gaap"]["ShareBasedCompensation"]["units"]["USD"]

    return {
        item["fy"]: item["val"]
        for item in sbc_facts
        if start_year <= item["fy"] <= end_year
    }

def fetch_company_operating_income(
    ticker: str,
    start_year: int = 2015,
    end_year: int = 2024,
) -> Dict[str, float]:
    cik = resolve_cik(ticker)
    facts = fetch_company_facts(cik)

    op_facts = facts["facts"]["us-gaap"]["OperatingIncomeLoss"]["units"]["USD"]

    return {
        item["fy"]: item["val"]
        for item in op_facts
        if start_year <= item["fy"] <= end_year
    }

def fetch_company_shares_outstanding(
    ticker: str,
    start_year: int = 2015,
    end_year: int = 2024,
) -> Dict[str, float]:
    cik = resolve_cik(ticker)
    facts = fetch_company_facts(cik)

    shares_facts = facts["facts"]["us-gaap"]["CommonStockSharesOutstanding"]["units"]["shares"]

    return {
        item["fy"]: item["val"]
        for item in shares_facts
        if start_year <= item["fy"] <= end_year
    }

def fetch_company_operating_cashflow(
    ticker: str,
    start_year: int = 2015,
    end_year: int = 2024,
) -> Dict[str, float]:
    cik = resolve_cik(ticker)
    facts = fetch_company_facts(cik)

    cf_facts = facts["facts"]["us-gaap"]["NetCashProvidedByUsedInOperatingActivities"]["units"]["USD"]

    return {
        item["fy"]: item["val"]
        for item in cf_facts
        if start_year <= item["fy"] <= end_year
    }


def fetch_company_financial_data(query: CompanyFinancialQuery) -> dict:
    """
    Unified company financials capability.
    Routes semantic intents to SEC EDGAR adapters.
    """

    ticker = query.ticker.upper()

    if query.intent == "revenue":
        return {
            "source": "SEC_EDGAR",
            "metric": "revenue",
            "data": fetch_company_revenue(
                ticker,
                query.start_year,
                query.end_year,
            ),
        }

    if query.intent == "research_and_development":
        return {
            "source": "SEC_EDGAR",
            "metric": "r_and_d",
            "data": fetch_company_rnd(
                ticker,
                query.start_year,
                query.end_year,
            ),
        }

    if query.intent == "stock_based_compensation":
        return {
            "source": "SEC_EDGAR",
            "metric": "stock_based_compensation",
            "data": fetch_company_stock_comp(
                ticker,
                query.start_year,
                query.end_year,
            ),
        }

    if query.intent == "operating_income":
        return {
            "source": "SEC_EDGAR",
            "metric": "operating_income",
            "data": fetch_company_operating_income(
                ticker,
                query.start_year,
                query.end_year,
            ),
        }

    if query.intent == "shares_outstanding":
        return {
            "source": "SEC_EDGAR",
            "metric": "shares_outstanding",
            "data": fetch_company_shares_outstanding(
                ticker,
                query.start_year,
                query.end_year,
            ),
        }

    if query.intent == "operating_cashflow":
        return {
            "source": "SEC_EDGAR",
            "metric": "operating_cashflow",
            "data": fetch_company_operating_cashflow(
                ticker,
                query.start_year,
                query.end_year,
            ),
        }

    if query.intent == "full_financial_snapshot":
        return {
            "source": "SEC_EDGAR",
            "metric": "full_snapshot",
            "data": {
                "revenue": fetch_company_revenue(ticker, query.start_year, query.end_year),
                "r_and_d": fetch_company_rnd(ticker, query.start_year, query.end_year),
                "stock_based_comp": fetch_company_stock_comp(ticker, query.start_year, query.end_year),
                "operating_income": fetch_company_operating_income(ticker, query.start_year, query.end_year),
                "operating_cashflow": fetch_company_operating_cashflow(ticker, query.start_year, query.end_year),
                "shares_outstanding": fetch_company_shares_outstanding(ticker, query.start_year, query.end_year),
            },
        }

    raise ValueError(f"Unsupported company financial intent: {query.intent}")
