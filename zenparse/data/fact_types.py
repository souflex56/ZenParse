"""Public JSON contract for one source observation in zenparse.financial.v1."""
from typing import Optional, Sequence, TypedDict


class FinancialPeriod(TypedDict):
    kind: str
    year: int
    start: Optional[str]
    end: str


class CellEvidence(TypedDict):
    evidence_id: str
    artifact_id: Optional[str]
    backend: str
    page: int
    table_id: str
    row: int
    col: int
    source_path: str
    bbox: Optional[Sequence[float]]
    bbox_space: Optional[str]
    granularity: str
    table_title: str
    title_page: int
    header: str
    header_page: Optional[int]
    unit_page: Optional[int]
    unit_text: Optional[str]
    currency_source: Optional[str]
    currency_text: Optional[str]
    continuation_method: Optional[str]


class _ConflictValue(TypedDict, total=False):
    observed_value: str


class FinancialFact(_ConflictValue):
    fact_id: str
    doc_id: str
    metric_key: str
    subject: str
    raw_subject: str
    statement: str
    statement_role: str
    scope: str
    period: Optional[FinancialPeriod]
    comparison: Optional[str]
    basis: str
    raw_value: str
    value: Optional[str]
    value_kind: str
    unit: Optional[str]
    raw_unit: Optional[str]
    multiplier: Optional[int]
    quantum: Optional[str]
    status: str
    evidence: CellEvidence
