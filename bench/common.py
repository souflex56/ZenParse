"""Benchmark scope (fixed before producing system outputs) and provenance helpers."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATEMENTS = {"balance_sheet": "资产负债表", "income_statement": "利润表", "cash_flow": "现金流量表"}
LABELS = {
    "balance_sheet": {
        "cash": "货币资金", "accounts_receivable": "应收账款", "inventories": "存货",
        "current_assets": "流动资产合计", "total_assets": "资产总计",
        "current_liabilities": "流动负债合计", "total_liabilities": "负债合计",
        "total_equity": "所有者权益合计", "equity_parent": "归属于母公司所有者权益合计",
    },
    "income_statement": {
        "revenue": "营业收入", "operating_cost": "营业成本", "operating_profit": "营业利润",
        "profit_before_tax": "利润总额", "net_profit": "净利润",
        "rd_expenses": "研发费用", "taxes_and_surcharges": "税金及附加",
    },
    "cash_flow": {
        "operating_cash_flow": "经营活动产生的现金流量净额",
        "investing_cash_flow": "投资活动产生的现金流量净额",
        "financing_cash_flow": "筹资活动产生的现金流量净额",
        "closing_cash": "期末现金及现金等价物余额",
    },
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path):
    with open(path, "rb") as source:
        digest = hashlib.sha256()
        while block := source.read(1024 * 1024):
            digest.update(block)
        return digest.hexdigest()


def documents(manifest):
    docs = read_json(manifest)["documents"]
    if not docs or len({doc["doc_id"] for doc in docs}) != len(docs):
        raise ValueError("Manifest needs unique, nonempty document IDs")
    for doc in docs:
        if sha256(ROOT / doc["pdf"]) != doc["pdf_sha256"]:
            raise ValueError(f"PDF digest mismatch for {doc['doc_id']}")
    return docs
