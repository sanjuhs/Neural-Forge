"""Strict reader for local macro summaries. No access to training or promotion."""
from dataclasses import dataclass, fields
from hashlib import sha256
import json
from pathlib import Path
import re

from budget import ROM_BANK_BYTES, SRAM_BANK_BYTES

DEFAULT_TABLE = Path(__file__).with_name("macro_table.json")
MIN_BYTES = {"rom": ROM_BANK_BYTES, "sram": SRAM_BANK_BYTES}
EVIDENCE = {"geometry", "timing", "placement"}


def _object(items):
    if len(items) != len(dict(items)):
        raise ValueError("duplicate JSON key")
    return dict(items)


def _keys(value, expected):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError(f"expected exactly these keys: {sorted(expected)}")


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value)


@dataclass(frozen=True)
class Bank:
    id: str
    kind: str
    depth: int
    word_bits: int
    width_nm: int
    height_nm: int
    halo_x_nm: int
    halo_y_nm: int
    fmax_hz: int
    issue_cycles: int
    latency_cycles: int
    banks_per_group: int
    ports_per_group: int
    evidence: dict
    source: str
    receipt_sha256: str | None

    @property
    def capacity(self):
        return self.depth * self.word_bits // 8

    @property
    def area_nm2(self):
        return self.width_nm * self.height_nm

    def __post_init__(self):
        if (not isinstance(self.id, str) or not re.fullmatch("[A-Za-z0-9_-]{1,64}", self.id)
                or self.kind not in ("rom", "sram")):
            raise ValueError("invalid bank id or kind")
        for f in fields(self):
            v = getattr(self, f.name)
            if f.type is int and (type(v) is not int or v <= 0):
                raise ValueError(f"{f.name} must be a positive integer")
        if self.word_bits not in (32, 64, 128) or self.capacity < MIN_BYTES[self.kind]:
            raise ValueError("supply a full target-sized x32/x64/x128 bank")
        if self.ports_per_group > self.banks_per_group:
            raise ValueError("group cannot expose more ports than single-port banks")
        dims = (self.width_nm, self.height_nm, self.halo_x_nm, self.halo_y_nm)
        if any(n % 5 for n in dims):
            raise ValueError("bank and halo dimensions must lie on the 5 nm grid")
        # Reject gross unit errors before iterating over implausibly many banks.
        # The 130 nm square is a permissive sanity floor, not a cell model.
        if min(self.width_nm, self.height_nm) < 130 or self.area_nm2 < self.capacity * 8 * 130**2:
            raise ValueError("check units: implausibly small bank for the declared capacity")
        _keys(self.evidence, EVIDENCE)
        if any(status not in ("reference", "speculative", "measured")
               for status in self.evidence.values()):
            raise ValueError("invalid evidence label")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("source is required")


def _receipt(path, entry):
    """Bind a measurement declaration to a specific bank and report digest."""
    digest = entry["receipt_sha256"]
    measured = {k for k, v in entry["evidence"].items() if v == "measured"}
    if not measured:
        if digest is not None:
            raise ValueError("unused measurement receipt")
        return
    if not _digest(digest):
        raise ValueError("measured fields require a SHA-256 receipt")
    data = (path.parent / "receipts" / (digest + ".json")).read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError("receipt hash mismatch")
    doc = json.loads(data, object_pairs_hook=_object)
    _keys(doc, {"process", "bank", "reports"})
    expected = {k: v for k, v in entry.items() if k != "receipt_sha256"}
    if doc["process"] != "sky130A" or json.dumps(doc["bank"], sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError("receipt does not describe this exact bank")
    _keys(doc["reports"], measured)
    for name, report in doc["reports"].items():
        _keys(report, {"sha256", "conditions"})
        if (not _digest(report["sha256"]) or not isinstance(report["conditions"], str)
                or not report["conditions"].strip()):
            raise ValueError(f"missing {name} report digest or measurement conditions")


def load(path=DEFAULT_TABLE):
    path = Path(path)
    raw = path.read_bytes()
    table = json.loads(raw, object_pairs_hook=_object)
    _keys(table, {"schema_version", "process", "banks"})
    if type(table["schema_version"]) is not int or table["schema_version"] != 1 or table["process"] != "sky130A":
        raise ValueError("expected a v1 sky130A table")
    if not isinstance(table["banks"], list):
        raise ValueError("banks must be a list")
    banks = {}
    for row in table["banks"]:
        _keys(row, Bank.__annotations__)
        bank = Bank(**row)
        _receipt(path, row)
        if bank.id in banks:
            raise ValueError("duplicate bank id")
        banks[bank.id] = bank
    if {b.kind for b in banks.values()} != set(MIN_BYTES):
        raise ValueError("table needs at least one ROM and one SRAM")
    return list(banks.values()), sha256(raw).hexdigest()
