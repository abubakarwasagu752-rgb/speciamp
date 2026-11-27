"""DBAASP ingestion with explicit experimental-condition capture.

The critical design constraint
------------------------------
This project predicts *pH-dependent* behaviour. That is only learnable if the
training data actually varies in pH. Most published MIC values are measured in
standardised broth (CAMHB / MHB / BHI) buffered near pH 7.2-7.4, so a naive
pull from any AMP database yields a corpus with almost no pH variance -- and a
model trained on it cannot learn pH dependence no matter how good the features
are. It would instead silently learn peptide identity.

So the first job of this module is not to build a dataset. It is to *measure
how much usable pH variation exists*, and to report that honestly before any
modelling decision is made. :func:`audit_ph_coverage` is the entry point for
that, and ``scripts/audit_data.py`` turns it into a report.

DBAASP is the right primary source because, unlike APD3 and DRAMP, it stores
per-measurement experimental conditions (medium, CFU, and in some records pH
and salt) rather than one summary activity per peptide.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# The v3/v4 public API is keyless and lives at /peptides, NOT /api/v1.
# The old path returns an HTML page, which surfaced as
# "Expecting value: line 1 column 1 (char 0)" when the client tried to parse
# it as JSON. Parameter names are dotted (sequence.value, not sequence) and
# pagination is limit/offset.
# Spec: https://dbaasp.org/v3/api-docs
DBAASP_BASE = "https://dbaasp.org"
DBAASP_PEPTIDES = f"{DBAASP_BASE}/peptides"
DBAASP_HEADERS = {"Accept": "application/json"}
DEFAULT_TIMEOUT = 60
DEFAULT_RETRIES = 4
DEFAULT_BACKOFF = 2.0
PAGE_SIZE = 200


# ---------------------------------------------------------------------------
# Unit handling
# ---------------------------------------------------------------------------
# DBAASP reports MIC in a mix of units. Converting everything to a single scale
# is a prerequisite for pooling records; doing it wrong is a classic silent
# error in AMP meta-analyses, so conversions are explicit and auditable.

MOLAR_UNITS = {
    "µm": 1e-6, "um": 1e-6, "μm": 1e-6, "micromol/l": 1e-6, "umol/l": 1e-6,
    "nm": 1e-9, "nmol/l": 1e-9,
    "mm": 1e-3, "mmol/l": 1e-3,
    "m": 1.0, "mol/l": 1.0,
}
MASS_UNITS = {
    "µg/ml": 1e-3, "ug/ml": 1e-3, "μg/ml": 1e-3, "mg/l": 1e-3,
    "mg/ml": 1.0, "g/l": 1.0,
    "ng/ml": 1e-6, "µg/l": 1e-6, "ug/l": 1e-6,
}
# Nisin is conventionally dosed in IU. 1 mg of pure nisin A = 40 000 IU
# (FAO/WHO JECFA specification for the purified preparation).
NISIN_IU_PER_MG = 40_000.0


def normalise_unit(unit: str | None) -> str:
    return (unit or "").strip().lower().replace(" ", "")


def to_molar(value: float, unit: str, mw: float | None) -> float | None:
    """Convert a concentration to mol/L. Returns None if conversion is unsafe.

    Mass-to-molar conversion needs a molecular weight; refusing to guess one is
    deliberate, because an invented MW propagates into every downstream model
    coefficient.
    """
    u = normalise_unit(unit)
    if u in MOLAR_UNITS:
        return value * MOLAR_UNITS[u]
    if u in MASS_UNITS:
        if not mw or mw <= 0:
            return None
        return value * MASS_UNITS[u] / mw  # (g/L) / (g/mol) = mol/L
    return None


def to_mg_per_L(value: float, unit: str, mw: float | None) -> float | None:
    """Convert a concentration to mg/L."""
    u = normalise_unit(unit)
    if u in MASS_UNITS:
        return value * MASS_UNITS[u] * 1000.0
    if u in MOLAR_UNITS:
        if not mw or mw <= 0:
            return None
        return value * MOLAR_UNITS[u] * mw * 1000.0
    if u in ("iu/ml", "iu/l", "au/ml"):
        return None  # handled separately; activity units are preparation-specific
    return None


def iu_per_ml_to_mg_per_L(value: float, iu_per_mg: float = NISIN_IU_PER_MG) -> float:
    """Convert nisin activity units to mg/L.

    1 IU/mL = 1000 IU/L; dividing by IU per mg gives mg/L.
    Only valid for nisin preparations with a stated specific activity.
    """
    return value * 1000.0 / iu_per_mg


# ---------------------------------------------------------------------------
# Parsing experimental conditions
# ---------------------------------------------------------------------------

_PH_PATTERNS = [
    re.compile(r"\bpH\s*[=:]?\s*(\d{1,2}(?:\.\d{1,2})?)", re.I),
    re.compile(r"\bpH\s*(\d{1,2}(?:\.\d{1,2})?)\s*[-–]\s*(\d{1,2}(?:\.\d{1,2})?)", re.I),
]

# Buffered media with well-known nominal pH. Used only when the record itself
# states no pH; the inferred flag is always carried alongside so that inferred
# values can be excluded from any pH-sensitive analysis.
MEDIUM_NOMINAL_PH: dict[str, float] = {
    "mueller hinton": 7.3, "mueller-hinton": 7.3, "mhb": 7.3, "camhb": 7.3,
    "cation-adjusted mueller hinton": 7.3,
    "brain heart infusion": 7.4, "bhi": 7.4,
    "tryptic soy": 7.3, "tsb": 7.3, "trypticase soy": 7.3,
    "luria": 7.0, "lb": 7.0, "luria-bertani": 7.0,
    "nutrient broth": 7.0,
    "pbs": 7.4, "phosphate buffered saline": 7.4,
    "mrs": 6.2,  # de Man-Rogosa-Sharpe, deliberately acidic for lactobacilli
    "sabouraud": 5.6,
    "rpmi": 7.0, "rpmi-1640": 7.0,
    "peptone water": 7.2,
}

SALT_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?)\s*(m?M|%)\s*(NaCl|KCl|sodium chloride)", re.I
)


def parse_ph(text: str | None) -> tuple[float | None, bool]:
    """Extract an explicit pH from free text.

    Returns ``(pH, is_range_midpoint)``. Returns ``(None, False)`` when the
    text states no pH -- which is the common case, and the whole reason the
    coverage audit exists.
    """
    if not text:
        return None, False
    rng = _PH_PATTERNS[1].search(text)
    if rng:
        lo, hi = float(rng.group(1)), float(rng.group(2))
        if 0 <= lo <= 14 and 0 <= hi <= 14:
            return (lo + hi) / 2.0, True
    m = _PH_PATTERNS[0].search(text)
    if m:
        v = float(m.group(1))
        if 0 <= v <= 14:
            return v, False
    return None, False


#: Keys that carry a human-readable name when DBAASP returns an object in
#: place of a string. Tried in order; if none is present, every scalar value
#: in the object is used.
_NAME_KEYS = ("name", "value", "label", "title", "text", "medium", "description")


def coerce_text(value: Any) -> str:
    """Flatten a DBAASP field to plain text, whatever shape it arrives in.

    The API returns some fields sometimes as a string and sometimes as an
    object, and the shape has changed over the life of this project: a cached
    response that once held ``"medium": "MHB"`` can hold
    ``"medium": {"id": 3, "name": "MHB"}``. Passing that dict on gave
    ``AttributeError: 'dict' object has no attribute 'lower'`` and killed the
    whole audit, and feeding it through ``str()`` was worse in a quieter way:
    the Python repr went into the free-text notes, so the pH parser was
    searching ``{'id': 3, 'name': 'MHB'}`` for a stated pH.

    Lists and nested objects are flattened too, since a record may carry
    several media or conditions.
    """
    if value is None or value == "" or value == [] or value == {}:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, bool):
        return ""
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, dict):
        for k in _NAME_KEYS:
            if k in value:
                text = coerce_text(value[k])
                if text:
                    return text
        parts = [coerce_text(v) for v in value.values()]
        return " ".join(p for p in parts if p)
    if isinstance(value, (list, tuple, set)):
        parts = [coerce_text(v) for v in value]
        return " ".join(p for p in parts if p)
    return str(value).strip()


def infer_ph_from_medium(medium: Any) -> float | None:
    """Nominal pH of a named standard medium, or None if unrecognised.

    Accepts whatever the API supplies, not only a string; see
    :func:`coerce_text`.
    """
    m = coerce_text(medium).lower()
    if not m:
        return None
    for key, ph in MEDIUM_NOMINAL_PH.items():
        if key in m:
            return ph
    return None


def parse_salt(text: str | None) -> float | None:
    """Extract NaCl concentration in mol/L from free text, if stated."""
    if not text:
        return None
    m = SALT_PATTERN.search(text)
    if not m:
        return None
    val, unit = float(m.group(1)), m.group(2).lower()
    if unit == "mm":
        return val * 1e-3
    if unit == "m":
        return val
    if unit == "%":
        return val * 10.0 / 58.44  # % w/v -> g/L -> mol/L
    return None


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------

@dataclass
class ActivityRecord:
    """One MIC-like measurement with its experimental context."""

    peptide_id: str
    peptide_name: str
    sequence: str
    target_species: str
    target_group: str  # gram+ / gram- / fungus / unknown
    value: float
    unit: str
    measure: str  # MIC, MBC, IC50, ...
    medium: str | None = None
    ph: float | None = None
    ph_source: str = "none"  # explicit | range_midpoint | medium_inferred | none
    nacl_M: float | None = None
    temperature_C: float | None = None
    cfu: str | None = None
    reference: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def has_explicit_ph(self) -> bool:
        return self.ph_source in ("explicit", "range_midpoint")


GRAM_POSITIVE_HINTS = (
    "staphylococcus", "listeria", "bacillus", "enterococcus", "streptococcus",
    "clostridium", "lactobacillus", "lactococcus", "micrococcus", "leuconostoc",
)
GRAM_NEGATIVE_HINTS = (
    "escherichia", "salmonella", "pseudomonas", "klebsiella", "acinetobacter",
    "campylobacter", "vibrio", "enterobacter", "cronobacter", "yersinia",
    "shigella", "proteus", "serratia",
)
FUNGAL_HINTS = ("candida", "saccharomyces", "aspergillus", "penicillium",
                "zygosaccharomyces", "rhodotorula", "fusarium", "botrytis")


def classify_target(species: str | None) -> str:
    s = (species or "").lower()
    if any(h in s for h in GRAM_POSITIVE_HINTS):
        return "gram_positive"
    if any(h in s for h in GRAM_NEGATIVE_HINTS):
        return "gram_negative"
    if any(h in s for h in FUNGAL_HINTS):
        return "fungus"
    return "unknown"


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------

class DBAASPClient:
    """Thin, cache-backed client for the DBAASP REST API.

    Caching is on by default and keyed by request URL. Cluster jobs are
    restartable and the API is rate-limited, so re-fetching on every run is
    both slow and rude.
    """

    def __init__(
        self,
        cache_dir: Path | str = "data/raw/dbaasp_cache",
        timeout: int = DEFAULT_TIMEOUT,
        retries: int = DEFAULT_RETRIES,
        backoff: float = DEFAULT_BACKOFF,
        use_cache: bool = True,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.retries = retries
        self.backoff = backoff
        self.use_cache = use_cache

    def _cache_path(self, key: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", key)[:180]
        return self.cache_dir / f"{safe}.json"

    def _request(self, url: str, params: dict[str, Any] | None = None) -> Any:
        """GET a URL as JSON, with caching and retry on transient failures."""
        import requests

        params = params or {}
        key = url.replace(DBAASP_BASE, "") + "_" + "_".join(
            f"{k}={v}" for k, v in sorted(params.items()))
        cache_file = self._cache_path(key)
        if self.use_cache and cache_file.exists():
            logger.debug("cache hit: %s", cache_file.name)
            return json.loads(cache_file.read_text())

        last_err: Exception | None = None
        for attempt in range(1, self.retries + 1):
            try:
                resp = requests.get(url, params=params, headers=DBAASP_HEADERS,
                                    timeout=self.timeout)
                if resp.status_code == 200:
                    try:
                        data = resp.json()
                    except ValueError as exc:
                        # Almost always means the endpoint returned HTML.
                        snippet = (resp.text or "")[:120].replace("\n", " ")
                        raise RuntimeError(
                            f"response was not JSON (got {resp.headers.get('content-type')}): "
                            f"{snippet!r}. Check the endpoint path."
                        ) from exc
                    if self.use_cache:
                        cache_file.write_text(json.dumps(data))
                    return data
                if resp.status_code == 404:
                    return None
                if resp.status_code in (429, 500, 502, 503, 504):
                    logger.warning("HTTP %s on %s (attempt %d/%d)",
                                   resp.status_code, url, attempt, self.retries)
                else:
                    resp.raise_for_status()
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                logger.warning("request failed: %s (attempt %d/%d)",
                               exc, attempt, self.retries)
            if attempt < self.retries:
                time.sleep(self.backoff * attempt)
        raise RuntimeError(
            f"DBAASP request failed after {self.retries} attempts: {url} ({last_err})"
        )

    def get_peptide(self, peptide_id: str | int) -> dict[str, Any] | None:
        """Full record for one peptide, including ``targetActivities``.

        The search listing does not carry activity data, so the per-peptide
        endpoint has to be hit for every candidate. Responses are cached, so a
        re-run or a resumed job costs nothing.
        """
        pid = "".join(ch for ch in str(peptide_id) if ch.isdigit())
        if not pid:
            return None
        data = self._request(f"{DBAASP_PEPTIDES}/{pid}")
        return data if isinstance(data, dict) else None

    def search(self, limit: int = 100, offset: int = 0,
               **filters: Any) -> list[dict[str, Any]]:
        """One page of the peptide search.

        ``filters`` take the API's dotted names, e.g.
        ``search(**{"targetGroup.value": "Gram+"})``.
        """
        params: dict[str, Any] = {"limit": limit, "offset": offset, **filters}
        payload = self._request(DBAASP_PEPTIDES, params)
        if payload is None:
            return []
        if isinstance(payload, dict):
            for key in ("data", "content", "results", "peptides"):
                if isinstance(payload.get(key), list):
                    return payload[key]
            return []
        return payload if isinstance(payload, list) else []

    def iter_peptides(self, limit: int | None = None,
                      with_activities: bool = True,
                      **query: Any) -> Iterator[dict[str, Any]]:
        """Page through peptides, optionally fetching full activity records.

        With ``with_activities`` the per-peptide endpoint is called for each
        hit, which is one request per peptide. That is slow on a first run and
        free afterwards thanks to the cache.
        """
        offset, seen = 0, 0
        while True:
            batch = self.search(limit=PAGE_SIZE, offset=offset, **query)
            if not batch:
                return
            for rec in batch:
                if with_activities and not rec.get("targetActivities"):
                    pid = _first(rec, "id", "peptideId", "dbaaspId")
                    if pid is not None:
                        try:
                            full = self.get_peptide(pid)
                            if full:
                                rec = {**rec, **full}
                        except Exception as exc:  # noqa: BLE001
                            logger.warning("detail fetch failed for %s: %s", pid, exc)
                yield rec
                seen += 1
                if limit and seen >= limit:
                    return
            if len(batch) < PAGE_SIZE:
                return
            offset += PAGE_SIZE


# ---------------------------------------------------------------------------
# Record extraction
# ---------------------------------------------------------------------------

def _first(d: dict[str, Any], *keys: str, default: Any = None) -> Any:
    """Fetch the first present key, tolerating DBAASP's schema drift."""
    for k in keys:
        if k in d and d[k] not in (None, "", []):
            return d[k]
    return default


def activity_medium(act: dict[str, Any]) -> str | None:
    """The medium of one activity record, flattened to text."""
    return coerce_text(
        _first(act, "medium", "mediumName", "experimentalCondition")) or None


def activity_notes(act: dict[str, Any]) -> str:
    """The free text of one activity record that a pH may be stated in.

    Exposed rather than inlined because the pH provenance audit has to show
    the EXACT text that parse_ph matched against. Rebuilding that string
    separately would let the two drift, and then the audit would be checking
    something other than what the parser saw.
    """
    return " ".join(
        x for x in [
            activity_medium(act) or "",
            coerce_text(_first(act, "note", "notes", "comment", default="")),
            coerce_text(_first(act, "experimentalCondition", default="")),
        ] if x
    )


def extract_activities(peptide: dict[str, Any]) -> list[ActivityRecord]:
    """Flatten one DBAASP peptide record into per-measurement rows."""
    pid = str(_first(peptide, "id", "peptideId", "dbaaspId", default=""))
    name = str(_first(peptide, "name", "peptideName", default="")) or f"DBAASP:{pid}"
    seq = str(_first(peptide, "sequence", "seq", default="")).upper().strip()

    activities = _first(peptide, "targetActivities", "activities",
                        "targetActivity", default=[]) or []
    out: list[ActivityRecord] = []

    for act in activities:
        if not isinstance(act, dict):
            continue
        value_raw = _first(act, "concentration", "value", "activityValue")
        if value_raw in (None, ""):
            continue
        # DBAASP stores things like ">128", "12.5-25", "4"
        value = _parse_numeric(str(value_raw))
        if value is None:
            continue

        # Flatten rather than str(): see coerce_text. A dict arriving here
        # used to crash infer_ph_from_medium outright and, before that,
        # pollute the notes with a Python repr that the pH parser then scanned.
        medium = activity_medium(act)
        notes = activity_notes(act)
        ph, is_range = parse_ph(notes)
        if ph is not None:
            ph_source = "range_midpoint" if is_range else "explicit"
        else:
            inferred = infer_ph_from_medium(medium)
            ph, ph_source = (inferred, "medium_inferred") if inferred else (None, "none")

        species = str(_first(act, "targetSpecies", "species", "targetName", default=""))
        out.append(ActivityRecord(
            peptide_id=pid,
            peptide_name=name,
            sequence=seq,
            target_species=species,
            target_group=classify_target(species),
            value=value,
            unit=str(_first(act, "unit", "concentrationUnit", default="")),
            measure=str(_first(act, "activityMeasureGroup", "activityMeasure",
                               "measure", default="MIC")),
            medium=medium,
            ph=ph,
            ph_source=ph_source,
            nacl_M=parse_salt(notes),
            cfu=_first(act, "cfu", "inoculum"),
            reference=str(_first(act, "referenceId", "reference", default="")),
            raw=act,
        ))
    return out


def _parse_numeric(s: str) -> float | None:
    """Parse DBAASP's loose numeric strings: '4', '>128', '12.5-25', '<0.5'.

    Ranges collapse to their geometric mean, which is the right centre for a
    two-fold dilution series. Censored values ('>128') are returned as the
    bound; callers must handle censoring explicitly -- see
    ``is_censored`` in the assembly step.
    """
    s = s.strip().replace(",", ".")
    rng = re.match(r"^\s*(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)\s*$", s)
    if rng:
        lo, hi = float(rng.group(1)), float(rng.group(2))
        if lo > 0 and hi > 0:
            return float((lo * hi) ** 0.5)
        return (lo + hi) / 2.0
    m = re.search(r"(\d+(?:\.\d+)?)", s)
    return float(m.group(1)) if m else None


def is_censored(raw_value: str) -> str:
    """Classify a raw concentration string as left/right censored or exact."""
    s = str(raw_value).strip()
    if s.startswith(">") or s.startswith("≥"):
        return "right"
    if s.startswith("<") or s.startswith("≤"):
        return "left"
    return "exact"


# ---------------------------------------------------------------------------
# The coverage audit -- run this before committing to a modelling strategy
# ---------------------------------------------------------------------------

@dataclass
class CoverageReport:
    """How much usable pH/salt variation a corpus actually contains."""

    n_records: int
    n_peptides: int
    n_with_explicit_ph: int
    n_with_inferred_ph: int
    n_without_any_ph: int
    ph_values: list[float]
    n_with_salt: int
    unit_counts: dict[str, int]
    measure_counts: dict[str, int]
    target_group_counts: dict[str, int]
    n_peptides_with_multiple_ph: int
    ph_iqr: tuple[float, float] | None
    verdict: str
    # Counted with medium-inferred pH included. Reported alongside the
    # explicit-only figures above because the gap between the two is itself
    # the finding: it measures how much apparent pH coverage is an artefact of
    # attaching a nominal pH to a medium name.
    n_peptides_with_multiple_ph_incl_inferred: int = 0
    ph_iqr_incl_inferred: tuple[float, float] | None = None
    #: Strictest tier: pH stated as a discrete value actually tested, with
    #: tolerance-range midpoints excluded. This is what the verdict uses.
    n_peptides_with_multiple_ph_discrete: int = 0
    n_records_discrete_ph: int = 0
    n_records_range_ph: int = 0
    ph_iqr_discrete: tuple[float, float] | None = None
    ph_iqr_incl_range: tuple[float, float] | None = None

    def summary(self) -> str:
        lines = [
            "DBAASP pH-coverage audit",
            "=" * 60,
            f"records                     {self.n_records}",
            f"unique peptides             {self.n_peptides}",
            f"explicit pH stated          {self.n_with_explicit_ph} "
            f"({100 * self.n_with_explicit_ph / max(self.n_records, 1):.1f}%)",
            f"  of which discrete         {self.n_records_discrete_ph}"
            "   (a pH actually tested)",
            f"  of which range midpoints  {self.n_records_range_ph}"
            "   (a tolerance range, not a measurement)",
            f"pH inferred from medium     {self.n_with_inferred_ph}",
            f"no pH information           {self.n_without_any_ph}",
            f"NaCl stated                 {self.n_with_salt}",
            f"peptides measured at >1 pH  {self.n_peptides_with_multiple_ph_discrete}"
            "   (discrete pH only; drives the verdict)",
            f"  same, counting ranges     {self.n_peptides_with_multiple_ph}",
            f"  same, counting inferred   {self.n_peptides_with_multiple_ph_incl_inferred}",
        ]
        if self.ph_iqr:
            lines.append(f"pH interquartile range      "
                         f"{self.ph_iqr[0]:.2f} - {self.ph_iqr[1]:.2f}")
        lines += ["", "VERDICT", "-" * 60, self.verdict]
        return "\n".join(lines)


def audit_ph_coverage(records: Iterable[ActivityRecord]) -> CoverageReport:
    """Measure how much pH signal a corpus contains, and say what it implies.

    The verdict is deliberately blunt. If within-peptide pH variation is
    absent, a supervised model cannot learn pH dependence from this corpus,
    and the project must pivot to a physics-informed formulation validated
    against the sparse pH-resolved literature instead of pretending otherwise.
    """
    import statistics

    recs = list(records)
    n = len(recs)
    peptides = {r.sequence or r.peptide_id for r in recs}

    explicit = [r for r in recs if r.has_explicit_ph]
    inferred = [r for r in recs if r.ph_source == "medium_inferred"]
    none_ph = [r for r in recs if r.ph_source == "none"]

    # Within-peptide pH variation must be counted from EXPLICIT pH only.
    #
    # A medium-inferred pH is one nominal number attached to a medium name, so
    # a peptide tested in two different media appears to vary in pH when in
    # fact nobody measured it. Counting those inflates both the number of
    # multi-pH peptides and the interquartile spread, and the verdict
    # thresholds below then fire on the inflated values -- which is how this
    # corpus could look usable when it is not. The earlier version of this
    # function did exactly that, and a standalone reaudit script existed to
    # work around it; that logic now lives here.
    def _multi(rows: list[ActivityRecord]) -> int:
        seen: dict[str, set[float]] = {}
        for r in rows:
            if r.ph is not None:
                seen.setdefault(r.sequence or r.peptide_id, set()).add(round(r.ph, 1))
        return sum(1 for v in seen.values() if len(v) > 1)

    # THREE tiers, because "explicit" conflates two different statements.
    #
    #   discrete   "MHB also at pH 6 and pH 8"   a condition actually tested
    #   range      "YPG within pH 5-8"           a tolerance range; the
    #                                            midpoint is nobody's
    #                                            measurement
    #
    # A peptide carrying several range descriptors with different midpoints
    # looks like it varies in pH while nothing was ever measured at more than
    # one. Only the discrete tier can support a claim that the corpus has a
    # pH axis, so that is what the verdict uses.
    discrete = [r for r in recs if r.ph_source == "explicit"]
    multi_discrete = _multi(discrete)
    multi = _multi(explicit)
    multi_incl_inferred = _multi(recs)

    # Likewise the spread: explicit values only drive the verdict.
    ph_values = sorted(r.ph for r in discrete if r.ph is not None)
    ph_values_incl_range = sorted(r.ph for r in explicit if r.ph is not None)
    ph_values_incl_inferred = sorted(r.ph for r in recs if r.ph is not None)

    def _iqr(vals: list[float]) -> tuple[float, float] | None:
        if len(vals) < 4:
            return None
        q = statistics.quantiles(vals, n=4)
        return (q[0], q[2])

    iqr = _iqr(ph_values)
    iqr_incl_range = _iqr(ph_values_incl_range)
    iqr_incl_inferred = _iqr(ph_values_incl_inferred)

    def _counts(attr: str) -> dict[str, int]:
        c: dict[str, int] = {}
        for r in recs:
            k = str(getattr(r, attr) or "unknown").lower()
            c[k] = c.get(k, 0) + 1
        return dict(sorted(c.items(), key=lambda kv: -kv[1]))

    spread = (iqr[1] - iqr[0]) if iqr else 0.0

    if n == 0:
        verdict = "No records retrieved. Check the API query before proceeding."
    elif multi_discrete >= 30 and spread >= 0.8:
        verdict = (
            f"USABLE. {multi_discrete} peptides have measurements at more than one "
            f"DISCRETE stated pH ({multi} if tolerance-range midpoints are counted too) and the "
            f"interquartile pH spread is {spread:.2f} units. A supervised model can "
            "learn genuine pH dependence from this corpus. Proceed with the hybrid "
            "speciation+ML design as planned, using peptide-level grouped splits."
        )
    elif multi_discrete >= 10 or spread >= 0.5:
        verdict = (
            f"MARGINAL. Only {multi_discrete} peptides vary in discrete stated pH "
            f"({multi} counting tolerance-range midpoints) and the interquartile spread "
            f"is {spread:.2f} units. There is some signal but not enough to fit pH "
            "dependence freely. Recommended: constrain the pH response to the "
            "mechanistic speciation/charge terms (physics-informed, few free "
            "parameters) and let ML handle only the residual, then validate against "
            "the pH-resolved checkerboard literature."
        )
    else:
        verdict = (
            f"INSUFFICIENT. Only {multi_discrete} peptides have more than one discrete "
            f"stated pH ({multi} counting tolerance-range midpoints) and the "
            f"interquartile spread is {spread:.2f} units, i.e. essentially all data "
            "sit at standard broth pH. A supervised model CANNOT learn pH dependence "
            "from this corpus; it would learn peptide identity and report a "
            "misleadingly good cross-validation score. Pivot required: treat the "
            "speciation/charge model as a mechanistic PREDICTION to be validated "
            "against manually curated pH-resolved data, and use ML only for the "
            "pH-independent baseline potency. This finding is itself a reportable "
            "result about the state of AMP databases."
        )

    return CoverageReport(
        n_records=n,
        n_peptides=len(peptides),
        n_with_explicit_ph=len(explicit),
        n_with_inferred_ph=len(inferred),
        n_without_any_ph=len(none_ph),
        ph_values=ph_values,
        n_with_salt=sum(1 for r in recs if r.nacl_M is not None),
        unit_counts=_counts("unit"),
        measure_counts=_counts("measure"),
        target_group_counts=_counts("target_group"),
        n_peptides_with_multiple_ph=multi,
        ph_iqr=iqr,
        verdict=verdict,
        n_peptides_with_multiple_ph_incl_inferred=multi_incl_inferred,
        ph_iqr_incl_inferred=iqr_incl_inferred,
        n_peptides_with_multiple_ph_discrete=multi_discrete,
        n_records_discrete_ph=len(discrete),
        n_records_range_ph=len(explicit) - len(discrete),
        ph_iqr_discrete=iqr,
        ph_iqr_incl_range=iqr_incl_range,
    )
