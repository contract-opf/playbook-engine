"""Config loader — per-agreement-type configuration.

Config schema (YAML):
  agreement_type:
    id: educational-affiliation       # slug pattern ^[a-z0-9-]+$; self-assigned,
                                       # optionally namespaced (e.g. "fixturecorp-eiaa")
                                       # — see docs/OPF-SPEC.md §3.1
    name: "Educational Affiliation Agreement"
    description: "..."               # optional
    aliases: ["eiaa"]                 # optional; other names/keys this same
                                       # agreement type is known by elsewhere
                                       # (e.g. a consuming app's own dial key)
  baseline:
    template: ./template/file.rtf    # path relative to config file, or null
    prior_templates:                 # optional; every OLDER version of our form
                                      # the user could find (OPF 0.6 intake). A
                                      # missing or empty list means "none
                                      # supplied" and is valid -- the engine
                                      # then reconstructs former wording from
                                      # the corpus.
      - path: ./template/form-2019.docx   # relative to this config file; must exist
        label: "2019 form"                # required, unique across the list
        in_use_from: 2019                 # optional; ISO date, "YYYY-MM" or a year
        in_use_until: 2021-06             # optional; must not precede in_use_from
  taxonomy: ./spec/taxonomy/file.yaml
    # or: builtin:file.yaml          # resolves against the engine's own
    #                                  bundled spec/taxonomy/ dir (see
    #                                  ``_BUILTIN_TAXONOMY_DIR`` below),
    #                                  regardless of where this config file
    #                                  lives — use this instead of a
    #                                  repo-relative ``../../spec/...`` path
    #                                  so the config stays valid after being
    #                                  copied next to a corpus (issue #130).
  perspective:                       # optional; whose "us" this playbook is
                                      # reviewed as (issue #165) — an
                                      # open-standard OPF instance must say
                                      # who "us" is (spec/playbook.schema-0.6.json
                                      # perspective). Omit entirely and
                                      # ``party`` defaults from
                                      # provenance.our_party_aliases[0] below;
                                      # ``counterparty_type`` has no default
                                      # (never fabricated) and stays unset
                                      # until you supply it. Both fields must
                                      # be present for the projected playbook
                                      # to actually carry a ``perspective``
                                      # block — a party-only default is
                                      # config-level only, since the schema
                                      # requires the whole object or nothing.
    party: "FixtureCorp"
    counterparty_type: "Educational Institution"
  provenance:
    our_party_aliases: ["FixtureCorp", "FixtureCorp Holdings, LLC"]
    our_authors: ["Jane Smith", "J. Smith", "jsmith@fixturecorp.example"]
      # Optional; people-namespace counterpart to our_party_aliases (issue #119)
      # — personal names, initials, and/or email addresses, matched against
      # DOCX tracked-change (w:ins/w:del) author metadata by
      # observation_builder.party_side_for_author. our_party_aliases holds
      # entity/org names, which are a different namespace from a Word
      # author string and were never going to match it by containment; an
      # author matching NEITHER list maps to "unknown", never guessed as
      # "counterparty". Defaults to an empty list when omitted.
    known_entities: ["State University"]
      # Known counterparty entity names to pseudonymize at ingest (issue #153)
      # — human-curated from the corpus manifest/folder names, same workflow
      # our_party_aliases already uses. Every occurrence in stored clause
      # text/summaries/document_ids/citations is deterministically replaced
      # with a stable alias (playbook_engine.entity_registry) before the
      # observation store is written, so playbook.opf.json never carries a
      # raw name. Defaults to an empty list (no pseudonymization) when omitted.
  segmentation:                      # optional; omit entirely to keep today's
                                      # deterministic-only behavior unchanged
    llm: true                        # opt in to LLM-first segmentation; default false
    batch: true                      # use segment_documents_batch (Message Batches)
    cache: true                      # cache LLM segmentation verdicts AND extracted
                                      # blocks/clause trees on disk (issue #132)
    normalize_trail: false           # opt in to LLM-based cross-version trail normalization
    model: claude-opus-4-8           # optional; model id override (issue #131). Defaults to
                                      # llm_segmenter.DEFAULT_MODEL — data, not a code change,
                                      # so switching models (e.g. to a Bedrock-hosted model id)
                                      # never requires editing the engine itself.
  classification:                    # optional; all keys optional — omit entirely to
                                      # keep today's clause_classifier.py constants
                                      # (issue #168 — "type knowledge lives in config")
    ambiguity_threshold: 0.70         # below this Jaccard similarity a clause heading
                                      # gives the classification judge no hint (a
                                      # clause with body text is still judged; a bare
                                      # heading stays unclassified). Defaults to
                                      # clause_classifier.AMBIGUITY_THRESHOLD (0.70).
    auto_classify_threshold: 0.85     # at or above this Jaccard similarity a clause
                                      # heading is auto-classified without the judge.
                                      # Defaults to clause_classifier.AUTO_CLASSIFY_THRESHOLD
                                      # (0.85). Must satisfy
                                      # 0 < ambiguity_threshold <= auto_classify_threshold <= 1.
  extraction:                        # optional; omit entirely to keep today's
                                      # shutil.which-based auto-detection unchanged
                                      # (issue #80 — "a corpus cannot say 'I require
                                      # docling'")
    extractor: docling                # docling | legacy | auto (default "auto").
                                      # "docling" fails loudly (ConfigError/
                                      # ExtractionError), before any file is
                                      # touched, if the docling binary is not on
                                      # PATH — no silent downgrade to the legacy
                                      # adapters (no OCR, no heading detection).
                                      # "legacy" forces the legacy per-format
                                      # adapters even when docling IS installed
                                      # (deterministic, container-free runs).
                                      # Only meaningful when segmentation.llm is
                                      # on — the deterministic ingest path never
                                      # calls the docling/legacy extractor.
    max_fallback: null                # optional non-negative integer, or null
                                      # (default) for unbounded. The max number
                                      # of per-file extraction degradations
                                      # (version_ingest[].reason in
                                      # "env-missing"/"backend-error"/
                                      # "ocr-recovered" — never
                                      # "declared", a deliberate choice, not a
                                      # degradation) a run tolerates before
                                      # mine_corpus raises PipelineError naming
                                      # the offending (document_id, version,
                                      # reason) tuples (issue #81).
"""

from __future__ import annotations

import calendar
import difflib
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import yaml

from playbook_engine.clause_classifier import AMBIGUITY_THRESHOLD, AUTO_CLASSIFY_THRESHOLD
from playbook_engine.llm_segmenter import DEFAULT_MODEL

# Bundled taxonomies shipped with the engine itself (as opposed to a
# corpus-specific taxonomy authored by a user). Resolved relative to the
# *package's* own location — same pattern as ``validator.py``'s
# ``_SCHEMA_PATH`` — so it is independent of the config file's location or
# the process's current working directory.
_BUILTIN_TAXONOMY_DIR = Path(__file__).resolve().parent.parent / "spec" / "taxonomy"

# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class AgreementType:
    id: str
    name: str
    description: str = ""
    aliases: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class PriorTemplate:
    """One older version of our own standard form (``baseline.prior_templates``).

    ``in_use_from`` / ``in_use_until`` are normalized to the precision the
    user gave -- ``"YYYY"``, ``"YYYY-MM"`` or ``"YYYY-MM-DD"`` -- or ``None``
    when omitted. Use :func:`period_start` / :func:`period_end` to compare them.
    """

    path: Path  # absolute
    label: str
    in_use_from: str | None = None
    in_use_until: str | None = None


@dataclass
class BaselineConfig:
    has_canonical_template: bool
    template_path: Path | None  # absolute; None when has_canonical_template is False
    # Older versions of our form, in config order. Empty means "none supplied".
    prior_templates: list[PriorTemplate] = field(default_factory=list)


@dataclass
class PerspectiveConfig:
    """Issue #165: whose "us" this playbook is reviewed as.

    ``party`` defaults from ``provenance.our_party_aliases[0]`` when the
    config's ``perspective:`` block (or the block itself) omits it —
    ``None`` only when neither is supplied. ``counterparty_type`` has no
    derivable default (never fabricated) and stays ``None`` until a config
    sets it explicitly.

    A ``PerspectiveConfig`` with only ``party`` set is a valid, useful
    config-level value (e.g. for future callers), but is NOT enough on its
    own to populate the assembled playbook's top-level ``perspective`` key:
    ``spec/playbook.schema-0.6.json`` requires ``party`` AND
    ``counterparty_type`` together or neither — see
    ``pipeline.project_playbook``.
    """

    party: str | None = None
    counterparty_type: str | None = None


@dataclass
class ProvenanceConfig:
    our_party_aliases: list[str] = field(default_factory=list)
    # Issue #119: people-namespace counterpart to our_party_aliases —
    # personal names/initials/emails, matched against DOCX tracked-change
    # author metadata separately from the entity/org names above (see
    # observation_builder.party_side_for_author).
    our_authors: list[str] = field(default_factory=list)
    known_entities: list[str] = field(default_factory=list)


@dataclass
class SegmentationConfig:
    """Opt-in LLM-first segmentation settings for ``playbook mine``.

    The boolean fields default to ``False`` so a config file with no
    ``segmentation:`` section (every existing fixture) preserves today's
    deterministic-only behavior exactly. ``model`` defaults to
    :data:`~playbook_engine.llm_segmenter.DEFAULT_MODEL` so an existing
    ``segmentation:`` block with no ``model:`` key keeps calling the same
    model it always has (issue #131 — this field makes the model *data*,
    letting a corpus override it, e.g. to a Bedrock-hosted model id, without
    an engine code change).
    """

    llm: bool = False
    batch: bool = False
    cache: bool = False
    normalize_trail: bool = False
    model: str = DEFAULT_MODEL
    # Agent-as-segmenter (issue #191): the AGENT segments key-free via the
    # `segment`/`segment-apply` store-backed loop instead of a live LLM call.
    # Implies llm-first + cache; no ANTHROPIC_API_KEY is used. Defaults False
    # so existing configs are unchanged.
    agent: bool = False


@dataclass
class ClassificationConfig:
    """Producer-configurable clause-classifier confidence bands (issue #168).

    Both fields default to ``clause_classifier.py``'s module constants, so a config with no
    ``classification:`` block (every existing fixture) preserves today's
    classification banding exactly.
    """

    ambiguity_threshold: float = AMBIGUITY_THRESHOLD
    auto_classify_threshold: float = AUTO_CLASSIFY_THRESHOLD


@dataclass
class ExtractionConfig:
    """Config-declarable extractor environment (issue #80).

    Mirrors the ``segmentation``/``classification`` defaulting pattern: both
    fields default so a config with no ``extraction:`` section (every
    existing fixture) is byte-for-byte unchanged in behavior — ``extractor``
    stays ``"auto"`` (today's ``shutil.which``-based preference between
    docling and the legacy adapters), and ``max_fallback`` stays unbounded
    (``None``).

    Only meaningful when ``segmentation.llm`` is on: the deterministic
    ingest path (``docx_ingester``/``pdf_ingester``/``rtf_ingester``) never
    calls :func:`~playbook_engine.extraction.extract_blocks`, so a declared
    extractor has nothing to govern there.
    """

    extractor: str = "auto"  # "docling" | "legacy" | "auto"
    # None means unbounded (today's behavior — no cap on per-file
    # docling->legacy fallbacks). Otherwise, the max number of env-missing/
    # backend-error/ocr-recovered extraction degradations (never "declared" — a
    # deliberate config choice, not a degradation) a run tolerates before
    # pipeline.mine_corpus raises PipelineError naming the offending
    # (document_id, version, reason) tuples (issue #81; see
    # extraction.ExtractorLabel.reason).
    max_fallback: int | None = None


@dataclass
class EngineConfig:
    agreement_type: AgreementType
    baseline: BaselineConfig
    taxonomy_path: Path  # absolute
    provenance: ProvenanceConfig
    perspective: PerspectiveConfig
    segmentation: SegmentationConfig
    classification: ClassificationConfig
    extraction: ExtractionConfig
    config_path: Path  # absolute path to the config file itself


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


class _NoDateLoader(yaml.SafeLoader):
    """``SafeLoader`` that leaves unquoted dates as plain strings.

    The stock loader turns ``2021-06-15`` into a ``date`` and raises a bare
    ``ValueError`` (not ``YAMLError``) on an impossible one such as
    ``2021-06-31``, which would crash the load without naming the entry.
    Dates arrive as strings instead, so :func:`normalize_in_use_date` can
    validate them and name the offending ``prior_templates[i]`` field.
    """


_NoDateLoader.yaml_implicit_resolvers = {
    ch: [(tag, rx) for tag, rx in resolvers if tag != "tag:yaml.org,2002:timestamp"]
    for ch, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}


def load_config_yaml(text: str) -> Any:
    """Parse config YAML with :class:`_NoDateLoader` (dates stay strings)."""
    return yaml.load(text, Loader=_NoDateLoader)  # noqa: S506 - SafeLoader subclass


class ConfigError(ValueError):
    """Friendly configuration error."""


def _require(mapping: dict[str, Any], key: str, context: str) -> Any:
    if key not in mapping:
        raise ConfigError(f"{context}: required field '{key}' is missing")
    return mapping[key]


# ---------------------------------------------------------------------------
# Known-key sets, for strict unknown-key rejection (issue #53).
#
# load_config validates the keys it KNOWS strictly, but before this fix never
# rejected (or warned about) keys it doesn't know — a typo'd or renamed key
# (e.g. top-level ``provenence`` for ``provenance``, or
# ``segmentation.llm-first`` for ``segmentation.llm``) silently fell back to
# that field's default with no warning. For security-relevant defaults like
# ``provenance.known_entities`` (pseudonymization) or ``segmentation.llm``,
# that silent fallback is dangerous: real counterparty names can flow into
# stored artifacts while the user believes pseudonymization is on.
#
# Exported (not underscore-prefixed) so corpus_linter._lint_config can mirror
# the SAME check with the SAME known-key sets, the same way it already reuses
# resolve_taxonomy_path() for the ``builtin:`` scheme (issue #182) — a single
# source of truth instead of two lists that can drift apart.
# ---------------------------------------------------------------------------

TOP_LEVEL_KEYS = frozenset(
    {
        "agreement_type",
        "baseline",
        "taxonomy",
        "provenance",
        "perspective",
        "segmentation",
        "classification",
        "extraction",
    }
)
AGREEMENT_TYPE_KEYS = frozenset({"id", "name", "description", "aliases"})
BASELINE_KEYS = frozenset({"template", "prior_templates"})
PRIOR_TEMPLATE_KEYS = frozenset({"path", "label", "in_use_from", "in_use_until"})
PROVENANCE_KEYS = frozenset({"our_party_aliases", "our_authors", "known_entities"})
PERSPECTIVE_KEYS = frozenset({"party", "counterparty_type"})
SEGMENTATION_KEYS = frozenset({"llm", "batch", "cache", "normalize_trail", "model", "agent"})
CLASSIFICATION_KEYS = frozenset({"ambiguity_threshold", "auto_classify_threshold"})
EXTRACTION_KEYS = frozenset({"extractor", "max_fallback"})
# Valid values for extraction.extractor — duplicated (not imported) from
# extraction._VALID_EXTRACTORS to avoid a config.py <-> extraction.py import
# cycle (extraction.py imports agent_judge, which imports config.py for
# AgreementType); mirrors this module's existing SEGMENTATION_KEYS/
# CLASSIFICATION_KEYS convention of owning its own validation vocabulary as
# plain literals rather than importing it from the module it describes.
_VALID_EXTRACTORS = frozenset({"docling", "legacy", "auto"})


def unknown_key_message(
    mapping: dict[str, Any], known: frozenset[str], context: str = ""
) -> str | None:
    """Return an error message if *mapping* has a key outside *known*, else None.

    Reports the first unknown key (sorted, for determinism) and — via
    ``difflib.get_close_matches`` — a "did you mean" suggestion when one of
    the known keys is a close match (catches typos like ``provenence`` /
    ``provenance``). *context* prefixes both the bad key and the suggestion
    (e.g. ``"segmentation"`` -> ``segmentation.lm`` / ``segmentation.llm``);
    pass ``""`` for the top-level mapping.

    Pure (never raises) so both ``load_config`` (fail-closed: raises
    :class:`ConfigError`) and ``corpus_linter._lint_config`` (reports a lint
    error but keeps scanning) can share one implementation.
    """
    unknown = sorted(set(mapping) - known)
    if not unknown:
        return None
    bad_key = unknown[0]
    qualified = f"{context}.{bad_key}" if context else bad_key
    suggestions = difflib.get_close_matches(bad_key, sorted(known), n=1)
    if suggestions:
        suggested = f"{context}.{suggestions[0]}" if context else suggestions[0]
        return f"unknown config key(s): {qualified} — did you mean {suggested}?"
    return f"unknown config key(s): {qualified}"


def _check_unknown_keys(mapping: dict[str, Any], known: frozenset[str], context: str = "") -> None:
    """Raise :class:`ConfigError` if *mapping* has a key outside *known*."""
    msg = unknown_key_message(mapping, known, context)
    if msg is not None:
        raise ConfigError(msg)


# ---------------------------------------------------------------------------
# baseline.prior_templates
# ---------------------------------------------------------------------------

_MIN_YEAR, _MAX_YEAR = 1900, 2100
_YEAR_RE = re.compile(r"^\d{4}$")
_MONTH_RE = re.compile(r"^(\d{4})-(\d{2})$")
_DAY_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")


def normalize_in_use_date(value: Any, context: str) -> str | None:
    """Normalize one ``in_use_from`` / ``in_use_until`` value, or raise :class:`ConfigError`.

    Accepts an ISO date (``2021-06-15``), a month (``2021-06``) or a year
    (``2021``), as a string, a YAML-parsed ``date`` or an int year. Returns
    the value at the precision given (``"YYYY"``, ``"YYYY-MM"``,
    ``"YYYY-MM-DD"``); ``None`` stays ``None``.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise ConfigError(f"{context} must be an ISO date, a YYYY-MM month or a year")
    if isinstance(value, datetime):
        value = value.date()
    if isinstance(value, date):
        text = value.isoformat()
    elif isinstance(value, int):
        text = f"{value:04d}"
    elif isinstance(value, str):
        text = value.strip()
    else:
        raise ConfigError(f"{context} must be an ISO date, a YYYY-MM month or a year")
    try:
        if _YEAR_RE.match(text):
            year = int(text)
        elif m := _MONTH_RE.match(text):
            year = int(m.group(1))
            date(year, int(m.group(2)), 1)
        elif m := _DAY_RE.match(text):
            year = int(m.group(1))
            date(year, int(m.group(2)), int(m.group(3)))
        else:
            raise ValueError(text)
    except ValueError as exc:
        raise ConfigError(
            f"{context} {value!r} is not a valid ISO date, YYYY-MM month or year"
        ) from exc
    if not _MIN_YEAR <= year <= _MAX_YEAR:
        raise ConfigError(f"{context} {value!r}: year must be between {_MIN_YEAR} and {_MAX_YEAR}")
    return text


def period_start(value: str) -> date:
    """First day covered by a normalized ``YYYY`` / ``YYYY-MM`` / ``YYYY-MM-DD`` value."""
    parts = [int(p) for p in value.split("-")]
    return date(parts[0], parts[1] if len(parts) > 1 else 1, parts[2] if len(parts) > 2 else 1)


def period_end(value: str) -> date:
    """Last day covered by a normalized ``YYYY`` / ``YYYY-MM`` / ``YYYY-MM-DD`` value."""
    parts = [int(p) for p in value.split("-")]
    if len(parts) == 1:
        return date(parts[0], 12, 31)
    if len(parts) == 2:
        return date(parts[0], parts[1], calendar.monthrange(parts[0], parts[1])[1])
    return date(parts[0], parts[1], parts[2])


def parse_prior_templates(
    raw_list: Any, base_dir: Path, current_template: Path | None
) -> list[PriorTemplate]:
    """Validate ``baseline.prior_templates`` and resolve it to :class:`PriorTemplate` values.

    ``None`` or an empty list is valid ("none supplied"). Each entry needs an
    existing ``path`` (relative to the config file) and a unique ``label``;
    dates are optional but must parse and must not run backwards. A file may
    appear only once, and may not be the current template.
    """
    if raw_list is None:
        return []
    if not isinstance(raw_list, list):
        raise ConfigError("baseline.prior_templates must be a list (or omitted)")
    priors: list[PriorTemplate] = []
    labels: dict[str, int] = {}
    paths: dict[Path, int] = {}
    for i, entry in enumerate(raw_list):
        ctx = f"baseline.prior_templates[{i}]"
        if not isinstance(entry, dict):
            raise ConfigError(f"{ctx} must be a mapping with path and label")
        _check_unknown_keys(entry, PRIOR_TEMPLATE_KEYS, ctx)
        path_val = _require(entry, "path", ctx)
        label_val = _require(entry, "label", ctx)
        if not isinstance(path_val, str) or not path_val.strip():
            raise ConfigError(f"{ctx}.path must be a non-empty path string")
        if not isinstance(label_val, str) or not label_val.strip():
            raise ConfigError(f"{ctx}.label must be a non-empty string")
        label = label_val.strip()
        resolved = (base_dir / path_val).resolve()
        if not resolved.is_file():
            raise ConfigError(f"{ctx}.path not found (or is not a file): {resolved}")
        key = label.casefold()
        if key in labels:
            raise ConfigError(
                f"{ctx}.label {label!r} duplicates baseline.prior_templates[{labels[key]}]; "
                "labels must be unique"
            )
        if resolved in paths:
            raise ConfigError(
                f"{ctx}.path is the same file as baseline.prior_templates[{paths[resolved]}]"
            )
        if current_template is not None and resolved == current_template:
            raise ConfigError(f"{ctx}.path is the current baseline.template, not an older version")
        frm = normalize_in_use_date(entry.get("in_use_from"), f"{ctx}.in_use_from")
        until = normalize_in_use_date(entry.get("in_use_until"), f"{ctx}.in_use_until")
        if frm is not None and until is not None and period_start(frm) > period_end(until):
            raise ConfigError(
                f"{ctx}: in_use_from {frm} is after in_use_until {until}; "
                "the date range runs backwards"
            )
        labels[key] = i
        paths[resolved] = i
        priors.append(
            PriorTemplate(path=resolved, label=label, in_use_from=frm, in_use_until=until)
        )
    return priors


_BUILTIN_SCHEME = "builtin:"


def _resolve_taxonomy_path(tax_val: str, base_dir: Path) -> Path:
    """Resolve ``config.taxonomy`` to an absolute path.

    Two forms are accepted:

    - ``builtin:<name>`` — resolved against the engine's own bundled
      ``spec/taxonomy/`` directory, independent of *base_dir*. Use this for
      taxonomies that ship with the engine, so a config referencing one
      keeps working after being copied anywhere (next to a corpus, into a
      container mount, etc.) — see issue #130.
    - anything else — a path relative to *base_dir* (the config file's own
      parent directory), as before.
    """
    if tax_val.startswith(_BUILTIN_SCHEME):
        name = tax_val[len(_BUILTIN_SCHEME) :].strip()
        if not name:
            raise ConfigError(
                "config.taxonomy: 'builtin:' scheme requires a name, "
                "e.g. 'builtin:general-commercial.yaml'"
            )
        candidate = _BUILTIN_TAXONOMY_DIR / name
        if not candidate.is_file():
            available = (
                sorted(p.name for p in _BUILTIN_TAXONOMY_DIR.glob("*.yaml"))
                if _BUILTIN_TAXONOMY_DIR.is_dir()
                else []
            )
            raise ConfigError(
                f"builtin taxonomy {name!r} not found in {_BUILTIN_TAXONOMY_DIR} "
                f"(available: {', '.join(available) or 'none'})"
            )
        return candidate.resolve()

    tax_path = (base_dir / tax_val).resolve()
    if not tax_path.is_file():
        raise ConfigError(f"taxonomy file not found (or is not a file): {tax_path}")
    return tax_path


def resolve_taxonomy_path(tax_val: str, base_dir: Path) -> Path:
    """Public wrapper for taxonomy resolution (``builtin:`` scheme + relative
    paths). Lets other modules (e.g. ``corpus_linter``) resolve a config's
    taxonomy the SAME way ``load_config`` does — so a ``builtin:`` value that
    the loader accepts is not rejected as a literal path elsewhere (issue #182).
    Raises :class:`ConfigError` if the taxonomy cannot be resolved.
    """
    return _resolve_taxonomy_path(tax_val, base_dir)


def load_config(path: Path) -> EngineConfig:
    """Load and validate an engine config YAML file.

    All relative paths in the config are resolved relative to the config file's
    parent directory.
    """
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")

    raw_text = path.read_text(encoding="utf-8")
    try:
        raw: dict[str, Any] = load_config_yaml(raw_text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Config file is not valid YAML: {exc}") from exc

    if not isinstance(raw, dict):
        raise ConfigError(f"Config file must be a YAML mapping, got {type(raw).__name__}")

    _check_unknown_keys(raw, TOP_LEVEL_KEYS)

    base_dir = path.parent

    # --- agreement_type ---
    at_raw = _require(raw, "agreement_type", "config")
    if not isinstance(at_raw, dict):
        raise ConfigError("config.agreement_type must be a mapping")
    _check_unknown_keys(at_raw, AGREEMENT_TYPE_KEYS, "agreement_type")
    at_id = _require(at_raw, "id", "agreement_type")
    at_name = _require(at_raw, "name", "agreement_type")
    if not isinstance(at_id, str) or not at_id:
        raise ConfigError("agreement_type.id must be a non-empty string")
    if not isinstance(at_name, str) or not at_name:
        raise ConfigError("agreement_type.name must be a non-empty string")
    if not re.match(r"^[a-z0-9-]+$", at_id):
        raise ConfigError(f"agreement_type.id {at_id!r} must match ^[a-z0-9-]+$ (lowercase slug)")
    at_aliases_raw = at_raw.get("aliases", [])
    if not isinstance(at_aliases_raw, list):
        raise ConfigError("agreement_type.aliases must be a list")
    at_aliases = [str(a) for a in at_aliases_raw]
    agreement_type = AgreementType(
        id=at_id,
        name=at_name,
        description=str(at_raw.get("description", "")),
        aliases=at_aliases,
    )

    # --- baseline ---
    bl_raw = _require(raw, "baseline", "config")
    if not isinstance(bl_raw, dict):
        raise ConfigError("config.baseline must be a mapping")
    _check_unknown_keys(bl_raw, BASELINE_KEYS, "baseline")
    template_val = bl_raw.get("template")
    tpl_path: Path | None = None
    if template_val is not None:
        if not isinstance(template_val, str) or not template_val:
            raise ConfigError("baseline.template must be a path string or null")
        tpl_path = (base_dir / template_val).resolve()
        if not tpl_path.is_file():
            raise ConfigError(f"baseline.template not found (or is not a file): {tpl_path}")
    prior_templates = parse_prior_templates(bl_raw.get("prior_templates"), base_dir, tpl_path)
    baseline = BaselineConfig(
        has_canonical_template=tpl_path is not None,
        template_path=tpl_path,
        prior_templates=prior_templates,
    )

    # --- taxonomy ---
    tax_val = _require(raw, "taxonomy", "config")
    if not isinstance(tax_val, str) or not tax_val:
        raise ConfigError("config.taxonomy must be a non-empty path string")
    tax_path = _resolve_taxonomy_path(tax_val, base_dir)

    # --- provenance ---
    prov_raw = raw.get("provenance", {})
    if not isinstance(prov_raw, dict):
        raise ConfigError("config.provenance must be a mapping")
    _check_unknown_keys(prov_raw, PROVENANCE_KEYS, "provenance")
    aliases_raw = prov_raw.get("our_party_aliases", [])
    if not isinstance(aliases_raw, list):
        raise ConfigError("provenance.our_party_aliases must be a list")
    aliases = [str(a) for a in aliases_raw]

    our_authors_raw = prov_raw.get("our_authors", [])
    if not isinstance(our_authors_raw, list):
        raise ConfigError("provenance.our_authors must be a list")
    our_authors = [str(a) for a in our_authors_raw]

    known_entities_raw = prov_raw.get("known_entities", [])
    if not isinstance(known_entities_raw, list):
        raise ConfigError("provenance.known_entities must be a list")
    known_entities = [str(e) for e in known_entities_raw]

    # --- perspective (issue #165) ---
    persp_raw = raw.get("perspective", {})
    if not isinstance(persp_raw, dict):
        raise ConfigError("config.perspective must be a mapping")
    _check_unknown_keys(persp_raw, PERSPECTIVE_KEYS, "perspective")
    persp_party_raw = persp_raw.get("party")
    if persp_party_raw is not None and (
        not isinstance(persp_party_raw, str) or not persp_party_raw
    ):
        raise ConfigError("perspective.party must be a non-empty string")
    persp_counterparty_raw = persp_raw.get("counterparty_type")
    if persp_counterparty_raw is not None and (
        not isinstance(persp_counterparty_raw, str) or not persp_counterparty_raw
    ):
        raise ConfigError("perspective.counterparty_type must be a non-empty string")
    # Default party from provenance.our_party_aliases[0] when unset — a config
    # that already declares "who we are" for pseudonymization shouldn't have
    # to repeat it to also answer "who is 'us'" for the playbook.
    # counterparty_type has no derivable default: never fabricated.
    resolved_party = (
        persp_party_raw if persp_party_raw is not None else (aliases[0] if aliases else None)
    )
    perspective = PerspectiveConfig(party=resolved_party, counterparty_type=persp_counterparty_raw)

    # --- segmentation ---
    seg_raw = raw.get("segmentation", {})
    if not isinstance(seg_raw, dict):
        raise ConfigError("config.segmentation must be a mapping")
    _check_unknown_keys(seg_raw, SEGMENTATION_KEYS, "segmentation")
    model_val = seg_raw.get("model", DEFAULT_MODEL)
    if not isinstance(model_val, str) or not model_val:
        raise ConfigError("segmentation.model must be a non-empty string")

    agent_seg = bool(seg_raw.get("agent", False))
    if agent_seg:
        # Agent-as-segmenter (issue #191) makes no LLM call, so the model field
        # is meaningless as an Anthropic id — but it is still the segmentation
        # cache key, and `segment`/`segment-apply`/`mine` must all agree on it.
        # Force the sentinel (mirrors agent_segmenter.AGENT_SEGMENTER_MODEL) so
        # agent-produced cache entries never collide with a real model's, and
        # so it also implies llm-first + cache (the store-backed replay path).
        model_val = "store-backed-agent"

    segmentation = SegmentationConfig(
        llm=bool(seg_raw.get("llm", False)) or agent_seg,
        batch=bool(seg_raw.get("batch", False)),
        cache=bool(seg_raw.get("cache", False)) or agent_seg,
        normalize_trail=bool(seg_raw.get("normalize_trail", False)),
        model=model_val,
        agent=agent_seg,
    )

    # --- classification (issue #168) ---
    cls_raw = raw.get("classification", {})
    if not isinstance(cls_raw, dict):
        raise ConfigError("config.classification must be a mapping")
    _check_unknown_keys(cls_raw, CLASSIFICATION_KEYS, "classification")

    def _threshold(raw_val: Any, key: str) -> float:
        if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
            raise ConfigError(f"classification.{key} must be a number")
        return float(raw_val)

    ambiguity_threshold_raw = _threshold(
        cls_raw.get("ambiguity_threshold", AMBIGUITY_THRESHOLD), "ambiguity_threshold"
    )
    auto_classify_threshold_raw = _threshold(
        cls_raw.get("auto_classify_threshold", AUTO_CLASSIFY_THRESHOLD),
        "auto_classify_threshold",
    )
    if not (0 < ambiguity_threshold_raw <= auto_classify_threshold_raw <= 1):
        raise ConfigError(
            "classification.ambiguity_threshold and classification.auto_classify_threshold "
            "must satisfy 0 < ambiguity_threshold <= auto_classify_threshold <= 1 "
            f"(got ambiguity_threshold={ambiguity_threshold_raw}, "
            f"auto_classify_threshold={auto_classify_threshold_raw})"
        )

    classification = ClassificationConfig(
        ambiguity_threshold=ambiguity_threshold_raw,
        auto_classify_threshold=auto_classify_threshold_raw,
    )

    # --- extraction (issue #80) ---
    extr_raw = raw.get("extraction", {})
    if not isinstance(extr_raw, dict):
        raise ConfigError("config.extraction must be a mapping")
    _check_unknown_keys(extr_raw, EXTRACTION_KEYS, "extraction")

    extractor_raw = extr_raw.get("extractor", "auto")
    if not isinstance(extractor_raw, str) or extractor_raw not in _VALID_EXTRACTORS:
        raise ConfigError(
            "extraction.extractor must be one of 'docling', 'legacy', or 'auto' "
            f"(got {extractor_raw!r})"
        )

    max_fallback_raw = extr_raw.get("max_fallback")
    if max_fallback_raw is not None:
        if isinstance(max_fallback_raw, bool) or not isinstance(max_fallback_raw, int):
            raise ConfigError("extraction.max_fallback must be a non-negative integer or null")
        if max_fallback_raw < 0:
            raise ConfigError("extraction.max_fallback must be a non-negative integer or null")

    extraction = ExtractionConfig(extractor=extractor_raw, max_fallback=max_fallback_raw)

    return EngineConfig(
        agreement_type=agreement_type,
        baseline=baseline,
        taxonomy_path=tax_path,
        provenance=ProvenanceConfig(
            our_party_aliases=aliases,
            our_authors=our_authors,
            known_entities=known_entities,
        ),
        perspective=perspective,
        segmentation=segmentation,
        classification=classification,
        extraction=extraction,
        config_path=path.resolve(),
    )
