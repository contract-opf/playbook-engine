"""Seed order for the version files of one agreement folder (``playbook stage``).

Staging writes an ``order`` list into each agreement's ``hints.yaml``. That
list only *seeds* the content-based version-ordering inference (see
``docs/CORPUS-LAYOUT.md``), but a bad seed still reaches the inspection report
and Evidence, so it should be as good as the file system allows.

Ordering by bare file name (the old behaviour) is badly wrong on real CLM
exports, where names mix counterparty names, "RE_" prefixes and status words:
``NDA_<Counterparty>_EXECUTED.pdf`` sorts before ``<Counterparty> NDA v1.docx``
and the signed copy lands first. So the seed uses, in order:

1. **Signed last.** A file whose name carries an unambiguous signed cue
   (the caller's predicate, ``staging._looks_signed``) always goes after every
   other file. Several such files are ordered among themselves by the rules
   below.
2. **Date in the file name** (``3-14-24``, ``10.16.26``, ``2026-10-16``,
   ``20261016``, ``14 March 2024``, ``Mar 14, 2024``). Only dates with a year
   count; a bare month-day such as ``4-20`` is too ambiguous.
3. **Explicit version token** (``v2``, ``R3``, ``rev 4``, ``draft-2``,
   ``round 3``, ``version 5``).
4. **File modification time**, to the whole second (sub-second differences
   are write-order noise from copying, not negotiation history).
5. **Natural sort** of the name (``draft-2`` < ``draft-10``), then the raw name.

Names in one folder rarely all carry the same signal (one has a date, the next
a version token, the third neither), so the rules are applied *pairwise*: two
files are compared on the first signal both of them have and on which they
differ. Each file is then ranked by how many of the others it precedes. When
the pairwise comparison is consistent this is exactly the sorted order; when
signals disagree (a cycle) the ranking still gives a deterministic consensus
that does not depend on directory-listing order.

Nothing here is tuned to one agreement type or one naming scheme. Filenames are
never trusted for anything load-bearing: this is a seed, not a verdict.
"""

from __future__ import annotations

import datetime as _dt
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from playbook_engine.natural_sort import natural_sort_key

_MONTHS = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}
_MONTH_RE = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"

# A digit group must not touch another letter or digit on the left (so the
# "1.2.23" in "v1.2.23" is not read as a date) or a digit on the right.
_L = r"(?<![0-9a-z])"
_R = r"(?!\d)"

# 2026-10-16, 2026.10.16, 2026_10_16
_ISO_RE = re.compile(_L + r"(\d{4})[-._/](\d{1,2})[-._/](\d{1,2})" + _R)
# 20261016
_COMPACT_RE = re.compile(_L + r"((?:19|20)\d{2})(\d{2})(\d{2})" + _R)
# 3-14-24, 10.16.26, 14_03_2024 (month first unless that is impossible)
_NUMERIC_RE = re.compile(_L + r"(\d{1,2})([-._/])(\d{1,2})\2(\d{4}|\d{2})" + _R)
# 14 March 2024, 14-Mar-2024
_DAY_MONTH_RE = re.compile(
    _L + r"(\d{1,2})(?:st|nd|rd|th)?[-_. ,]*" + _MONTH_RE + r"[-_. ,]*(\d{4})" + _R
)
# March 14, 2024 / Mar-14-2024
_MONTH_DAY_RE = re.compile(
    r"(?<![a-z])" + _MONTH_RE + r"[-_. ,]*(\d{1,2})(?:st|nd|rd|th)?[-_. ,]+(\d{4})" + _R
)

# v2, V-3, R3, rev 4, revision4, ver.2, version 5, draft-2, round 3
_VERSION_RE = re.compile(
    r"(?<![a-z])(?:v|ver|version|r|rev|revision|draft|round)[-_. ]*(\d{1,3})(?![\d])"
)


def _safe_date(year: int, month: int, day: int) -> _dt.date | None:
    if year < 100:
        year += 2000 if year < 70 else 1900
    if not 1970 <= year <= 2099:
        return None
    try:
        return _dt.date(year, month, day)
    except ValueError:
        return None


def date_from_name(stem: str) -> _dt.date | None:
    """Return the latest full date (with a year) written in *stem*, or None.

    When a name carries several dates (``NDA 2024-01-05 (comments 2024-02-01)``)
    the latest one is taken: it is the one closest to when this version was
    produced. Numeric ``a-b-y`` dates are read month-first (``3-4-24`` is
    4 March 2024) unless that is impossible (``14-3-24`` is 14 March).
    """
    s = stem.lower()
    found: list[_dt.date] = []
    for m in _ISO_RE.finditer(s):
        d = _safe_date(int(m[1]), int(m[2]), int(m[3]))
        if d:
            found.append(d)
    for m in _COMPACT_RE.finditer(s):
        d = _safe_date(int(m[1]), int(m[2]), int(m[3]))
        if d:
            found.append(d)
    for m in _NUMERIC_RE.finditer(s):
        a, b, y = int(m[1]), int(m[3]), int(m[4])
        d = _safe_date(y, a, b) or _safe_date(y, b, a)
        if d:
            found.append(d)
    for m in _DAY_MONTH_RE.finditer(s):
        d = _safe_date(int(m[3]), _MONTHS[m[2]], int(m[1]))
        if d:
            found.append(d)
    for m in _MONTH_DAY_RE.finditer(s):
        d = _safe_date(int(m[3]), _MONTHS[m[1]], int(m[2]))
        if d:
            found.append(d)
    return max(found) if found else None


def version_from_name(stem: str) -> int | None:
    """Return the explicit version number in *stem* (the last one), or None.

    The last token wins because document-specific suffixes usually come at the
    end (``Acme NDA v3 form - Beta Co comments v2`` is the counterparty's
    round 2, not form v3).
    """
    s = stem.lower()
    # Blank out dates first so "rev 3-14-24" does not read as revision 3.
    s = _ISO_RE.sub(" ", s)
    s = _NUMERIC_RE.sub(" ", s)
    matches = _VERSION_RE.findall(s)
    return int(matches[-1]) if matches else None


@dataclass(frozen=True)
class _Signals:
    path: Path
    date: _dt.date | None
    version: int | None
    mtime: int | None
    natural: tuple[tuple[int, int | str], ...]

    @classmethod
    def of(cls, path: Path) -> _Signals:
        try:
            mtime: int | None = int(path.stat().st_mtime)
        except OSError:
            mtime = None
        # natural_sort_key mixes ints and strs; tag each part so the tuples
        # always compare (an int part never meets a str part at one position).
        natural = tuple(
            (0, p) if isinstance(p, int) else (1, p) for p in natural_sort_key(path.stem)
        )
        return cls(
            path=path,
            date=date_from_name(path.stem),
            version=version_from_name(path.stem),
            mtime=mtime,
            natural=natural,
        )


def _cmp(a: _Signals, b: _Signals) -> int:
    """-1 if *a* goes before *b*, 1 if after; never 0 for two distinct paths."""
    if a.date is not None and b.date is not None and a.date != b.date:
        return -1 if a.date < b.date else 1
    if a.version is not None and b.version is not None and a.version != b.version:
        return -1 if a.version < b.version else 1
    if a.mtime is not None and b.mtime is not None and a.mtime != b.mtime:
        return -1 if a.mtime < b.mtime else 1
    ka, kb = (a.natural, a.path.name), (b.natural, b.path.name)
    if ka == kb:
        return 0
    return -1 if ka < kb else 1


def _rank(signals: list[_Signals]) -> list[Path]:
    wins = {id(s): sum(1 for t in signals if t is not s and _cmp(s, t) < 0) for s in signals}
    ranked = sorted(signals, key=lambda s: (-wins[id(s)], s.natural, s.path.name))
    return [s.path for s in ranked]


def seed_version_order(
    paths: Iterable[Path], *, is_signed: Callable[[Path], bool] | None = None
) -> list[Path]:
    """Order one agreement's version files for the ``hints.yaml`` seed.

    Files for which *is_signed* returns True always come last. See the module
    docstring for the signal ladder used for everything else.
    """
    signals = [_Signals.of(p) for p in paths]
    if is_signed is None:
        return _rank(signals)
    unsigned = [s for s in signals if not is_signed(s.path)]
    signed = [s for s in signals if is_signed(s.path)]
    return _rank(unsigned) + _rank(signed)
