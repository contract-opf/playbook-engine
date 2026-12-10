"""Tests for filename_order.py — the ``hints.yaml`` ``order`` seed used by staging.

All names are fictional. No agreement content is used: files are empty stubs,
only their names and modification times matter here.
"""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

import pytest

from playbook_engine.filename_order import (
    date_from_name,
    seed_version_order,
    version_from_name,
)
from playbook_engine.staging import _looks_signed, stage

T0 = 1_700_000_000  # a fixed epoch second; tests set mtimes relative to it


def _touch(path: Path, mtime: int = T0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"stub")
    os.utime(path, (mtime, mtime))
    return path


def _names(paths: list[Path]) -> list[str]:
    return [p.name for p in paths]


def _signed(p: Path) -> bool:
    return _looks_signed(p.stem)


# ---------------------------------------------------------------------------
# Signal parsers
# ---------------------------------------------------------------------------


class TestDateFromName:
    @pytest.mark.parametrize(
        ("stem", "expected"),
        [
            ("Beta NDA v1 (3-14-24)", dt.date(2024, 3, 14)),
            ("Beta redline 10.16.26", dt.date(2026, 10, 16)),
            ("Beta NDA 2026-10-16", dt.date(2026, 10, 16)),
            ("Beta_NDA_2026_10_16", dt.date(2026, 10, 16)),
            ("Beta NDA 20261016", dt.date(2026, 10, 16)),
            ("Beta NDA 3-14-2024", dt.date(2024, 3, 14)),
            ("Beta NDA 14-3-24", dt.date(2024, 3, 14)),  # month-first impossible → day-first
            ("Beta NDA 14 March 2024", dt.date(2024, 3, 14)),
            ("Beta NDA Mar 14, 2024", dt.date(2024, 3, 14)),
            ("Beta NDA 2024-01-05 (comments 2024-02-01)", dt.date(2024, 2, 1)),  # latest wins
        ],
    )
    def test_parses(self, stem: str, expected: dt.date) -> None:
        assert date_from_name(stem) == expected

    @pytest.mark.parametrize(
        "stem",
        [
            "Beta comments to Acme NDA 4-20",  # month-day with no year: too ambiguous
            "Beta NDA v1.2.23",  # a dotted version, not a date
            "Beta NDA 13-13-24",  # impossible either way round
            "NDA-20240001",  # a contract id, not a date
            "Beta NDA",
        ],
    )
    def test_ignores(self, stem: str) -> None:
        assert date_from_name(stem) is None


class TestVersionFromName:
    @pytest.mark.parametrize(
        ("stem", "expected"),
        [
            ("Beta NDA v2", 2),
            ("Acme_comments_Beta_NDA_v4", 4),
            ("Beta Mutual NDA (v3) clean", 3),
            ("Beta NDA R3", 3),
            ("Beta NDA rev 4", 4),
            ("Beta NDA Version 5", 5),
            ("Beta NDA draft-2", 2),
            ("Beta NDA round 3", 3),
            ("Acme NDA v3 form - Beta comments v2", 2),  # last token wins
            ("Beta NDA rev 3-14-24", None),  # a date, not revision 3
            ("Beta NDA (CP response 5-1-24)", None),
            ("RE_ Beta NDA - revised", None),
            ("Beta NDA v2024", None),
        ],
    )
    def test_parses(self, stem: str, expected: int | None) -> None:
        assert version_from_name(stem) == expected


# ---------------------------------------------------------------------------
# seed_version_order
# ---------------------------------------------------------------------------


class TestSeedVersionOrder:
    def test_signed_goes_last_even_when_it_sorts_first_by_name(self, tmp_path: Path) -> None:
        # "NDA_..." sorts before "Beta ..." by name; the old seed put it first.
        files = [
            _touch(tmp_path / "Beta NDA v1.docx", T0),
            _touch(tmp_path / "Beta NDA v2.docx", T0 + 10),
            _touch(tmp_path / "NDA_Beta_Acme_EXECUTED.pdf", T0 - 1000),
        ]
        order = seed_version_order(files, is_signed=_signed)
        assert _names(order) == [
            "Beta NDA v1.docx",
            "Beta NDA v2.docx",
            "NDA_Beta_Acme_EXECUTED.pdf",
        ]

    def test_signed_last_beats_a_later_date_in_another_name(self, tmp_path: Path) -> None:
        files = [
            _touch(tmp_path / "Beta NDA signed 2024-01-01.pdf"),
            _touch(tmp_path / "Beta NDA comments 2024-03-01.docx"),
        ]
        order = seed_version_order(files, is_signed=_signed)
        assert order[-1].name == "Beta NDA signed 2024-01-01.pdf"

    def test_date_in_name_orders_versions(self, tmp_path: Path) -> None:
        # Name order and mtime order both disagree with the dates.
        files = [
            _touch(tmp_path / "A comments 10-20-23.docx", T0),
            _touch(tmp_path / "B draft 9-18-23.docx", T0 + 30),
            _touch(tmp_path / "C reply 10-9-23.docx", T0 + 20),
        ]
        order = seed_version_order(files)
        assert _names(order) == [
            "B draft 9-18-23.docx",
            "C reply 10-9-23.docx",
            "A comments 10-20-23.docx",
        ]

    def test_version_token_orders_versions(self, tmp_path: Path) -> None:
        files = [
            _touch(tmp_path / "Acme_comments_Beta_NDA_v2.docx", T0 + 30),
            _touch(tmp_path / "Beta NDA - v3 (their edits).docx", T0),
            _touch(tmp_path / "Beta Mutual NDA (v1) clean.docx", T0 + 50),
        ]
        order = seed_version_order(files)
        assert _names(order) == [
            "Beta Mutual NDA (v1) clean.docx",
            "Acme_comments_Beta_NDA_v2.docx",
            "Beta NDA - v3 (their edits).docx",
        ]

    def test_date_outranks_version_token(self, tmp_path: Path) -> None:
        files = [
            _touch(tmp_path / "Beta NDA v2 (1-10-24).docx"),
            _touch(tmp_path / "Beta NDA v1 (2-10-24).docx"),
        ]
        assert _names(seed_version_order(files)) == [
            "Beta NDA v2 (1-10-24).docx",
            "Beta NDA v1 (2-10-24).docx",
        ]

    def test_mtime_orders_names_without_dates_or_versions(self, tmp_path: Path) -> None:
        files = [
            _touch(tmp_path / "Alpha markup.docx", T0 + 200),
            _touch(tmp_path / "Zulu form.docx", T0),
            _touch(tmp_path / "Mike reply.docx", T0 + 100),
        ]
        assert _names(seed_version_order(files)) == [
            "Zulu form.docx",
            "Mike reply.docx",
            "Alpha markup.docx",
        ]

    def test_subsecond_mtime_differences_are_ignored(self, tmp_path: Path) -> None:
        a = _touch(tmp_path / "draft-10.docx")
        b = _touch(tmp_path / "draft-2.docx")
        os.utime(a, (T0 + 0.1, T0 + 0.1))
        os.utime(b, (T0 + 0.9, T0 + 0.9))
        # same whole second → falls through to the version token / natural sort
        assert _names(seed_version_order([a, b])) == ["draft-2.docx", "draft-10.docx"]

    def test_natural_sort_is_the_final_fallback(self, tmp_path: Path) -> None:
        files = [
            _touch(tmp_path / "copy 10.docx"),
            _touch(tmp_path / "copy 2.docx"),
            _touch(tmp_path / "copy 1.docx"),
        ]
        assert _names(seed_version_order(files)) == ["copy 1.docx", "copy 2.docx", "copy 10.docx"]

    def test_mixed_signals_are_compared_pairwise(self, tmp_path: Path) -> None:
        # v1 has only a version token, the reply only a date, v3 both: each
        # pair is decided on the signal the two files share. v3 was touched
        # before the reply, so mtime alone would put it second; the dates the
        # two names share override that.
        files = [
            _touch(tmp_path / "Beta NDA (CP comments 9-26-23).docx", T0 + 10),
            _touch(tmp_path / "Beta NDA v3 (10-9-23).docx", T0 + 5),
            _touch(tmp_path / "Beta NDA v1.docx", T0),
        ]
        assert _names(seed_version_order(files)) == [
            "Beta NDA v1.docx",
            "Beta NDA (CP comments 9-26-23).docx",
            "Beta NDA v3 (10-9-23).docx",
        ]

    def test_result_does_not_depend_on_input_order(self, tmp_path: Path) -> None:
        files = [
            _touch(tmp_path / "Beta NDA v2.docx", T0 + 10),
            _touch(tmp_path / "Beta reply 3-1-24.docx", T0),
            _touch(tmp_path / "Beta form.docx", T0 + 20),
            _touch(tmp_path / "Beta_signed.pdf", T0 - 10),
        ]
        first = seed_version_order(files, is_signed=_signed)
        assert seed_version_order(list(reversed(files)), is_signed=_signed) == first
        assert first[-1].name == "Beta_signed.pdf"


# ---------------------------------------------------------------------------
# Regression: names from a synthetic CLM-style NDA export (fictional parties).
#
# On that 50-deal export, the bare-name seed got 11 of 50 deals' order right
# and staged the executed PDF *first* in 22 of them.
# ---------------------------------------------------------------------------

# Each deal lists its files in true negotiation order, signed copy last.
_CLM_EXPORT_DEALS = {
    "NDA-0007 - Verrick Peak Equity Partners": [
        "Verrick_Peak_NDA_form.docx",
        "NDA_Verrick_Peak_Acme_EXECUTED.pdf",
    ],
    "NDA-0008 - Stanfield Mercer Manufacturing": [
        "Stanfield Mercer Mutual NDA.docx",
        "Stanfield Mercer Mutual NDA - Acme v2.docx",
        "Stanfield Mercer NDA (CP response 7-29-22).docx",
        "NDA_Stanfield_Mercer_Acme_EXECUTED.pdf",
    ],
    "NDA-0014 - Lakemont": [  # never signed
        "Lakemont Mutual NDA.docx",
        "Acme_comments_Lakemont_NDA_v2.docx",
        "Lakemont_NDA_v3_from_Lakemont.docx",
        "Acme_comments_Lakemont_NDA_v4.docx",
    ],
    "NDA-0020 - Halcyon Reach": [
        "Halcyon Reach - Acme NDA v1 (9-18-23).docx",
        "Halcyon Reach NDA (CP comments 9-26-23).docx",
        "Halcyon Reach - Acme NDA v3 (10-9-23).docx",
        "Halcyon Reach NDA (CP comments 10-20-23).docx",
        "Halcyon_Reach_Acme_NDA_signed.pdf",
    ],
    "NDA-0041 - Tamarind & Wren": [
        "Acme Mutual NDA - Tamarind & Wren (v1) clean.docx",
        "Tamarind & Wren comments to Acme NDA 10-9.docx",
        "Tamarind & Wren NDA - Acme response 10.21.25.docx",
        "Tamarind & Wren comments to Acme NDA 10-24.docx",
        "Acme-Tamarind & Wren NDA - fully executed.pdf",
    ],
    "NDA-0050 - Ravenscar": [
        "Acme Mutual NDA - Ravenscar (v1) clean.docx",
        "Ravenscar redline 10.28.26.docx",
        "NDA_Ravenscar_Acme_EXECUTED.pdf",
    ],
}

# With every mtime equal (a CLM export that stamps the download time), names
# alone settle these deals. Tamarind & Wren's two undated-year comment files
# ("10-9", "10-24") need mtime, so it is left out here.
_NAMES_ONLY_SOLVABLE = [
    "NDA-0007 - Verrick Peak Equity Partners",
    "NDA-0008 - Stanfield Mercer Manufacturing",
    "NDA-0020 - Halcyon Reach",
    "NDA-0050 - Ravenscar",
]


def _write_clm_export(src: Path, *, mtimes: bool) -> None:
    for folder, files in _CLM_EXPORT_DEALS.items():
        for i, name in enumerate(files):
            # Real export: files carry their authoring times, in true order.
            _touch(src / folder / name, T0 + 86_400 * i if mtimes else T0)


def _staged_order(out: Path, folder: str) -> list[str]:
    import yaml

    hints = yaml.safe_load((out / folder / "hints.yaml").read_text(encoding="utf-8"))
    return [entry.split("__", 1)[1] for entry in hints["order"]]


def _stems(names: list[str]) -> list[str]:
    return [Path(n).stem for n in names]


class TestClmExportRegression:
    def test_every_deal_matches_true_order_with_export_mtimes(self, tmp_path: Path) -> None:
        _write_clm_export(tmp_path / "src", mtimes=True)
        stage(tmp_path / "src", tmp_path / "out")
        for folder, truth in _CLM_EXPORT_DEALS.items():
            assert _staged_order(tmp_path / "out", folder) == _stems(truth), folder

    def test_signed_copy_last_and_marked_with_flat_mtimes(self, tmp_path: Path) -> None:
        import yaml

        _write_clm_export(tmp_path / "src", mtimes=False)
        stage(tmp_path / "src", tmp_path / "out")
        for folder, truth in _CLM_EXPORT_DEALS.items():
            order = _staged_order(tmp_path / "out", folder)
            hints = yaml.safe_load((tmp_path / "out" / folder / "hints.yaml").read_text())
            if _looks_signed(Path(truth[-1]).stem):
                assert order[-1] == Path(truth[-1]).stem, folder
                assert hints["signed_version"].endswith(Path(truth[-1]).stem), folder
            else:
                assert hints.get("signed_version") is None, folder

    @pytest.mark.parametrize("folder", _NAMES_ONLY_SOLVABLE)
    def test_names_alone_order_these_deals(self, tmp_path: Path, folder: str) -> None:
        _write_clm_export(tmp_path / "src", mtimes=False)
        stage(tmp_path / "src", tmp_path / "out")
        assert _staged_order(tmp_path / "out", folder) == _stems(_CLM_EXPORT_DEALS[folder])
