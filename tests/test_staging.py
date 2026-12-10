"""Tests for staging.py — generalized corpus staging (playbook stage).

SECURITY NOTE: All fixtures are programmatically constructed with synthetic
text.  No real agreement files are committed or referenced.
Fictional party and company names only.

The three persistent example fixture trees under examples/staging-fixtures/
are also exercised here to guarantee they stay in sync with the code.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from playbook_engine.cli import cli
from playbook_engine.staging import DEFAULT_STAGING_ROOT, detect_layout, scaffold_config, stage

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

FIXTURES = Path(__file__).parent.parent / "examples" / "staging-fixtures"

# Reused by the --plan-only / --plan round-trip test below: real legal-boilerplate
# text (unlike the synthetic staging-fixtures/flat-corpus stubs) so build_staging_plan's
# content-distance clustering actually finds a deal instead of leaving everything
# "unassigned" (same fixture test_intake_plan.py's TestBuildStagingPlan uses).
JUDGE_FIXTURE_CORPUS = Path(__file__).parent.parent / "examples" / "judge-fixture" / "corpus"


def _write_rtf(path: Path, text: str = "stub") -> None:
    path.write_text(f"{{\\rtf1 {text}}}\n", encoding="utf-8")


def _scrambled_unknown_corpus(dest: Path) -> None:
    """Write a flat, loosely-named copy of a single JUDGE_FIXTURE_CORPUS deal
    (deal-alpha: v1 + v2) into *dest*, stripped of the folder/name signal that
    would let ``detect_layout`` recognize it — forcing the "unknown" layout
    path that ``--plan-only``/``--plan`` exists for."""
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(JUDGE_FIXTURE_CORPUS / "deal-alpha" / "v1.rtf", dest / "doc_001.rtf")
    shutil.copy2(JUDGE_FIXTURE_CORPUS / "deal-alpha" / "v2.rtf", dest / "doc_002.rtf")


def _read_hints(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


# ---------------------------------------------------------------------------
# detect_layout
# ---------------------------------------------------------------------------


class TestDetectLayout:
    def test_flat_layout(self, tmp_path: Path) -> None:
        (tmp_path / "deal-a").mkdir()
        _write_rtf(tmp_path / "deal-a" / "v1.rtf")
        assert detect_layout(tmp_path) == "flat"

    def test_clm_nested_layout(self, tmp_path: Path) -> None:
        (tmp_path / "deal-a" / "Versions").mkdir(parents=True)
        _write_rtf(tmp_path / "deal-a" / "Versions" / "v1.rtf")
        assert detect_layout(tmp_path) == "clm_nested"

    def test_manifest_layout(self, tmp_path: Path) -> None:
        (tmp_path / "manifest.jsonl").write_text("", encoding="utf-8")
        assert detect_layout(tmp_path) == "manifest"

    def test_manifest_takes_priority_over_nested(self, tmp_path: Path) -> None:
        """manifest.jsonl present → manifest, even if Versions/ subdir exists."""
        (tmp_path / "deal-a" / "Versions").mkdir(parents=True)
        (tmp_path / "manifest.jsonl").write_text("", encoding="utf-8")
        assert detect_layout(tmp_path) == "manifest"

    def test_empty_dir_is_unknown(self, tmp_path: Path) -> None:
        """No subfolders at all → no evidence of any known layout (issue #186:
        previously fell through to "flat" by default, the bug this issue
        fixes — "flat" now requires at least one agreement subfolder with
        supported files)."""
        assert detect_layout(tmp_path) == "unknown"

    # ---- example fixtures ----

    def test_fixture_flat_corpus(self) -> None:
        assert detect_layout(FIXTURES / "flat-corpus") == "flat"

    def test_fixture_clm_nested_corpus(self) -> None:
        assert detect_layout(FIXTURES / "clm-nested-corpus") == "clm_nested"

    def test_fixture_manifest_corpus(self) -> None:
        assert detect_layout(FIXTURES / "manifest-corpus") == "manifest"


# ---------------------------------------------------------------------------
# stage — flat layout
# ---------------------------------------------------------------------------


class TestStageFlat:
    def test_creates_output_dir(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        (src / "deal-a").mkdir(parents=True)
        _write_rtf(src / "deal-a" / "v1.rtf")
        stage(src, tmp_path / "out")
        assert (tmp_path / "out").is_dir()

    def test_version_file_placed(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        (src / "deal-a").mkdir(parents=True)
        _write_rtf(src / "deal-a" / "v1.rtf")
        stage(src, tmp_path / "out")
        placed = [p for p in (tmp_path / "out" / "deal-a").iterdir() if p.name != "hints.yaml"]
        assert len(placed) == 1

    def test_symlinks_created_when_requested(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        (src / "deal-a").mkdir(parents=True)
        _write_rtf(src / "deal-a" / "v1.rtf")
        stage(src, tmp_path / "out", copy_files=False)
        links = list((tmp_path / "out" / "deal-a").iterdir())
        symlinks = [p for p in links if p.is_symlink()]
        assert len(symlinks) == 1

    def test_order_in_hints_matches_sorted_files(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        (src / "deal-a").mkdir(parents=True)
        _write_rtf(src / "deal-a" / "v1.rtf")
        _write_rtf(src / "deal-a" / "v2.rtf")
        stage(src, tmp_path / "out")
        hints = _read_hints(tmp_path / "out" / "deal-a" / "hints.yaml")
        assert hints["order"] == ["01__v1", "02__v2"]

    def test_order_in_hints_uses_natural_sort_not_lexicographic(self, tmp_path: Path) -> None:
        """Issue #37: unpadded version numbers (draft-1 ... draft-12, common in
        real negotiation folders) must sort naturally (draft-1 < draft-2 <
        draft-10), not lexicographically (which would put draft-10 before
        draft-2)."""
        src = tmp_path / "src"
        (src / "deal-a").mkdir(parents=True)
        _write_rtf(src / "deal-a" / "draft-1.rtf")
        _write_rtf(src / "deal-a" / "draft-2.rtf")
        _write_rtf(src / "deal-a" / "draft-10.rtf")
        stage(src, tmp_path / "out")
        hints = _read_hints(tmp_path / "out" / "deal-a" / "hints.yaml")
        assert hints["order"] == ["01__draft-1", "02__draft-2", "03__draft-10"]

    def test_signed_detected_from_stem(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        (src / "deal-a").mkdir(parents=True)
        _write_rtf(src / "deal-a" / "v1.rtf")
        _write_rtf(src / "deal-a" / "v2_signed_final.rtf")
        stage(src, tmp_path / "out")
        hints = _read_hints(tmp_path / "out" / "deal-a" / "hints.yaml")
        assert hints.get("signed_version") == "02__v2_signed_final"

    def test_executed_detected_from_stem(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        (src / "deal-a").mkdir(parents=True)
        _write_rtf(src / "deal-a" / "v1.rtf")
        _write_rtf(src / "deal-a" / "v2_executed.rtf")
        stage(src, tmp_path / "out")
        hints = _read_hints(tmp_path / "out" / "deal-a" / "hints.yaml")
        assert hints.get("signed_version") == "02__v2_executed"

    def test_no_signed_if_no_cue(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        (src / "deal-a").mkdir(parents=True)
        _write_rtf(src / "deal-a" / "v1.rtf")
        _write_rtf(src / "deal-a" / "v2.rtf")
        stage(src, tmp_path / "out")
        hints = _read_hints(tmp_path / "out" / "deal-a" / "hints.yaml")
        assert hints.get("signed_version") is None

    def test_unsigned_stem_not_marked_signed(self, tmp_path: Path) -> None:
        """Issue #96: a filename that merely *contains* "signed" as a substring
        of "unsigned", or that describes a not-yet-signed draft, must not
        hijack the signed anchor — CORPUS-LAYOUT.md promises filenames are
        never trusted.
        """
        src = tmp_path / "src"
        (src / "deal-a").mkdir(parents=True)
        _write_rtf(src / "deal-a" / "v1.rtf")
        _write_rtf(src / "deal-a" / "unsigned-execution-copy.rtf")
        _write_rtf(src / "deal-a" / "draft-to-be-signed.rtf")
        stage(src, tmp_path / "out")
        hints = _read_hints(tmp_path / "out" / "deal-a" / "hints.yaml")
        assert hints.get("signed_version") is None

    def test_true_signed_stem_still_detected_alongside_negations(self, tmp_path: Path) -> None:
        """A real signed copy is still anchored even when negation-cue files
        (drafts, unsigned copies) are also present in the same folder.
        """
        src = tmp_path / "src"
        (src / "deal-a").mkdir(parents=True)
        _write_rtf(src / "deal-a" / "unsigned-execution-copy.rtf")
        _write_rtf(src / "deal-a" / "v2_signed_final.rtf")
        stage(src, tmp_path / "out")
        hints = _read_hints(tmp_path / "out" / "deal-a" / "hints.yaml")
        assert hints.get("signed_version") == "02__v2_signed_final"

    def test_signed_copy_seeded_last_even_when_its_name_sorts_first(self, tmp_path: Path) -> None:
        """The bare-name seed put ``NDA_<party>_EXECUTED.pdf`` first because
        "N" sorts before the counterparty name; a detected signed copy must
        always be seeded last (see filename_order.py)."""
        src = tmp_path / "src"
        (src / "deal-a").mkdir(parents=True)
        _write_rtf(src / "deal-a" / "Zeta form.rtf")
        _write_rtf(src / "deal-a" / "Zeta reply v2.rtf")
        (src / "deal-a" / "NDA_Zeta_EXECUTED.pdf").write_bytes(b"%PDF-1.4 stub")
        stage(src, tmp_path / "out")
        hints = _read_hints(tmp_path / "out" / "deal-a" / "hints.yaml")
        assert hints["order"][-1] == "03__NDA_Zeta_EXECUTED"
        assert hints["signed_version"] == "03__NDA_Zeta_EXECUTED"

    def test_order_uses_date_in_file_name(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        (src / "deal-a").mkdir(parents=True)
        _write_rtf(src / "deal-a" / "comments 2-1-24.rtf")
        _write_rtf(src / "deal-a" / "draft 1-15-24.rtf")
        stage(src, tmp_path / "out")
        hints = _read_hints(tmp_path / "out" / "deal-a" / "hints.yaml")
        assert hints["order"] == ["01__draft 1-15-24", "02__comments 2-1-24"]

    def test_result_counts(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        (src / "deal-a").mkdir(parents=True)
        (src / "deal-b").mkdir(parents=True)
        _write_rtf(src / "deal-a" / "v1.rtf")
        _write_rtf(src / "deal-b" / "v1.rtf")
        _write_rtf(src / "deal-b" / "v2.rtf")
        result = stage(src, tmp_path / "out")
        assert result.layout == "flat"
        assert result.agreement_count == 2
        assert result.staged_count == 3

    def test_empty_deal_dir_skipped(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        (src / "deal-a").mkdir(parents=True)
        (src / "deal-b").mkdir(parents=True)
        _write_rtf(src / "deal-a" / "v1.rtf")
        # deal-b has no supported files
        result = stage(src, tmp_path / "out")
        assert result.agreement_count == 1
        assert not (tmp_path / "out" / "deal-b").exists()

    def test_out_dir_wiped_on_rerun(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        (src / "deal-a").mkdir(parents=True)
        _write_rtf(src / "deal-a" / "v1.rtf")
        out = tmp_path / "out"
        stage(src, out)
        # drop a stray file, rerun → it disappears
        (out / "stray.txt").write_text("stray")
        stage(src, out)
        assert not (out / "stray.txt").exists()

    # ---- example fixture ----

    def test_fixture_flat_corpus_stages_correctly(self, tmp_path: Path) -> None:
        result = stage(FIXTURES / "flat-corpus", tmp_path / "out")
        assert result.layout == "flat"
        assert result.agreement_count == 2
        assert result.staged_count == 4
        hints_alpha = _read_hints(tmp_path / "out" / "deal-alpha" / "hints.yaml")
        assert "01__01_draft" in hints_alpha["order"]
        assert hints_alpha.get("signed_version") is not None


# ---------------------------------------------------------------------------
# stage — out_dir guard (issue #248)
#
# stage()/execute_staging_plan() used to unconditionally shutil.rmtree() any
# pre-existing --out, with no check on its relationship to src_dir. A
# one-character CLI mistake (--out equal to, or an ancestor/descendant of,
# the source corpus) could irreversibly destroy real negotiation history.
# ---------------------------------------------------------------------------


class TestStageOutDirGuard:
    def _make_src(self, tmp_path: Path) -> Path:
        src = tmp_path / "src"
        (src / "deal-a").mkdir(parents=True)
        _write_rtf(src / "deal-a" / "v1.rtf")
        return src

    def test_out_dir_equal_to_src_raises(self, tmp_path: Path) -> None:
        src = self._make_src(tmp_path)
        with pytest.raises(ValueError, match="overlaps the source corpus"):
            stage(src, src)
        # src must be left untouched
        assert (src / "deal-a" / "v1.rtf").exists()

    def test_out_dir_is_parent_of_src_raises(self, tmp_path: Path) -> None:
        src = self._make_src(tmp_path)
        with pytest.raises(ValueError, match="overlaps the source corpus"):
            stage(src, src.parent)
        assert (src / "deal-a" / "v1.rtf").exists()

    def test_out_dir_is_child_of_src_raises(self, tmp_path: Path) -> None:
        src = self._make_src(tmp_path)
        with pytest.raises(ValueError, match="overlaps the source corpus"):
            stage(src, src / "nested-out")
        assert (src / "deal-a" / "v1.rtf").exists()

    def test_out_dir_unrelated_nonstaging_dir_raises_without_deleting(self, tmp_path: Path) -> None:
        src = self._make_src(tmp_path)
        out = tmp_path / "unrelated"
        out.mkdir()
        (out / "important.txt").write_text("do not delete me", encoding="utf-8")

        with pytest.raises(ValueError, match="refusing to delete non-staging directory"):
            stage(src, out)

        assert (out / "important.txt").read_text(encoding="utf-8") == "do not delete me"

    def test_out_dir_previous_staging_output_succeeds(self, tmp_path: Path) -> None:
        src = self._make_src(tmp_path)
        out = tmp_path / "out"
        stage(src, out)  # first run — writes the staging marker
        result = stage(src, out)  # second run — out_dir already exists, carries marker
        assert result.agreement_count == 1

    def test_out_dir_empty_existing_dir_succeeds(self, tmp_path: Path) -> None:
        src = self._make_src(tmp_path)
        out = tmp_path / "out"
        out.mkdir()
        result = stage(src, out)
        assert result.agreement_count == 1


# ---------------------------------------------------------------------------
# stage — CLM-nested layout
# ---------------------------------------------------------------------------


class TestStageCLMNested:
    def _make_clm(self, tmp_path: Path) -> Path:
        src = tmp_path / "src"
        (src / "deal-a" / "Versions").mkdir(parents=True)
        (src / "deal-b" / "Versions").mkdir(parents=True)
        _write_rtf(src / "deal-a" / "Versions" / "v1.rtf")
        _write_rtf(src / "deal-a" / "Versions" / "v2.rtf")
        _write_rtf(src / "deal-b" / "Versions" / "v1.rtf")
        return src

    def test_versions_subfolder_staged(self, tmp_path: Path) -> None:
        src = self._make_clm(tmp_path)
        result = stage(src, tmp_path / "out")
        assert result.layout == "clm_nested"
        assert result.agreement_count == 2

    def test_executed_pdf_appended_and_marked_signed(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        (src / "deal-a" / "Versions").mkdir(parents=True)
        _write_rtf(src / "deal-a" / "Versions" / "v1.rtf")
        (src / "deal-a" / "EXECUTED_deal-a.pdf").write_bytes(b"%PDF-1.4 stub")
        stage(src, tmp_path / "out")
        hints = _read_hints(tmp_path / "out" / "deal-a" / "hints.yaml")
        assert hints.get("signed_version") is not None
        assert "EXECUTED_deal-a" in hints["signed_version"]

    def test_signed_named_file_in_versions_seeded_last(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        (src / "deal-a" / "Versions").mkdir(parents=True)
        _write_rtf(src / "deal-a" / "Versions" / "Zeta form.rtf")
        (src / "deal-a" / "Versions" / "NDA_Zeta_EXECUTED.pdf").write_bytes(b"%PDF-1.4 stub")
        _write_rtf(src / "deal-a" / "Versions" / "Zeta reply v2.rtf")
        stage(src, tmp_path / "out")
        hints = _read_hints(tmp_path / "out" / "deal-a" / "hints.yaml")
        assert hints["order"][-1] == "03__NDA_Zeta_EXECUTED"
        assert hints["signed_version"] == "03__NDA_Zeta_EXECUTED"

    def test_hints_order_includes_all_versions(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        (src / "deal-a" / "Versions").mkdir(parents=True)
        _write_rtf(src / "deal-a" / "Versions" / "v1.rtf")
        _write_rtf(src / "deal-a" / "Versions" / "v2.rtf")
        (src / "deal-a" / "EXECUTED_deal-a.pdf").write_bytes(b"%PDF-1.4 stub")
        stage(src, tmp_path / "out")
        hints = _read_hints(tmp_path / "out" / "deal-a" / "hints.yaml")
        assert len(hints["order"]) == 3

    def test_versions_subfolder_order_uses_natural_sort_not_lexicographic(
        self, tmp_path: Path
    ) -> None:
        """Issue #37: the ``Versions/`` branch of ``_stage_clm_nested`` must
        also natural-sort (draft-1 < draft-2 < draft-10), not lexicographic."""
        src = tmp_path / "src"
        (src / "deal-a" / "Versions").mkdir(parents=True)
        _write_rtf(src / "deal-a" / "Versions" / "draft-1.rtf")
        _write_rtf(src / "deal-a" / "Versions" / "draft-2.rtf")
        _write_rtf(src / "deal-a" / "Versions" / "draft-10.rtf")
        stage(src, tmp_path / "out")
        hints = _read_hints(tmp_path / "out" / "deal-a" / "hints.yaml")
        assert hints["order"] == ["01__draft-1", "02__draft-2", "03__draft-10"]

    def test_no_versions_subfolder_fallback_order_uses_natural_sort(self, tmp_path: Path) -> None:
        """Issue #37: when a deal folder under a clm_nested corpus has no
        ``Versions/`` subfolder, ``_stage_clm_nested`` falls back to treating
        it as a flat agreement folder — that fallback branch must also
        natural-sort (draft-1 < draft-2 < draft-10), not lexicographic.

        ``deal-b`` (with ``Versions/``) is what makes the corpus detect as
        ``clm_nested``; ``deal-a`` (without) exercises the fallback branch.
        """
        src = tmp_path / "src"
        (src / "deal-a").mkdir(parents=True)
        _write_rtf(src / "deal-a" / "draft-1.rtf")
        _write_rtf(src / "deal-a" / "draft-2.rtf")
        _write_rtf(src / "deal-a" / "draft-10.rtf")
        (src / "deal-b" / "Versions").mkdir(parents=True)
        _write_rtf(src / "deal-b" / "Versions" / "v1.rtf")

        result = stage(src, tmp_path / "out")
        assert result.layout == "clm_nested"
        hints = _read_hints(tmp_path / "out" / "deal-a" / "hints.yaml")
        assert hints["order"] == ["01__draft-1", "02__draft-2", "03__draft-10"]

    def test_no_versions_subfolder_executed_pdf_staged_once(self, tmp_path: Path) -> None:
        """In the no-``Versions/`` fallback, a top-level ``EXECUTED_*.pdf`` was
        listed as a version *and* appended by the EXECUTED sweep, so it was
        staged twice."""
        src = tmp_path / "src"
        (src / "deal-a").mkdir(parents=True)
        _write_rtf(src / "deal-a" / "v1.rtf")
        (src / "deal-a" / "EXECUTED_deal-a.pdf").write_bytes(b"%PDF-1.4 stub")
        (src / "deal-b" / "Versions").mkdir(parents=True)
        _write_rtf(src / "deal-b" / "Versions" / "v1.rtf")
        stage(src, tmp_path / "out")
        hints = _read_hints(tmp_path / "out" / "deal-a" / "hints.yaml")
        assert hints["order"] == ["01__v1", "02__EXECUTED_deal-a"]
        assert hints["signed_version"] == "02__EXECUTED_deal-a"

    def test_executed_pdf_sweep_uses_natural_sort_not_lexicographic(self, tmp_path: Path) -> None:
        """Issue #37: the top-level EXECUTED_*.pdf sweep in ``_stage_clm_nested``
        must also natural-sort (amendment-2 < amendment-10), not lexicographic —
        "last EXECUTED wins" otherwise picks the wrong signed copy."""
        src = tmp_path / "src"
        (src / "deal-a" / "Versions").mkdir(parents=True)
        _write_rtf(src / "deal-a" / "Versions" / "v1.rtf")
        (src / "deal-a" / "EXECUTED_amendment-2.pdf").write_bytes(b"%PDF-1.4 stub")
        (src / "deal-a" / "EXECUTED_amendment-10.pdf").write_bytes(b"%PDF-1.4 stub")
        stage(src, tmp_path / "out")
        hints = _read_hints(tmp_path / "out" / "deal-a" / "hints.yaml")
        assert hints["order"] == [
            "01__v1",
            "02__EXECUTED_amendment-2",
            "03__EXECUTED_amendment-10",
        ]
        assert hints["signed_version"] == "03__EXECUTED_amendment-10"

    # ---- example fixture ----

    def test_fixture_clm_nested_corpus(self, tmp_path: Path) -> None:
        result = stage(FIXTURES / "clm-nested-corpus", tmp_path / "out")
        assert result.layout == "clm_nested"
        assert result.agreement_count == 2
        # Each deal has 2 Versions/ files + 1 EXECUTED top-level PDF → 3 each
        assert result.staged_count == 6
        hints_gamma = _read_hints(tmp_path / "out" / "deal-gamma" / "hints.yaml")
        assert hints_gamma.get("signed_version") is not None
        assert "EXECUTED_deal-gamma" in hints_gamma["signed_version"]


# ---------------------------------------------------------------------------
# stage — manifest layout
# ---------------------------------------------------------------------------


class TestStageManifest:
    def _make_manifest_src(self, tmp_path: Path) -> Path:
        src = tmp_path / "src"
        docs = src / "docs"
        (docs / "deal-a").mkdir(parents=True)
        (docs / "deal-b").mkdir(parents=True)
        _write_rtf(docs / "deal-a" / "v1.rtf")
        _write_rtf(docs / "deal-a" / "v2.rtf")
        _write_rtf(docs / "deal-b" / "v1.rtf")
        lines = [
            json.dumps(
                {
                    "folder": "deal-a",
                    "filename_on_disk": "docs/deal-a/v1.rtf",
                    "versionNumber": 1,
                    "original_filename": "draft.rtf",
                    "status": "DRAFT",
                }
            ),
            json.dumps(
                {
                    "folder": "deal-a",
                    "filename_on_disk": "docs/deal-a/v2.rtf",
                    "versionNumber": 2,
                    "original_filename": "final.rtf",
                    "status": "EXECUTED",
                }
            ),
            json.dumps(
                {
                    "folder": "deal-b",
                    "filename_on_disk": "docs/deal-b/v1.rtf",
                    "versionNumber": 1,
                    "original_filename": "draft.rtf",
                    "status": "DRAFT",
                }
            ),
        ]
        (src / "manifest.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return src

    def test_layout_detected_as_manifest(self, tmp_path: Path) -> None:
        src = self._make_manifest_src(tmp_path)
        assert detect_layout(src) == "manifest"

    def test_stage_manifest_counts(self, tmp_path: Path) -> None:
        src = self._make_manifest_src(tmp_path)
        result = stage(src, tmp_path / "out")
        assert result.layout == "manifest"
        assert result.agreement_count == 2
        assert result.staged_count == 3

    def test_signed_version_from_executed_status(self, tmp_path: Path) -> None:
        src = self._make_manifest_src(tmp_path)
        stage(src, tmp_path / "out")
        hints = _read_hints(tmp_path / "out" / "deal-a" / "hints.yaml")
        assert hints.get("signed_version") == "02__final"

    def test_order_respects_version_number(self, tmp_path: Path) -> None:
        src = self._make_manifest_src(tmp_path)
        stage(src, tmp_path / "out")
        hints = _read_hints(tmp_path / "out" / "deal-a" / "hints.yaml")
        assert hints["order"] == ["01__draft", "02__final"]

    def test_filename_relative_to_docs_subdir(self, tmp_path: Path) -> None:
        """Real CLM manifests give filename_on_disk relative to docs/ (no docs/ prefix).

        Regression for a real-world corpus (stage found 0 of 161 files): the agreement
        folders live under docs/ but the manifest paths omit that prefix, so
        resolution must also try the docs/ base.
        """
        src = tmp_path / "src"
        vdir = src / "docs" / "deal-z" / "Versions"
        vdir.mkdir(parents=True)
        _write_rtf(vdir / "01_IN_REVIEW.rtf")
        _write_rtf(vdir / "02_EXECUTED.rtf")
        lines = [
            json.dumps(
                {
                    "folder": "deal-z",
                    "filename_on_disk": "deal-z/Versions/01_IN_REVIEW.rtf",
                    "versionNumber": 1,
                    "original_filename": "draft.rtf",
                    "status": "IN_REVIEW",
                }
            ),
            json.dumps(
                {
                    "folder": "deal-z",
                    "filename_on_disk": "deal-z/Versions/02_EXECUTED.rtf",
                    "versionNumber": 2,
                    "original_filename": "final.rtf",
                    "status": "EXECUTED",
                }
            ),
        ]
        (src / "manifest.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

        result = stage(src, tmp_path / "out")

        assert result.layout == "manifest"
        assert result.staged_count == 2
        assert result.agreement_count == 1
        assert not result.missing
        hints = _read_hints(tmp_path / "out" / "deal-z" / "hints.yaml")
        assert hints.get("signed_version") == "02__final"

    def test_missing_file_reported(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        (src / "docs" / "deal-a").mkdir(parents=True)
        _write_rtf(src / "docs" / "deal-a" / "v1.rtf")
        line = json.dumps(
            {
                "folder": "deal-a",
                "filename_on_disk": "docs/deal-a/nonexistent.rtf",
                "versionNumber": 99,
                "original_filename": "nonexistent.rtf",
                "status": "DRAFT",
            }
        )
        (src / "manifest.jsonl").write_text(line + "\n", encoding="utf-8")
        result = stage(src, tmp_path / "out")
        assert len(result.missing) == 1

    def test_custom_manifest_and_docs_paths(self, tmp_path: Path) -> None:
        """manifest_path and docs_path override defaults."""
        docs = tmp_path / "custom-docs"
        (docs / "deal-c").mkdir(parents=True)
        _write_rtf(docs / "deal-c" / "v1.rtf")
        manifest = tmp_path / "custom-manifest.jsonl"
        manifest.write_text(
            json.dumps(
                {
                    "folder": "deal-c",
                    "filename_on_disk": "deal-c/v1.rtf",
                    "versionNumber": 1,
                    "original_filename": "draft.rtf",
                    "status": "DRAFT",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        # src_dir has no manifest.jsonl — supply overrides explicitly
        src = tmp_path / "src"
        src.mkdir()
        (src / "manifest.jsonl").write_text("", encoding="utf-8")  # empty → still manifest layout
        result = stage(src, tmp_path / "out", manifest_path=manifest, docs_path=docs)
        assert result.staged_count == 1

    # ---- example fixture ----

    def test_fixture_manifest_corpus(self, tmp_path: Path) -> None:
        src = FIXTURES / "manifest-corpus"
        result = stage(
            src,
            tmp_path / "out",
            docs_path=src,
        )
        assert result.layout == "manifest"
        assert result.agreement_count == 2
        assert result.staged_count == 5
        hints_eps = _read_hints(tmp_path / "out" / "deal-epsilon" / "hints.yaml")
        assert hints_eps.get("signed_version") == "03__executed_final"
        hints_zeta = _read_hints(tmp_path / "out" / "deal-zeta" / "hints.yaml")
        assert hints_zeta.get("signed_version") == "02__signed"


# ---------------------------------------------------------------------------
# stage — copy_files=True (issue #130)
# ---------------------------------------------------------------------------


class TestStageCopyFiles:
    """``copy_files=True`` — now the DEFAULT — writes real file copies instead
    of absolute symlinks, so the staged tree survives crossing a filesystem
    boundary (e.g. staged on the host, then bind-mounted read-only into a
    container).

    The default flipped because the failure mode of symlink staging is silent:
    absolute symlinks dangle inside the container, dangling symlinks are
    invisible to ``Path.is_file()``, and the documented Docker-first workflow
    therefore reported "no supported files found" for a fully staged corpus.
    """

    def test_default_is_real_copies(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        (src / "deal-a").mkdir(parents=True)
        _write_rtf(src / "deal-a" / "v1.rtf")
        stage(src, tmp_path / "out")
        staged_file = next((tmp_path / "out" / "deal-a").glob("01__*"))
        assert not staged_file.is_symlink()

    def test_default_output_survives_source_removal(self, tmp_path: Path) -> None:
        """The default staged tree must be self-contained — this is the
        property the read-only container mount depends on."""
        src = tmp_path / "src"
        (src / "deal-a").mkdir(parents=True)
        _write_rtf(src / "deal-a" / "v1.rtf", text="self contained")
        stage(src, tmp_path / "out")
        shutil.rmtree(src)
        staged_file = next((tmp_path / "out" / "deal-a").glob("01__*"))
        assert "self contained" in staged_file.read_text(encoding="utf-8")

    def test_symlink_opt_out_still_available(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        (src / "deal-a").mkdir(parents=True)
        _write_rtf(src / "deal-a" / "v1.rtf")
        stage(src, tmp_path / "out", copy_files=False)
        staged_file = next((tmp_path / "out" / "deal-a").glob("01__*"))
        assert staged_file.is_symlink()

    def test_copy_flag_creates_real_files_not_symlinks(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        (src / "deal-a").mkdir(parents=True)
        _write_rtf(src / "deal-a" / "v1.rtf", text="original content")
        stage(src, tmp_path / "out", copy_files=True)
        staged_file = next((tmp_path / "out" / "deal-a").glob("01__*"))
        assert not staged_file.is_symlink()
        assert "original content" in staged_file.read_text(encoding="utf-8")

    def test_copy_flag_survives_source_removal(self, tmp_path: Path) -> None:
        """The whole point: once copied, the staged file no longer depends on
        the source path existing (unlike a symlink, whose target would dangle).
        """
        src = tmp_path / "src"
        (src / "deal-a").mkdir(parents=True)
        _write_rtf(src / "deal-a" / "v1.rtf", text="stand-alone")
        stage(src, tmp_path / "out", copy_files=True)
        shutil.rmtree(src)
        staged_file = next((tmp_path / "out" / "deal-a").glob("01__*"))
        assert "stand-alone" in staged_file.read_text(encoding="utf-8")

    def test_copy_flag_clm_nested_layout(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        (src / "deal-a" / "Versions").mkdir(parents=True)
        _write_rtf(src / "deal-a" / "Versions" / "v1.rtf")
        (src / "deal-a" / "EXECUTED_deal-a.pdf").write_bytes(b"%PDF-1.4 stub")
        stage(src, tmp_path / "out", copy_files=True)
        for staged_file in (tmp_path / "out" / "deal-a").glob("*"):
            if staged_file.name != "hints.yaml":
                assert not staged_file.is_symlink()

    def test_copy_flag_manifest_layout(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        docs = src / "docs" / "deal-a"
        docs.mkdir(parents=True)
        _write_rtf(docs / "v1.rtf")
        (src / "manifest.jsonl").write_text(
            json.dumps(
                {
                    "folder": "deal-a",
                    "filename_on_disk": "docs/deal-a/v1.rtf",
                    "versionNumber": 1,
                    "original_filename": "draft.rtf",
                    "status": "DRAFT",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        stage(src, tmp_path / "out", copy_files=True)
        staged_file = next((tmp_path / "out" / "deal-a").glob("01__*"))
        assert not staged_file.is_symlink()


# ---------------------------------------------------------------------------
# scaffold_config
# ---------------------------------------------------------------------------


class TestScaffoldConfig:
    def test_writes_playbook_config_yaml(self, tmp_path: Path) -> None:
        """Scaffolded config must use the canonical filename (issue #130):
        every other CLI command / doc references ``playbook.config.yaml``,
        not ``config.yaml``.
        """
        src = tmp_path / "my-agreement"
        src.mkdir()
        out = tmp_path / "out"
        scaffold_config(src, out)
        assert (out / "playbook.config.yaml").is_file()
        assert not (out / "config.yaml").exists()

    def test_id_is_valid_slug(self, tmp_path: Path) -> None:
        src = tmp_path / "My Agreement Type"
        src.mkdir()
        out = tmp_path / "out"
        skeleton = scaffold_config(src, out)
        slug = skeleton["agreement_type"]["id"]
        import re  # noqa: PLC0415

        assert re.match(r"^[a-z0-9-]+$", slug), f"id not a valid slug: {slug!r}"

    def test_derived_agreement_type_is_flagged_as_inferred(self, tmp_path: Path) -> None:
        """The id is slugged from the folder name, and that is how a real
        playbook got silently re-branded: a corpus re-staged from a renamed
        directory produced a new `agreement_type.id`, fail-closing every
        consumer bound to the old one. The scaffolder may still infer it --
        it must not present the guess as a settled decision."""
        src = tmp_path / "Educational Institution Affiliation"
        src.mkdir()
        out = tmp_path / "out"
        scaffold_config(src, out)
        text = (out / "playbook.config.yaml").read_text(encoding="utf-8")

        # Split on the real mapping key (column 0), not the string --
        # the guidance comment above it says "agreement_type:" too.
        header = text.split("\nagreement_type:", 1)[0]
        assert "INFERRED from the source directory name" in header
        # Name the downstream blast radius, not just "check this".
        assert "cross-tool key" in header
        assert "registry" in header

    def test_description_and_aliases_have_a_commented_channel(self, tmp_path: Path) -> None:
        """A hand-written config carried `description` and `aliases: [<key>]`;
        regenerating it through `stage` dropped both, because the scaffolder
        had no way to express them. Offer them as comments -- fabricating
        values would be worse, staying silent is how they got lost."""
        src = tmp_path / "my-agreement"
        src.mkdir()
        out = tmp_path / "out"
        skeleton = scaffold_config(src, out)
        text = (out / "playbook.config.yaml").read_text(encoding="utf-8")

        assert "# description: >" in text
        assert "# aliases:" in text
        # Comments only: neither is derivable, so neither may be emitted as
        # an active (and therefore fabricated) value.
        assert "description" not in skeleton["agreement_type"]
        assert "aliases" not in skeleton["agreement_type"]

    def test_scaffolded_yaml_still_parses_to_the_skeleton(self, tmp_path: Path) -> None:
        """Guard for the comment injection above: the guidance is spliced
        into dumped text, so a malformed splice would produce a file that
        reads well and no longer loads."""
        import yaml  # noqa: PLC0415

        src = tmp_path / "Educational Institution Affiliation"
        src.mkdir()
        out = tmp_path / "out"
        skeleton = scaffold_config(src, out)
        parsed = yaml.safe_load((out / "playbook.config.yaml").read_text(encoding="utf-8"))

        assert parsed == skeleton
        assert parsed["agreement_type"]["id"] == "educational-institution-affiliation"

    def test_template_detected_when_present(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        src.mkdir()
        _write_rtf(src / "template_v1.rtf")
        skeleton = scaffold_config(src, tmp_path / "out")
        assert skeleton["baseline"]["template"] == "template_v1.rtf"

    def test_template_null_when_absent(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        src.mkdir()
        skeleton = scaffold_config(src, tmp_path / "out")
        assert skeleton["baseline"]["template"] is None

    def test_taxonomy_placeholder_present(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        src.mkdir()
        skeleton = scaffold_config(src, tmp_path / "out")
        assert skeleton["taxonomy"] == "FILL_IN_TAXONOMY_PATH"

    @pytest.mark.parametrize(
        ("folder", "expected"),
        [
            ("nda-corpus", "builtin:nda.yaml"),
            ("Mutual NDA", "builtin:nda.yaml"),
            ("Non-Disclosure", "builtin:nda.yaml"),
            ("affiliation_agreements", "builtin:affiliation-agreement.yaml"),
            ("vendor-msa", "FILL_IN_TAXONOMY_PATH"),
            ("standard-dental", "FILL_IN_TAXONOMY_PATH"),
        ],
    )
    def test_taxonomy_suggested_only_when_the_folder_name_says_so(
        self, tmp_path: Path, folder: str, expected: str
    ) -> None:
        """QA-2026-11-03 #13: a clear name picks a bundled taxonomy (which loads);
        anything else stays the placeholder; the file lists the bundled choices."""
        src = tmp_path / folder
        src.mkdir()
        out = tmp_path / "out"
        skeleton = scaffold_config(src, out)
        assert skeleton["taxonomy"] == expected
        assert "induce-taxonomy" in (out / "playbook.config.yaml").read_text(encoding="utf-8")

    def test_our_party_aliases_empty_list(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        src.mkdir()
        skeleton = scaffold_config(src, tmp_path / "out")
        assert skeleton["provenance"]["our_party_aliases"] == []

    def test_roundtrip_yaml_is_parseable(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        src.mkdir()
        out = tmp_path / "out"
        scaffold_config(src, out)
        raw = yaml.safe_load((out / "playbook.config.yaml").read_text(encoding="utf-8"))
        assert isinstance(raw, dict)
        assert "agreement_type" in raw
        assert "baseline" in raw
        assert "taxonomy" in raw
        assert "provenance" in raw

    def test_perspective_example_is_agreement_type_neutral(self, tmp_path: Path) -> None:
        """Issue #107: the commented ``counterparty_type`` example must not
        hardcode an education-flavored value — the engine's skeleton is
        agreement-type-neutral by default."""
        src = tmp_path / "src"
        src.mkdir()
        out = tmp_path / "out"
        scaffold_config(src, out)
        text = (out / "playbook.config.yaml").read_text(encoding="utf-8")
        assert "Educational Institution" not in text
        assert '"Customer"' in text


# ---------------------------------------------------------------------------
# Integration: stage output passes lint-corpus
# ---------------------------------------------------------------------------


class TestStagedOutputLintClean:
    """staged flat fixture → playbook lint-corpus reports no errors."""

    def test_flat_fixture_lint_clean(self, tmp_path: Path) -> None:
        result = stage(FIXTURES / "flat-corpus", tmp_path / "out")
        assert result.agreement_count > 0
        runner = CliRunner()
        invocation = runner.invoke(cli, ["lint-corpus", str(tmp_path / "out")])
        assert invocation.exit_code == 0, invocation.output

    def test_clm_nested_fixture_lint_clean(self, tmp_path: Path) -> None:
        result = stage(FIXTURES / "clm-nested-corpus", tmp_path / "out")
        assert result.agreement_count > 0
        runner = CliRunner()
        invocation = runner.invoke(cli, ["lint-corpus", str(tmp_path / "out")])
        assert invocation.exit_code == 0, invocation.output

    def test_manifest_fixture_lint_clean(self, tmp_path: Path) -> None:
        src = FIXTURES / "manifest-corpus"
        result = stage(src, tmp_path / "out", docs_path=src)
        assert result.agreement_count > 0
        runner = CliRunner()
        invocation = runner.invoke(cli, ["lint-corpus", str(tmp_path / "out")])
        assert invocation.exit_code == 0, invocation.output


# ---------------------------------------------------------------------------
# CLI: playbook stage
# ---------------------------------------------------------------------------


class TestStageCLI:
    def test_stage_cmd_flat_exits_zero(self, tmp_path: Path) -> None:
        runner = CliRunner()
        result = runner.invoke(
            cli,
            ["stage", str(FIXTURES / "flat-corpus"), "--out", str(tmp_path / "out")],
        )
        assert result.exit_code == 0, result.output
        assert "OK" in result.output

    def test_stage_cmd_creates_config_skeleton(self, tmp_path: Path) -> None:
        runner = CliRunner()
        out = tmp_path / "out"
        runner.invoke(cli, ["stage", str(FIXTURES / "flat-corpus"), "--out", str(out)])
        assert (out / "playbook.config.yaml").is_file()

    def test_stage_cmd_reports_layout(self, tmp_path: Path) -> None:
        runner = CliRunner()
        result = runner.invoke(
            cli,
            ["stage", str(FIXTURES / "clm-nested-corpus"), "--out", str(tmp_path / "out")],
        )
        assert "clm_nested" in result.output

    def test_stage_cmd_nonexistent_src_fails(self, tmp_path: Path) -> None:
        runner = CliRunner()
        result = runner.invoke(cli, ["stage", str(tmp_path / "no-such-dir")])
        assert result.exit_code != 0

    def test_stage_cmd_copy_flag_creates_real_files(self, tmp_path: Path) -> None:
        runner = CliRunner()
        out = tmp_path / "out"
        result = runner.invoke(
            cli,
            ["stage", str(FIXTURES / "flat-corpus"), "--out", str(out), "--copy"],
        )
        assert result.exit_code == 0, result.output
        staged_file = next((out / "deal-alpha").glob("01__*"))
        assert not staged_file.is_symlink()

    def test_stage_cmd_out_equal_to_src_refuses(self, tmp_path: Path) -> None:
        """issue #248: `--out` pointed at SRC_DIR must refuse, not rmtree it."""
        src = tmp_path / "corpus"
        (src / "deal-a").mkdir(parents=True)
        _write_rtf(src / "deal-a" / "v1.rtf")

        runner = CliRunner()
        result = runner.invoke(cli, ["stage", str(src), "--out", str(src)])

        assert result.exit_code != 0
        assert "ERROR" in result.output
        assert (src / "deal-a" / "v1.rtf").exists()

    def test_stage_cmd_out_unrelated_dir_with_file_refuses(self, tmp_path: Path) -> None:
        """issue #248: an unrelated, non-empty `--out` must refuse rather than
        be silently rmtree'd — and the file it contained must survive."""
        out = tmp_path / "dir_with_a_file"
        out.mkdir()
        (out / "important.txt").write_text("keep me", encoding="utf-8")

        runner = CliRunner()
        result = runner.invoke(
            cli,
            ["stage", str(FIXTURES / "flat-corpus"), "--out", str(out)],
        )

        assert result.exit_code != 0
        assert "ERROR" in result.output
        assert (out / "important.txt").read_text(encoding="utf-8") == "keep me"

    def test_stage_cmd_plan_only_then_plan_succeeds(self, tmp_path: Path) -> None:
        """issue #248 (fix round 1): the documented two-step workflow —
        `--plan-only` to write staging_plan.json, then `--plan
        staging_plan.json` against the *same* `--out` — must stay green.
        `--plan-only` must leave the staging marker behind so the follow-up
        `--plan` run recognizes *out* as legitimate re-staging rather than an
        unrelated non-staging directory."""
        src = tmp_path / "unknown-corpus"
        _scrambled_unknown_corpus(src)
        out = tmp_path / "out"
        runner = CliRunner()

        plan_only_result = runner.invoke(
            cli,
            ["stage", str(src), "--out", str(out), "--plan-only"],
        )
        assert plan_only_result.exit_code == 0, plan_only_result.output
        plan_file = out / "staging_plan.json"
        assert plan_file.is_file()
        plan = json.loads(plan_file.read_text(encoding="utf-8"))
        assert len(plan["deals"]) == 1, plan  # doc_001/doc_002 should cluster as one deal

        plan_result = runner.invoke(
            cli,
            ["stage", str(src), "--out", str(out), "--plan", str(plan_file)],
        )
        assert plan_result.exit_code == 0, plan_result.output
        assert "OK" in plan_result.output
        agreement_dirs = [p for p in out.iterdir() if p.is_dir()]
        assert len(agreement_dirs) == 1
        assert sorted(p.name for p in agreement_dirs[0].glob("*__*")) == [
            "01__doc_001.rtf",
            "02__doc_002.rtf",
        ]

    def test_stage_cmd_plan_preserves_hand_edited_plan_file(self, tmp_path: Path) -> None:
        """issue #36: `--plan` used to rmtree `dest` (via
        execute_staging_plan -> _recreate_out_dir) without re-persisting the
        plan, silently deleting the very staging_plan.json the user had just
        hand-reviewed/edited at `--plan-only`'s default dest, and breaking any
        re-run of the exact `stage --plan DEST/staging_plan.json` command this
        tool prints. The executed plan must survive at the same path,
        unchanged from what was executed."""
        src = tmp_path / "unknown-corpus"
        _scrambled_unknown_corpus(src)
        out = tmp_path / "out"
        runner = CliRunner()

        plan_only_result = runner.invoke(
            cli,
            ["stage", str(src), "--out", str(out), "--plan-only"],
        )
        assert plan_only_result.exit_code == 0, plan_only_result.output
        plan_file = out / "staging_plan.json"
        assert plan_file.is_file()

        # Simulate the human hand-editing the plan before executing it.
        edited_plan = json.loads(plan_file.read_text(encoding="utf-8"))
        edited_plan["deals"][0]["deal_id"] = "hand-edited-deal"
        plan_file.write_text(json.dumps(edited_plan, indent=2), encoding="utf-8")

        plan_result = runner.invoke(
            cli,
            ["stage", str(src), "--out", str(out), "--plan", str(plan_file)],
        )
        assert plan_result.exit_code == 0, plan_result.output

        # The plan file must still exist at the same path (not deleted by the
        # out_dir rmtree) and must equal what was actually executed.
        assert plan_file.is_file(), "hand-edited staging_plan.json was deleted by --plan execution"
        assert json.loads(plan_file.read_text(encoding="utf-8")) == edited_plan
        assert (out / "hand-edited-deal").is_dir()

        # Re-running the exact command the tool prints must keep working —
        # this is exactly the workflow the CLI's own --plan-only output tells
        # the user to follow.
        rerun_result = runner.invoke(
            cli,
            ["stage", str(src), "--out", str(out), "--plan", str(plan_file)],
        )
        assert rerun_result.exit_code == 0, rerun_result.output

    def test_stage_cmd_plan_only_out_equal_to_src_refuses(self, tmp_path: Path) -> None:
        """issue #248 (fix round 1): `--plan-only` must not write into SRC_DIR —
        the overlap guard applies to it too, not just the destructive path."""
        src = tmp_path / "corpus"
        (src / "deal-a").mkdir(parents=True)
        _write_rtf(src / "deal-a" / "v1.rtf")

        runner = CliRunner()
        result = runner.invoke(cli, ["stage", str(src), "--out", str(src), "--plan-only"])

        assert result.exit_code != 0
        assert "ERROR" in result.output
        assert not (src / "staging_plan.json").exists()

    def test_stage_cmd_from_plan_behaves_identically_to_plan(self, tmp_path: Path) -> None:
        """issue #76: `--from-plan` is the preferred spelling for the execute
        option and must behave identically to the deprecated `--plan` alias
        (same flag name as `judge --plan`, which means dry-run there — the
        naming collision is confusing even though this option's semantics are
        unchanged). Execute the same plan file via both spellings into
        separate --out dirs and assert the resulting staged trees match."""
        src = tmp_path / "unknown-corpus"
        _scrambled_unknown_corpus(src)
        plan_dir = tmp_path / "plan-only-out"
        runner = CliRunner()

        plan_only_result = runner.invoke(
            cli,
            ["stage", str(src), "--out", str(plan_dir), "--plan-only"],
        )
        assert plan_only_result.exit_code == 0, plan_only_result.output
        plan_file = plan_dir / "staging_plan.json"
        assert plan_file.is_file()

        out_from_plan = tmp_path / "out-from-plan"
        from_plan_result = runner.invoke(
            cli,
            ["stage", str(src), "--out", str(out_from_plan), "--from-plan", str(plan_file)],
        )
        assert from_plan_result.exit_code == 0, from_plan_result.output
        assert "OK" in from_plan_result.output

        out_plan = tmp_path / "out-plan"
        plan_result = runner.invoke(
            cli,
            ["stage", str(src), "--out", str(out_plan), "--plan", str(plan_file)],
        )
        assert plan_result.exit_code == 0, plan_result.output
        assert "OK" in plan_result.output

        def _agreement_files(out_dir: Path) -> list[str]:
            agreement_dirs = [p for p in out_dir.iterdir() if p.is_dir()]
            assert len(agreement_dirs) == 1
            return sorted(p.name for p in agreement_dirs[0].glob("*__*"))

        expected_files = ["01__doc_001.rtf", "02__doc_002.rtf"]
        assert _agreement_files(out_from_plan) == expected_files
        assert _agreement_files(out_plan) == expected_files

    def test_stage_help_shows_from_plan_and_plan(self) -> None:
        """issue #76: --help must document both the preferred `--from-plan`
        spelling and the deprecated `--plan` alias."""
        runner = CliRunner()
        result = runner.invoke(cli, ["stage", "--help"])
        assert result.exit_code == 0
        assert "--from-plan, --plan" in result.output


# ---------------------------------------------------------------------------
# Default staging output path (issue #135)
# ---------------------------------------------------------------------------
#
# The default used to be /tmp/pbe-staging — world-readable, so any local user
# could enumerate staged corpus entries (even as symlinks, filenames alone can
# leak information). It must default to a user-owned path instead.


class TestDefaultStagingRoot:
    def test_default_staging_root_not_under_tmp(self) -> None:
        assert "/tmp" not in str(DEFAULT_STAGING_ROOT), (
            f"DEFAULT_STAGING_ROOT must not be under world-readable /tmp: {DEFAULT_STAGING_ROOT}"
        )

    def test_default_staging_root_under_user_home(self) -> None:
        assert str(DEFAULT_STAGING_ROOT).startswith(str(Path.home())), (
            "DEFAULT_STAGING_ROOT must be a user-owned path under the home directory, "
            f"got: {DEFAULT_STAGING_ROOT}"
        )

    def test_stage_cmd_without_out_uses_default_staging_root(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``playbook stage`` with no ``--out`` stages under DEFAULT_STAGING_ROOT.

        Patches the constant to a tmp_path so the test never touches the real
        user home directory.
        """
        import playbook_engine.staging as staging_module

        fake_root = tmp_path / "fake-cache" / "playbook-engine" / "staging"
        monkeypatch.setattr(staging_module, "DEFAULT_STAGING_ROOT", fake_root)

        runner = CliRunner()
        result = runner.invoke(cli, ["stage", str(FIXTURES / "flat-corpus")])
        assert result.exit_code == 0, result.output

        staged = fake_root / "flat-corpus"
        assert staged.is_dir()
        assert (staged / "playbook.config.yaml").is_file()
