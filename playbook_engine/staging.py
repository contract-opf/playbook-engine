"""Generalized corpus staging — ``playbook stage``.

Detects the directory layout of a source corpus, flattens each negotiation
trail into the flat ``<agreement>/<NN>__<name>`` layout the engine walker
expects, and scaffolds per-agreement ``hints.yaml`` plus a top-level
``playbook.config.yaml`` skeleton.

Generalizes an earlier corpus-specific staging script so the skill can
be pointed at an arbitrary corpus directory.

Layout detection:
  ``flat``        — ``<agreement>/<version-files>`` with no ``Versions/`` sub-folder.
  ``clm_nested``  — per-agreement ``Versions/`` sub-folder (CLM export style);
                    optional top-level ``EXECUTED_*.pdf`` for the signed copy.
  ``manifest``    — a ``manifest.jsonl`` is present at the corpus root; fields:
                    ``folder``, ``filename_on_disk``, ``versionNumber``,
                    ``original_filename``, ``status`` (``EXECUTED`` = signed copy).

Security: no real agreement content is stored here.
All corpus content is accessed read-only from caller-supplied paths at runtime.
Staging writes only to ``out_dir`` (default ``DEFAULT_STAGING_ROOT/<name>``, a
user-owned cache directory rather than the world-readable ``/tmp`` — see
issue #135; real corpus content, even as symlinks, should not land somewhere
other local users can enumerate).

By default, version files are placed as REAL COPIES of the source files, so
the staged tree is self-contained and survives crossing a filesystem
boundary — in particular ``docker run -v "$CORPUS:/work/corpus:ro"``, the
documented primary workflow. Copying is the default because the failure mode
of the alternative is silent: absolute symlinks carry *host* paths, every one
of them dangles inside a container, and a dangling symlink is invisible to
``Path.is_file()`` — so the whole corpus reads as "no supported files found"
rather than as a staging problem (issues #130, #121).

Pass ``copy_files=False`` (CLI: ``stage --symlink``) to opt back into absolute
symlinks when the staged tree will only ever be read on this same host and
duplication is unwelcome.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypedDict

from playbook_engine.filename_order import seed_version_order

_SUPPORTED = frozenset({".rtf", ".docx", ".pdf"})

# Default staging root — user-owned cache dir, not world-readable /tmp
# (issue #135: /tmp/pbe-staging let any local user enumerate staged corpus
# entries). Overridable per-invocation via ``playbook stage --out``.
DEFAULT_STAGING_ROOT = Path.home() / ".cache" / "playbook-engine" / "staging"

# Sentinel written to the root of every staging output. Its presence is how
# _recreate_out_dir distinguishes "a previous staging run I'm safe to
# rmtree-and-replace" from "some unrelated directory the user pointed --out
# at by mistake" (issue #248).
_STAGING_MARKER = ".playbook-staging"

# Filename-cue signed detection is advisory scaffolding only (CORPUS-LAYOUT.md
# promises the engine never trusts filenames for anything load-bearing;
# ``detect_signed`` — content-based — is the real source of truth). Tokenize
# on non-alphanumeric separators so "v2_signed_final" still matches on the
# whole word "signed", but a *negation* token anywhere in the stem vetoes the
# match outright — this is what keeps "unsigned-execution-copy" (contains the
# substring "signed" inside "unsigned") and "draft-to-be-signed" (a draft that
# is not yet signed) from hijacking the signed anchor. See issue #96.
_SIGNED_TOKENS = frozenset({"signed", "executed"})
_NEGATION_TOKENS = frozenset(
    {"unsigned", "unexecuted", "draft", "pending", "redline", "unsign", "unexecute"}
)
_NEGATION_PHRASES = (
    ("to", "be", "signed"),
    ("to", "be", "executed"),
)


def _looks_signed(stem: str) -> bool:
    """Return True iff *stem* carries an unambiguous "this is the signed copy" cue.

    Advisory only — a filename match here just seeds staging's ``hints.yaml``;
    it is never a substitute for content-based ``detect_signed``.
    """
    tokens = [t for t in re.split(r"[^a-z0-9]+", stem.lower()) if t]
    token_set = set(tokens)
    if token_set & _NEGATION_TOKENS:
        return False
    for phrase in _NEGATION_PHRASES:
        n = len(phrase)
        if any(tuple(tokens[i : i + n]) == phrase for i in range(len(tokens) - n + 1)):
            return False
    return bool(token_set & _SIGNED_TOKENS)


class _ManifestRecord(TypedDict, total=False):
    """One line from a manifest.jsonl file."""

    folder: str
    filename_on_disk: str
    versionNumber: int
    original_filename: str
    status: str


LayoutKind = Literal["flat", "clm_nested", "manifest", "unknown"]


class UnknownLayoutError(ValueError):
    """Raised by :func:`stage` when *src_dir*'s layout cannot be determined.

    Unlike the three known layouts, an ``"unknown"`` corpus (see
    :func:`detect_layout`) cannot be staged directly — silently guessing
    would risk mis-grouping or mis-ordering a negotiation trail with no
    signal the caller could catch (issue #186: today's fallback-to-``flat``
    is exactly that silent-misdetection bug). Callers must go through the
    propose-then-execute path instead: ``playbook stage --plan-only`` writes
    a ``staging_plan.json`` for review (:func:`playbook_engine.intake_plan.
    build_staging_plan`), then ``playbook stage --plan staging_plan.json``
    executes it (:func:`playbook_engine.intake_plan.execute_staging_plan`).
    """


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass
class StagingResult:
    """Summary of a completed staging run.

    Attributes:
        out_dir:        Absolute path to the staging output directory.
        layout:         Detected source layout kind.
        staged_count:   Total number of version files placed (copies, or
                        symlinks under ``copy_files=False``).
        agreement_count: Number of agreement folders written.
        missing:        Source files present in the manifest but not on disk.
    """

    out_dir: Path
    layout: LayoutKind
    staged_count: int
    agreement_count: int
    missing: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Layout detection
# ---------------------------------------------------------------------------


def detect_layout(src_dir: Path) -> LayoutKind:
    """Detect the directory layout of *src_dir*.

    Rules (applied in order):
    1. ``"manifest"``   — a ``manifest.jsonl`` file exists at *src_dir*.
    2. ``"clm_nested"`` — at least one direct child directory contains a
                          ``Versions/`` sub-folder.
    3. ``"flat"``       — at least one direct child directory itself directly
                          contains supported version files (``<agreement>/
                          <version-files>``).
    4. ``"unknown"``    — none of the above match confidently: e.g. loose
                          files sitting directly at *src_dir* root (no
                          per-agreement subfolders at all), or an ad-hoc tree
                          (email-export folders, mixed naming) that doesn't
                          encode the negotiation structure in its paths.
                          Previously this fell through to ``"flat"`` by
                          default, which silently mis-staged corpora with no
                          real layout (issue #186) — callers must route
                          ``"unknown"`` through the propose-then-execute path
                          (see :class:`UnknownLayoutError`) instead.

    Args:
        src_dir: Root corpus directory to inspect.

    Returns:
        One of ``"manifest"``, ``"clm_nested"``, ``"flat"``, or ``"unknown"``.
    """
    if (src_dir / "manifest.jsonl").exists():
        return "manifest"

    subdirs = [c for c in src_dir.iterdir() if c.is_dir() and not c.name.startswith(".")]

    for child in subdirs:
        if (child / "Versions").is_dir():
            return "clm_nested"

    for child in subdirs:
        if any(p.is_file() and p.suffix.lower() in _SUPPORTED for p in child.iterdir()):
            return "flat"

    return "unknown"


# ---------------------------------------------------------------------------
# Minimal YAML string quoting helper
# ---------------------------------------------------------------------------


def _q(s: str) -> str:
    """Minimally quote a string for YAML (double-quoted form)."""
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _place(src: Path, dest: Path, *, copy_files: bool) -> None:
    """Place *src* at *dest* — a real copy if *copy_files*, else an absolute symlink.

    Real copies are the default (``copy_files=True`` at every public entry
    point) because they make the staged output self-contained, so it survives
    crossing a filesystem/mount boundary such as a read-only container bind
    mount (issue #130). ``copy_files=False`` writes absolute symlinks — cheap
    and duplication-free, but valid only on the host that staged them.
    """
    if copy_files:
        shutil.copy2(src, dest)
    else:
        os.symlink(src.resolve(), dest)


# ---------------------------------------------------------------------------
# Stage
# ---------------------------------------------------------------------------


def _check_no_overlap(src_dir: Path, out_dir: Path) -> None:
    """Raise if *out_dir* is *src_dir*, or one is an ancestor of the other.

    Resolved, so this also catches symlinks and relative-path tricks.
    Without this, ``playbook stage corpus --out corpus`` (or ``--out ..``)
    could irreversibly delete (or write into) the source corpus itself.
    """
    src_resolved = src_dir.resolve()
    out_resolved = out_dir.resolve()
    if (
        out_resolved == src_resolved
        or out_resolved in src_resolved.parents
        or src_resolved in out_resolved.parents
    ):
        raise ValueError(f"refusing to stage: --out {out_dir} overlaps the source corpus {src_dir}")


def _recreate_out_dir(src_dir: Path, out_dir: Path) -> None:
    """Wipe and recreate *out_dir* for a fresh staging run — guarded (issue #248).

    Two independent guards, both fail-closed:

    1. **Overlap.** See :func:`_check_no_overlap`.
    2. **Unrelated directory.** If *out_dir* already exists, is non-empty,
       and does *not* carry the ``.playbook-staging`` marker this function
       (and :func:`ensure_staging_dest`) writes, refuse rather than assume
       it's safe to wipe — it may be a directory of unrelated user files
       that merely happens to share the ``--out`` path.

    Legitimate re-staging (an *out_dir* previously produced by this same
    function, or by a prior ``--plan-only`` run against the same path) is
    unaffected: it carries the marker, so it's recreated as before.
    """
    _check_no_overlap(src_dir, out_dir)

    if out_dir.exists():
        if any(out_dir.iterdir()) and not (out_dir / _STAGING_MARKER).exists():
            raise ValueError(
                f"refusing to delete non-staging directory {out_dir}; "
                "remove it yourself or choose another --out"
            )
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    (out_dir / _STAGING_MARKER).write_text("", encoding="utf-8")


def ensure_staging_dest(src_dir: Path, out_dir: Path) -> None:
    """Prepare *out_dir* for a non-destructive write (``playbook stage --plan-only``).

    Unlike :func:`_recreate_out_dir`, this never wipes an existing
    directory — ``--plan-only`` only ever adds a ``staging_plan.json`` file
    on top of whatever is already there, so there's nothing to recreate.
    It still enforces both issue #248 guards up front:

    1. **Overlap.** See :func:`_check_no_overlap` — refuses ``--out`` paths
       that are, or contain, or are contained by, *src_dir* (so ``--plan-only``
       can never write ``staging_plan.json`` into the source corpus).
    2. **Unrelated directory.** Refuses to write into an existing, non-empty
       *out_dir* that isn't itself a previous staging output.

    Writes the ``.playbook-staging`` marker into *out_dir* so that a
    follow-up ``playbook stage --out <same dir> --plan staging_plan.json``
    is recognized by :func:`_recreate_out_dir` as legitimate re-staging
    rather than an unrelated directory.
    """
    _check_no_overlap(src_dir, out_dir)
    if out_dir.exists() and any(out_dir.iterdir()) and not (out_dir / _STAGING_MARKER).exists():
        raise ValueError(
            f"refusing to write into non-staging directory {out_dir}; "
            "remove it yourself or choose another --out"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / _STAGING_MARKER).write_text("", encoding="utf-8")


def stage(
    src_dir: Path,
    out_dir: Path,
    *,
    manifest_path: Path | None = None,
    docs_path: Path | None = None,
    copy_files: bool = True,
) -> StagingResult:
    """Flatten *src_dir* into *out_dir* using the detected layout.

    For every agreement found in *src_dir* the output layout is::

        out_dir/
          <agreement>/
            01__<original_name>.docx   (symlink → src, or a real copy)
            02__<original_name>.docx   (symlink → src, or a real copy)
            ...
            hints.yaml                 (order + signed_version)

    Args:
        src_dir:       Source corpus root.
        out_dir:       Destination directory.  Recreated on each call — refused
                       if it overlaps *src_dir*, or if it exists, is non-empty,
                       and isn't itself a previous staging output (issue #248).
        manifest_path: Override manifest file path (``manifest`` layout only).
                       Defaults to ``src_dir / "manifest.jsonl"``.
        docs_path:     Override base for resolving manifest ``filename_on_disk``
                       paths (``manifest`` layout only).  Defaults to ``src_dir``.
                       Each file is resolved against ``docs_path``, the corpus
                       root, and ``src_dir/docs`` (first existing match wins), so
                       both root-relative and docs/-relative manifests work.
        copy_files:    Write real file copies (the default). Set ``False`` to
                       write absolute symlinks instead — cheap and
                       duplication-free, but the staged tree then only works
                       on this host: symlink targets are host paths and dangle
                       the moment the tree crosses a filesystem boundary (e.g.
                       bind-mounted read-only into a container), where the
                       corpus silently reads as empty (issues #130, #121).

    Returns:
        :class:`StagingResult` with counts and missing-file details.

    Raises:
        UnknownLayoutError: *src_dir*'s layout could not be determined (see
            :func:`detect_layout`). Does not touch *out_dir* in this case.
        ValueError: *out_dir* overlaps *src_dir*, or *out_dir* exists,
            is non-empty, and is not itself a previous staging output
            (see :func:`_recreate_out_dir`). Does not touch *out_dir* in
            either case.
    """
    layout = detect_layout(src_dir)

    if layout == "unknown":
        raise UnknownLayoutError(
            f"{src_dir}: could not determine a known layout (no manifest.jsonl, "
            "no Versions/ nesting, no <agreement>/<version-files> subfolders). "
            "Run `playbook stage --plan-only` to write a staging_plan.json "
            "proposal for review, then `playbook stage --from-plan staging_plan.json` "
            "to execute it (pass any --prior-template FILE options on that "
            "--from-plan run; --plan-only does not take them)."
        )

    _recreate_out_dir(src_dir, out_dir)

    if layout == "manifest":
        return _stage_manifest(
            src_dir,
            out_dir,
            layout=layout,
            manifest_path=manifest_path or src_dir / "manifest.jsonl",
            docs_path=docs_path or src_dir,
            copy_files=copy_files,
        )
    if layout == "clm_nested":
        return _stage_clm_nested(src_dir, out_dir, layout=layout, copy_files=copy_files)
    return _stage_flat(src_dir, out_dir, layout=layout, copy_files=copy_files)


def _write_hints(dest: Path, order: list[str], signed: str | None) -> None:
    # Hints are matched against the engine's version_id, which is the file STEM
    # (no extension).  The staged symlinks carry extensions, so strip them here —
    # otherwise the order/signed_version hints never match a version and
    # signed-copy detection silently fails across the whole corpus.
    order_ids = [Path(n).stem for n in order]
    lines = "order:\n" + "".join(f"  - {_q(n)}\n" for n in order_ids)
    if signed:
        lines += f"signed_version: {_q(Path(signed).stem)}\n"
    (dest / "hints.yaml").write_text(lines, encoding="utf-8")


def _seed_order(paths: Iterable[Path]) -> list[Path]:
    """Seed order for one agreement's version files (``hints.yaml`` ``order``).

    The file with a signed cue in its name (``_looks_signed``) goes last; the
    rest are ordered by date in the name, then version token, then mtime, then
    natural sort — see :mod:`playbook_engine.filename_order`. Advisory only:
    ``order`` seeds the content-based ordering inference, it never decides it.
    """
    return seed_version_order(paths, is_signed=lambda p: _looks_signed(p.stem))


def _stage_flat(
    src_dir: Path, out_dir: Path, *, layout: LayoutKind, copy_files: bool = True
) -> StagingResult:
    """Stage a flat layout: ``<agreement>/<version-files>``."""
    staged = 0
    agreement_count = 0

    for doc_dir in sorted(
        d for d in src_dir.iterdir() if d.is_dir() and not d.name.startswith(".")
    ):
        version_files = _seed_order(
            p for p in doc_dir.iterdir() if p.is_file() and p.suffix.lower() in _SUPPORTED
        )
        if not version_files:
            continue

        dest = out_dir / doc_dir.name
        dest.mkdir()
        order: list[str] = []
        signed: str | None = None

        for i, src in enumerate(version_files, start=1):
            name = f"{i:02d}__{src.name}"
            _place(src, dest / name, copy_files=copy_files)
            order.append(name)
            # Flat layout: whole-word "signed"/"executed" cue, minus negations
            # (see ``_looks_signed`` — advisory only, never a hard trust of
            # the filename).
            if _looks_signed(src.stem):
                signed = name
            staged += 1

        _write_hints(dest, order, signed)
        agreement_count += 1

    return StagingResult(
        out_dir=out_dir,
        layout=layout,
        staged_count=staged,
        agreement_count=agreement_count,
    )


def _stage_clm_nested(
    src_dir: Path, out_dir: Path, *, layout: LayoutKind, copy_files: bool = True
) -> StagingResult:
    """Stage a CLM-nested layout: ``<agreement>/Versions/<files>`` + optional top-level ``EXECUTED_*.pdf``."""
    staged = 0
    agreement_count = 0

    for doc_dir in sorted(
        d for d in src_dir.iterdir() if d.is_dir() and not d.name.startswith(".")
    ):
        versions_dir = doc_dir / "Versions"
        if not versions_dir.is_dir():
            # Fall back: treat as flat agreement folder. Top-level EXECUTED_*.pdf
            # files are left to the sweep below, which appends them last —
            # listing them here too would stage each one twice.
            version_files = _seed_order(
                p
                for p in doc_dir.iterdir()
                if p.is_file()
                and p.suffix.lower() in _SUPPORTED
                and not (p.name.startswith("EXECUTED_") and p.suffix.lower() == ".pdf")
            )
        else:
            version_files = _seed_order(
                p for p in versions_dir.iterdir() if p.is_file() and p.suffix.lower() in _SUPPORTED
            )

        if not version_files:
            continue

        dest = out_dir / doc_dir.name
        dest.mkdir()
        order: list[str] = []
        signed: str | None = None

        for i, src in enumerate(version_files, start=1):
            name = f"{i:02d}__{src.name}"
            _place(src, dest / name, copy_files=copy_files)
            order.append(name)
            staged += 1

        # Check for top-level EXECUTED_*.pdf (signed copy outside Versions/)
        executed_files = seed_version_order(
            p
            for p in doc_dir.iterdir()
            if p.is_file() and p.name.startswith("EXECUTED_") and p.suffix.lower() == ".pdf"
        )
        for exec_src in executed_files:
            n = len(order) + 1
            name = f"{n:02d}__{exec_src.name}"
            _place(exec_src, dest / name, copy_files=copy_files)
            order.append(name)
            signed = name  # last EXECUTED wins
            staged += 1

        # Also detect signed from filename cues in Versions/ (advisory only —
        # see ``_looks_signed``).
        if signed is None:
            for entry_name in order:
                if _looks_signed(Path(entry_name).stem):
                    signed = entry_name

        _write_hints(dest, order, signed)
        agreement_count += 1

    return StagingResult(
        out_dir=out_dir,
        layout=layout,
        staged_count=staged,
        agreement_count=agreement_count,
    )


def _stage_manifest(
    src_dir: Path,
    out_dir: Path,
    *,
    layout: LayoutKind,
    manifest_path: Path,
    docs_path: Path,
    copy_files: bool = True,
) -> StagingResult:
    """Stage a manifest-driven layout (JSONL manifest).

    Each manifest line has: ``folder``, ``filename_on_disk``, ``versionNumber``,
    ``original_filename``, ``status`` (contains ``"EXECUTED"`` for signed copy).
    """
    by_folder: dict[str, list[_ManifestRecord]] = defaultdict(list)
    with manifest_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rec = json.loads(line)
                by_folder[rec["folder"]].append(rec)

    staged = 0
    missing: list[str] = []
    agreement_count = 0

    for folder, recs in sorted(by_folder.items()):
        recs.sort(key=lambda r: r["versionNumber"])
        dest = out_dir / folder
        dest.mkdir()
        order: list[str] = []
        signed: str | None = None

        for r in recs:
            filename = r["filename_on_disk"]
            nn = f"{r['versionNumber']:02d}"
            # ``filename_on_disk`` may be relative to the configured docs path,
            # the corpus root, or a ``docs/`` subdir.  Real CLM exports nest
            # agreements under ``docs/`` and omit that prefix from the manifest;
            # other manifests embed it.  Try each base, then fall back to an
            # ordinal-prefix glob within the candidate ``Versions/`` folders.
            bases = (docs_path, src_dir, src_dir / "docs")
            src: Path | None = None
            for base in bases:
                cand = base / filename
                if cand.exists():
                    src = cand
                    break
            if src is None:
                for base in bases:
                    vdir = (base / filename).parent
                    globbed = sorted(vdir.glob(f"{nn}_*")) if vdir.is_dir() else []
                    if len(globbed) == 1:
                        src = globbed[0]
                        break
            if src is None:
                missing.append(f"{docs_path / filename}  (glob {nn}_* -> 0)")
                continue

            name = f"{r['versionNumber']:02d}__{r['original_filename']}"
            _place(src, dest / name, copy_files=copy_files)
            order.append(name)
            if "EXECUTED" in (r.get("status") or ""):
                signed = name  # last EXECUTED wins (highest versionNumber)
            staged += 1

        if not order:
            dest.rmdir()
            continue

        _write_hints(dest, order, signed)
        agreement_count += 1

    return StagingResult(
        out_dir=out_dir,
        layout=layout,
        staged_count=staged,
        agreement_count=agreement_count,
        missing=missing,
    )


# ---------------------------------------------------------------------------
# Config scaffold
# ---------------------------------------------------------------------------


_CONFIG_FILENAME = "playbook.config.yaml"


_PRIOR_TEMPLATE_PREFIX_RE = re.compile(r"^prior[-_ ]?templates?[-_ ]*", re.IGNORECASE)


def _is_prior_template_name(path: Path) -> bool:
    """True for a root file named ``prior-template...`` (any of ``-``/``_``/space)."""
    return bool(_PRIOR_TEMPLATE_PREFIX_RE.match(path.stem))


def discover_prior_templates(src_dir: Path) -> list[Path]:
    """Older versions of our form dropped at *src_dir*'s root as ``prior-template*`` files.

    Sorted by name; only supported formats. This is the filename convention
    the setup step uses for "every older version you can find"; callers can
    also pass explicit paths (``playbook stage --prior-template``).
    """
    return sorted(
        c
        for c in src_dir.iterdir()
        if c.is_file() and c.suffix.lower() in _SUPPORTED and _is_prior_template_name(c)
    )


def _stage_prior_templates(prior_paths: list[Path], out_dir: Path) -> list[dict[str, str]]:
    """Copy each older form into *out_dir*'s root and return its config entries.

    The files sit beside the current template (as plain root files, never in a
    sub-folder -- a folder would be mined as a deal). Labels come from the
    file name (minus any ``prior-template`` prefix) and are made unique.
    """
    entries: list[dict[str, str]] = []
    seen_labels: set[str] = set()
    seen_dests: set[str] = set()
    for src in prior_paths:
        if not src.is_file():
            raise ValueError(f"prior template not found (or is not a file): {src}")
        if src.suffix.lower() not in _SUPPORTED:
            raise ValueError(
                f"prior template {src.name}: unsupported format "
                f"(use one of {', '.join(sorted(_SUPPORTED))})"
            )
        label = _PRIOR_TEMPLATE_PREFIX_RE.sub("", src.stem).strip(" -_") or src.stem
        base, n = label, 2
        # Unique on the label AND on the destination name: labels that differ
        # only in punctuation/spacing ("2019 form" / "2019_form") share a slug
        # and would otherwise overwrite each other's copy.
        while True:
            slug = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-") or "form"
            dest_name = f"prior-template--{slug}{src.suffix.lower()}"
            if label.casefold() not in seen_labels and dest_name not in seen_dests:
                break
            label = f"{base} ({n})"
            n += 1
        seen_labels.add(label.casefold())
        seen_dests.add(dest_name)
        shutil.copy2(src, out_dir / dest_name)
        entries.append({"path": dest_name, "label": label})
    return entries


_BUILTIN_TAXONOMY_BY_TOKEN: tuple[tuple[frozenset[str], str], ...] = (
    (frozenset({"nda", "ndas", "nondisclosure", "confidentiality"}), "builtin:nda.yaml"),
    (frozenset({"affiliation", "affiliations"}), "builtin:affiliation-agreement.yaml"),
)


def suggest_builtin_taxonomy(slug: str) -> str | None:
    """A bundled taxonomy the agreement-type *slug* clearly names, else ``None``.

    Conservative on purpose (QA-2026-11-03 #13): only an unmistakable word in the
    folder-derived slug (``nda``, ``affiliation``) picks one; anything else stays
    the placeholder so a human chooses, rather than silently mining with a
    vocabulary that does not fit the contract type.
    """
    parts = slug.split("-")
    tokens = set(parts) | {"".join(parts[i : i + 2]) for i in range(len(parts))}
    for words, builtin in _BUILTIN_TAXONOMY_BY_TOKEN:
        if tokens & words:
            return builtin
    return None


def scaffold_config(
    src_dir: Path, out_dir: Path, prior_templates: list[Path] | None = None
) -> dict[str, Any]:
    """Emit a ``playbook.config.yaml`` skeleton with required fields.

    Writes ``out_dir/playbook.config.yaml`` (the canonical config filename
    used throughout the CLI/docs — see issue #130) and returns the skeleton
    as a dict.

    Fields inferred:
    - ``agreement_type.id``  — slug derived from *src_dir* name
      (lower-cased, non-alphanumeric chars replaced with ``-``), emitted
      under a REAL yaml comment marking it as directory-derived. The id is
      the cross-tool key a consuming app binds on (OPF-SPEC §3.1), so a
      value that arrived by accident of a folder name is a liability:
      re-staging a corpus from a renamed directory silently re-brands the
      playbook and fail-closes every consumer bound to the old id. Flagged
      rather than blocked — the slug is still a fine starting point, it
      just has to be a decision.
    - ``agreement_type.name`` — title-cased version of the dir name.
    - ``agreement_type.description`` / ``aliases`` — commented-out
      placeholders. Both are schema-optional and neither is derivable, but
      a scaffolder that cannot express them at all is how they get dropped:
      a config regenerated by ``stage`` silently loses the description and
      the consuming app's dial key (``aliases``) that a hand-written config
      carried, with nothing in the diff to say so.
    - ``baseline.template``   — relative path to first ``*template*`` file
      found at *src_dir* root, or ``null``.
    - ``baseline.prior_templates`` — every older version of our form: the
      explicit *prior_templates* paths plus any ``prior-template*`` file at
      *src_dir* root. Each is copied into *out_dir* beside the current
      template (which is copied too, so the config's relative paths resolve
      in the staged tree) and listed as ``{path, label}``; in-use dates are
      added by hand. Omitted when none were supplied.
    - ``taxonomy``            — ``builtin:nda.yaml`` / ``builtin:affiliation-agreement.yaml``
      when the source folder's name says so (QA-2026-11-03 #13; the choice is
      shown in the file and printed for the human to confirm), otherwise the
      placeholder string ``"FILL_IN_TAXONOMY_PATH"``.
      Replace with a corpus-specific relative path, or ``builtin:<name>``
      to reference one of the engine's bundled taxonomies (resolved
      independent of this file's location — see ``config.py``).
    - ``provenance.our_party_aliases`` — empty list (for human to fill).
    - ``perspective`` — commented-out ``party``/``counterparty_type``
      placeholder block (issue #165). Left commented (not emitted as active
      config) because both fields are optional and neither has a safe
      default to fabricate: ``party`` normally defaults from
      ``provenance.our_party_aliases[0]`` once that's filled in, but
      ``counterparty_type`` has no derivable default at all.

    Args:
        src_dir: Source corpus root (used for name inference and template scan).
        out_dir: Destination directory where ``playbook.config.yaml`` is written.
        prior_templates: Extra older versions of our form to stage (see above).

    Returns:
        The skeleton dict (same content as the written YAML).
    """
    import re  # noqa: PLC0415

    dir_name = src_dir.name
    # slug: lowercase, replace non-alphanumeric with dash, collapse runs
    slug = re.sub(r"[^a-z0-9]+", "-", dir_name.lower()).strip("-")
    if not slug:
        slug = "agreement"

    # Title: replace separators with spaces
    title = re.sub(r"[-_]+", " ", dir_name).title()

    # Template: first *template* file at src_dir root (any supported ext)
    template_rel: str | None = None
    for candidate in sorted(src_dir.iterdir()):
        if (
            candidate.is_file()
            and "template" in candidate.name.lower()
            and candidate.suffix.lower() in _SUPPORTED
            and not _is_prior_template_name(candidate)
        ):
            template_rel = str(candidate.name)
            break

    # Older versions of our form: explicit paths first, then the root-file
    # convention, de-duplicated by resolved path.
    prior_sources: list[Path] = []
    for cand in prior_templates or []:
        if template_rel is not None and cand.resolve() == (src_dir / template_rel).resolve():
            raise ValueError(
                f"prior template {cand.name} is the current standard form "
                f"({template_rel}), not an older version of it"
            )
    for cand in [*(prior_templates or []), *discover_prior_templates(src_dir)]:
        if all(cand.resolve() != existing.resolve() for existing in prior_sources):
            prior_sources.append(cand)

    out_dir.mkdir(parents=True, exist_ok=True)
    if (
        template_rel is not None
        and (src_dir / template_rel).resolve() != (out_dir / template_rel).resolve()
    ):
        shutil.copy2(src_dir / template_rel, out_dir / template_rel)
    prior_entries = _stage_prior_templates(prior_sources, out_dir)

    baseline: dict[str, Any] = {"template": template_rel}
    if prior_entries:
        baseline["prior_templates"] = prior_entries

    skeleton: dict[str, Any] = {
        "agreement_type": {
            "id": slug,
            "name": title,
        },
        "baseline": baseline,
        "taxonomy": suggest_builtin_taxonomy(slug) or "FILL_IN_TAXONOMY_PATH",
        "provenance": {
            "our_party_aliases": [],
            "our_authors": [],
            # Known counterparty entity names to pseudonymize at ingest
            # (issue #153) — fill in from the corpus manifest/folder names,
            # same workflow as our_party_aliases above.
            "known_entities": [],
        },
    }

    import yaml  # noqa: PLC0415

    yaml_text = yaml.dump(skeleton, allow_unicode=True, sort_keys=False)
    # The agreement_type block is INFERRED from the source directory name --
    # say so in the file itself. `id` is the cross-tool key a consuming app
    # matches on (OPF-SPEC §3.1); a corpus re-staged from a renamed folder
    # otherwise re-brands the playbook silently and fail-closes every
    # consumer bound to the previous id.
    yaml_text = (
        "# agreement_type: INFERRED from the source directory name -- CHECK BOTH.\n"
        "#   `id` is the cross-tool key a consuming app binds on (OPF-SPEC §3.1).\n"
        "#   Changing it later breaks that bind, its registry entry, and any\n"
        "#   activated playbook row -- which must all change together. Pick the\n"
        "#   id deliberately now; do not inherit whatever the folder was called.\n" + yaml_text
    )
    # Inline guidance for the provenance lists must be REAL yaml comments —
    # a `#` comment on the Python dict above is dropped by yaml.dump, so a
    # first-timer sees only bare empty lists with no hint that leaving them
    # empty silently disables provenance detection + born-safe pseudonymization
    # (issue #182). Inject the guidance into the dumped text instead.
    # description/aliases: commented rather than emitted empty. Both are
    # schema-optional, neither is derivable from a directory listing, and an
    # empty `aliases: []` would look deliberate in a diff. Present as comments
    # so a config regenerated by `stage` shows what a hand-written one may
    # have carried, instead of dropping it with no trace.
    yaml_text = yaml_text.replace(
        "taxonomy:",
        "# taxonomy: the clause vocabulary. `builtin:nda.yaml`, `builtin:affiliation-agreement.yaml`,\n"
        "#   `builtin:general-commercial.yaml` and `builtin:cuad-base.yaml` (type-neutral) ship\n"
        "#   with the engine; or run `playbook induce-taxonomy` to derive one from the corpus.\n"
        "#   Confirm it fits this agreement type before mining.\n"
        "taxonomy:",
        1,
    )
    yaml_text = yaml_text.replace(
        "baseline:\n",
        "  # description: >\n"
        "  #   One or two lines on what this agreement type is and who signs it.\n"
        "  # aliases:            # other names this type is known by, e.g. a\n"
        "  #   - short-key       #   consuming app's own dial key. A consumer may\n"
        "  #                     #   bind on one of these instead of `id`.\n"
        "baseline:\n",
        1,
    )
    yaml_text = yaml_text.replace(
        "  our_party_aliases: []",
        "  our_party_aliases: []  # REQUIRED for provenance: every form of OUR\n"
        "  #   name in the recitals — legal entities + defined terms\n"
        "  #   (e.g. 'Acme Corp, LLC', 'Acme', 'Facility'). `mine` warns if none match.",
    )
    yaml_text = yaml_text.replace(
        "  our_authors: []",
        "  our_authors: []  # the PEOPLE on our side — names, initials, or\n"
        "  #   emails exactly as they appear in DOCX tracked-change metadata\n"
        "  #   (a different namespace from our_party_aliases above). Empty means\n"
        "  #   tracked-change attribution (proposed_by/moved_by) stays 'unknown'.",
    )
    yaml_text = yaml_text.replace(
        "  known_entities: []",
        "  known_entities: []  # counterparty names to pseudonymize at ingest\n"
        "  #   (born-safe, issue #153). Full legal name PLUS its abbreviation/acronym\n"
        "  #   (e.g. 'The Placeholder State University' AND 'PSU') — empty = NO\n"
        "  #   pseudonymization. Derive these from the corpus, not guesswork.",
    )
    # Older versions of our form: always shown, as an in-file reminder that
    # setup asks for them. A comment, not an empty `prior_templates: []`, so a
    # regenerated config does not look like a deliberate "none".
    if not prior_entries:
        yaml_text += (
            "\n"
            "# Optional: baseline.prior_templates — EVERY older version of our form you\n"
            "# can find, with rough in-use dates. It lets the playbook recognise our own\n"
            "# former wording in past deals. None is fine: it is then reconstructed from\n"
            "# the corpus. Put each file beside the current template.\n"
            "# baseline:\n"
            "#   prior_templates:\n"
            "#     - path: prior-template--2019-form.docx\n"
            '#       label: "2019 form"\n'
            "#       in_use_from: 2019        # optional: ISO date, YYYY-MM or a year\n"
            "#       in_use_until: 2021-06    # optional\n"
        )
    # extraction — commented, for the same reason as perspective below: there
    # is no value that is right for both runtimes. Left unset, `extractor`
    # defaults to "auto", which uses docling when it is on PATH and quietly
    # drops to the legacy adapters when it is not. That default is correct for
    # a host install and dangerous for a pipeline that assumes docling: it is
    # how a host that lost its docling binary between two runs produced a
    # silently degraded derivation with no announcement anywhere (issue #121).
    # Declaring `docling` converts that silent downgrade into a refusal to
    # start, which is what you want once you have decided which runtime you are
    # on — so the choice is spelled out here rather than left to be discovered.
    yaml_text += (
        "\n"
        "# Optional: extraction — which document extractor to use.\n"
        "#   (unset)  = 'auto': use docling if it is installed, otherwise fall\n"
        "#              back to the legacy adapters WITHOUT stopping. Fine on a\n"
        "#              host; means a missing docling degrades a run silently.\n"
        "#   docling  = require docling. `mine` refuses to start if it is not\n"
        "#              installed, instead of quietly producing worse output.\n"
        "#              Use this whenever you run in the project's Docker image.\n"
        "#   legacy   = deliberately use python-docx/pdfplumber/pandoc only.\n"
        "# extraction:\n"
        "#   extractor: docling\n"
    )

    # Issue #165: perspective — commented and blank, unlike the other
    # sections above, because it's the one block where filling in a
    # placeholder value would be worse than leaving it unset (neither field
    # may be fabricated; see EngineConfig.perspective / assemble_playbook).
    yaml_text += (
        "\n"
        '# Optional (issue #165): perspective — whose "us" this playbook is\n'
        "# reviewed as. Uncomment and fill in both fields to have the playbook\n"
        "# carry a top-level `perspective` block; `party` alone also defaults\n"
        "# from provenance.our_party_aliases[0] once that's filled in above.\n"
        "# perspective:\n"
        '#   party: ""              # our legal entity/party name\n'
        '#   counterparty_type: ""  # what the other side typically is,\n'
        '#                          # e.g. "Customer"\n'
    )

    (out_dir / _CONFIG_FILENAME).write_text(yaml_text, encoding="utf-8")

    return skeleton
