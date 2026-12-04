---
name: playbook-from-corpus
description: >-
  Use for any work on an OPF negotiation playbook — deriving one from a corpus of
  agreement files, OR authoring the Posture and Floor on a playbook that already
  exists. Use when the user has a folder of contracts and wants a
  playbook.opf.json with real semantics, acting as the LLM judge. Use when the
  user says "derive a playbook", "run the corpus pipeline", "mine and judge the
  corpus", or "produce the OPF playbook from agreements". ALSO use when the user
  says "run the posture interview", "author the posture", "add hard lines",
  "sign the floor", "my playbook has no posture", "update my playbook", or wants
  to climb the control ladder on an evidence-only playbook. Asks first whether
  this is a full derivation or an update to an existing out-dir, then walks only
  that route's steps and always ends by opening one tabbed index.html (the
  playbook plus an optional editor) and printing the toaster install steps.
---

# playbook-from-corpus

Orchestrates the full negotiation-playbook derivation from a raw corpus of
agreement files to a validated `playbook.opf.json`, with the agent acting as
the LLM judge throughout the judgment stages. The engine commands (built in
prior slices) do the work; this skill coordinates the ordered pipeline and
decision points.

---

## The standard flow (the same in the terminal and in the desktop app)

However this skill is invoked, a run has three beats. Nothing in them waits on
a human decision beyond the few clickable questions at the start: the engine
relies on model judgment throughout, and every manual step is **optional**.

**1. Opening — at most six lines, then ask.** Say what will happen and what you
need, in this shape (adapt the nouns, keep it this short):

> I'll turn your agreements into a negotiation playbook and open it in your
> browser when it is ready. Most of the run is unattended.
> I need four things: the **folder of agreements**, **your standard form** (if
> you have one), the **agreement type**, and **which party is "us"**.
> Everything after that is optional — you can review the model's judgments in
> the page, but nothing waits on it.

**2. Questions are buttons.** Every choice you ask for is a multiple-choice
question with the **recommended option first**. In Claude Code that is the
`AskUserQuestion` tool, which the desktop app renders as clickable buttons and
the terminal as a numbered pick list; its automatic "Other" choice is the
free-text escape — never remove it, and never tell the user to type where a
choice will do. Offer what you can see (folders under the current directory,
names found in the recitals) as the options. Ask in as few calls as possible,
and only what you cannot derive:

- first call: the **route** (Step 0 below), one question;
- second call (routes A and C): the **corpus folder**, **our standard form**
  (options: the template files you found, then "No standard form — build from
  the negotiated history") and the **agreement type** (the display name; offer
  the folder-name-derived guess first);
- straight after it, when they gave a standard form: **older versions of our
  form** (see "Interactive setup" below) — a normal setup step, not an extra;
- third call, after you have read the recitals ("Derive party names
  automatically", below): the **perspective party** — "which party is us?",
  with the candidate names you derived as the options, the most frequent first.
  The counterparty type and the alias lists you derive yourself and show for a
  single confirm only when you are not reasonably sure. A confirm is the same
  kind of question: **Looks right — go ahead (Recommended)** / **Something is
  off**.

**3. Closing — always, in this order** (Step 9 has the commands):

1. **Open** `<out>/index.html` in the user's default browser: `open` on macOS,
   `xdg-open` on Linux, `start` on Windows. When there is no display (a
   headless or remote shell), skip it and print a one-line note saying so.
2. **Print the absolute paths** of `playbook.opf.json` and of `index.html` (the
   host paths, not the container's `/work/out`).
3. **Print the toaster install steps**, from the engine's one constant:
   `playbook install-steps --file <absolute path of playbook.opf.json>`.
4. **One line**: reviewing the model's judgments, and editing the Posture and
   Floor text, in the page is optional — what was derived stands as it is.

If, before any of this, `<out>/overrides.json` exists, the user made edits in
the page: Step 9 folds them in first (`playbook apply-overrides`, every time the
file exists - it changes nothing once the edits are in effect).

---

## Before you start

You need:

1. A corpus directory following the layout in
   [`docs/QUICK-COMPILE.md`](../../../docs/QUICK-COMPILE.md) (one subfolder
   per agreement, all negotiation versions inside).
2. A `playbook.config.yaml` referencing your taxonomy YAML and, if available,
   a baseline template.
3. A designation of which party is "us" — the candidate names are derived
   automatically from the recitals (see "Derive party names automatically")
   and offered as the options of the perspective-party question; the corpus
   folder, standard form and agreement type are the other questions (see
   "The standard flow" above).

If the corpus has a nested layout (e.g. CLM export with `Versions/` subfolders),
run `playbook stage` first — it flattens the tree and writes `hints.yaml` files
derived from the export manifest.

---

## Step 0 — Pick the route (ask this FIRST, after the opening)

Most of this pipeline is expensive and unattended, so establish which of these
the user is actually doing before running a single command. Ask it as ONE
`AskUserQuestion` (recommended option first; "Other" stays):

- **A. Full derivation** (recommended when the user names a folder of
  agreements and has no playbook yet): "I'll run the whole pipeline — stage,
  judge, project, validate — and open the playbook in your browser. Long, mostly
  unattended, nothing for you to decide along the way."
- **B. Author Posture / Floor on a playbook you already have**: "There is a
  validated `playbook.opf.json` with Evidence in it and `posture` / `floor` are
  empty. Six questions and a sign-off — about ten minutes, no re-derivation, no
  corpus needed."
- **C. Re-derive Evidence from a changed corpus, keeping what you authored**:
  "The agreements changed; the Posture and Floor you already signed survive."

If the user's first message already settles the route (they hand you a folder of
agreements; they say "author my posture"), do not ask — say which route you are
taking and go.

**Route B is the common case and the cheap one.** A playbook whose `posture` and
`floor` are `{}` is not broken — evidence-only is a complete, legitimate OPF
document (Rung 0, `docs/ADOPTING.md`). But it is also the state every freshly
derived playbook lands in, because Posture and Floor are *forward-looking
intent* that no corpus contains. If the user says "my playbook is missing
posture", they want Route B, not a re-derivation.

Confirm the route by measuring, never by asking twice — read the playbook and
say what you found:

```bash
python3 -c "
import json,sys; d=json.load(open(sys.argv[1]))
ev=(d.get('evidence') or {}).get('clauses') or []
print(f\"OPF {d.get('opf_version')} | evidence: {len(ev)} clauses | \"
      f\"posture: {len(d.get('posture') or {})} keys | floor: {len(d.get('floor') or {})} keys\")
" out/<name>/playbook.opf.json
```

| Route | Steps to run |
|---|---|
| **A** — full derivation | 1 → 7, then 8 → 9. **Skip 7a/7b**: Posture and Floor are optional (the closing says how to add them), and nothing in a run waits on a human. |
| **B** — author Posture/Floor | **7a → 7b → 8 → 9** only |
| **C** — re-derive, keep authored | 1 → 7, then **re-run 7a/7b only if the interview answers changed**, then 8 → 9. The authored Posture and signed Floor invariants survive a recompile by design (`project` carries them forward verbatim); say so. **Step 1 does not survive this recompile** — re-staging wipes `playbook.config.yaml`, the template, and any hand-edited `hints.yaml` from the staging directory (see the warning under Step 1); back those up before repeating Step 1, or skip straight to Step 2 if the staged directory doesn't need to change. |

Route B needs no corpus — every command in Steps 7a/7b reads and writes the
single out-dir; do not ask the user to produce a corpus they do not need. A
**config is optional**, not required: pass one to Step 7b's `floor propose`
(`--config $CORPUS/playbook.config.yaml`) whenever the user has one, since it
supplies the structural-exclusion taxonomy. When they genuinely have only an
out-dir, omit `--config` and run `floor propose` without it — but tell the
user that structural clauses (e.g. Parties & Recitals) may then appear among
the floor candidates and must be rejected in review (issue #106).

One mechanical caveat: `make docker-run` **always** mounts `CORPUS` (defaulting
to `./corpus`, see the Makefile), so a Route B user with no corpus directory
will hit a mount error. On Route B either use the venv form directly —
`playbook posture interview $OUT ...` — or pass the out-dir as a harmless
placeholder: `make docker-run CORPUS=$OUT OUT=$OUT ARGS="..."`.

## Interactive setup (Route A and C only — skip for Route B)

Ask only what you cannot derive yourself, as clickable choices (see "The
standard flow" above) — ONE `AskUserQuestion` call with these three questions,
recommended option first, "Other" always available:

1. **Which folder holds the agreements?** Options: the folders you can see that
   look like a corpus (`./corpus`, a sibling of the current directory, anything
   the user named). The layout rules are in `docs/QUICK-COMPILE.md`.
2. **Do you have your own standard form for this agreement type?** Options: each
   template-looking file you found next to the corpus (first), then "No standard
   form — build it from what the negotiated history shows (a weaker but still
   valid baseline)". With a form I measure every deal against it.
3. **What is the agreement type?** (it becomes the display name, e.g.
   "Educational Affiliation Agreement"). Options: your guess from the folder and
   file names first, then "Other".

**Then, straight after the standard-form answer — skip only if they chose "No
standard form" — ask for the older versions of our form**, as one more
`AskUserQuestion` (same call if you can fit it, otherwise the very next one):

> **Do you have older versions of our form?** Find every one you can — past
> templates, superseded drafts of the standard paper, with a rough idea of when
> each was in use. It lets the playbook recognise our own former wording in past
> deals instead of treating it as a counterparty change.

Options, recommended first: **"I have older versions"** / **"I don't have any"**
/ **"Not sure"**. "None" is a perfectly normal answer — say so, and say the
engine will then reconstruct the older forms from the corpus itself. Never
press, and never block the run on it.

- **"I have older versions"** → ask where they are (offer any `prior-template*`
  files or other form-looking files you can see; "Other" takes a folder or
  paths), and for each one a rough in-use period if they know it (a year, a
  month or a date, both ends optional — a free-text answer is fine, "unknown" is
  fine). Pass every file to staging with `--prior-template` (Step 1, or Step
  1a's `--from-plan` run for a loose corpus), then write
  the dates into `baseline.prior_templates` in `playbook.config.yaml`
  (`{path, label, in_use_from?, in_use_until?}`; `lint-corpus` rejects a bad
  date or a missing file).
- **"Not sure"** → look for form-looking files near the standard form yourself;
  if you find candidates ask once whether they are older versions of it,
  otherwise treat it as "none".
- **"I don't have any"** → leave `baseline.prior_templates` out. `lint-corpus`
  will note, as a warning only, that none were supplied.

Record the answers; they decide whether the run is template mode or emergent
mode. Do **not** ask "who are your counterparties", and ask "which party is us"
only as the multiple-choice question below, after you have read the recitals.

## Choose the taxonomy and confirm the agreement id (Route A and C, before `lint-corpus`)

`playbook.config.yaml` needs a `taxonomy:` (the clause vocabulary) and an
`agreement_type.id` (the key the toaster identifies this playbook by). Neither
is the lawyer's engineering problem: decide the taxonomy yourself, then show both
for ONE confirm.

- **Taxonomy.** `playbook stage` fills in `builtin:nda.yaml` or
  `builtin:affiliation-agreement.yaml` when the folder name says so, and
  otherwise leaves `FILL_IN_TAXONOMY_PATH` (lint errors until it is set). The
  four bundled choices (`spec/taxonomy/`) are written `builtin:<file>`:
  `nda.yaml` (NDAs), `affiliation-agreement.yaml` (educational affiliation),
  `general-commercial.yaml` (indemnification, force majeure, boilerplate) and
  `cuad-base.yaml` (the 41 CUAD categories, type-neutral — the default when
  nothing fits the agreement type). If none fits well, derive one from the
  corpus: `playbook induce-taxonomy` (see `docs/ADOPTING.md`), then curate the
  result (prune with `status: inactive`, never delete).
- **Agreement id.** `agreement_type.id` is the slug of the source folder name
  unless the config already carries one. Show it with the display name. It is the
  toaster's playbook key: changing it later makes the toaster treat the playbook
  as a different one, so pick it deliberately now (an `aliases:` entry can keep
  an older id bound). On Route C keep the id already in the restored config.
- Ask once, as a clickable choice: "Use `<taxonomy>` and id `<id>`?" with the
  alternatives as the other options.

## Derive party names automatically (do this before `mine`)

Provenance judgment and born-safe pseudonymization both hinge on party names,
and asking the human for them is unreliable — a first-timer names their brand
("Acme") while the actual recitals name a legal entity ("Acme Holdings II,
LLC" — often a historical or subsidiary entity that predates the brand) and
per-deal defined terms ("Facility", "AGENCY"). So **read the corpus and
populate the config yourself:**

1. After staging, read each deal's opening recital/preamble (the signed copy is
   ideal). Extract, for each: the party that is **us** (our legal entity name(s)
   + the defined term used) and the **counterparty** (its full legal name).
2. Write both into `$CORPUS/playbook.config.yaml` **without asking** when you are
   reasonably confident:
   - `provenance.our_party_aliases`: every distinct form of *our* name you see
     across deals (legal entities + defined terms — e.g. `Acme Holdings II,
     LLC`, `Acme Holdings, Inc.`, `Acme`, `Facility`).
   - `provenance.known_entities`: each counterparty's full legal name **plus its
     obvious abbreviation/acronym**, each spelled out **verbatim exactly as
     the recital/preamble text renders it** — pseudonymization matches a
     contiguous word sequence exactly (issue #136: a shortened or
     stopword-stripped form, e.g. `Beta State` for a recital that actually
     reads "Beta State University", never matches and silently fails to
     redact). Add each counterparty's short form too (e.g. `BSU` for "Beta
     State University") alongside the full name, or the short form leaks into
     ids/filenames unpseudonymized.
3. Ask the human **which party is us** as one `AskUserQuestion`, with the
   candidate legal names you read from the recitals as the options (the one
   that appears on most deals first, marked recommended) — it becomes
   `perspective.party` and `our_party_aliases[0]`. Ask about other names only
   when you genuinely cannot resolve them from the text (an unrecognizable
   counterparty); show the final alias lists for a single confirm when you are
   not reasonably sure, then proceed.
4. While you're in `playbook.config.yaml`, also populate the `perspective:`
   block (issue #212) so the assembled playbook actually carries whose "us"
   it's reviewed as — a downstream consumer that renders a "from OUR
   perspective" affordance has nothing to key off of otherwise. `party` alone
   is not enough: `spec/playbook.schema-0.6.json` requires `party` AND
   `counterparty_type` together or the whole `perspective` object is dropped
   (see `playbook_engine/config.py`'s `PerspectiveConfig`).
   - `perspective.party`: your own name — normally the same value as
     `our_party_aliases[0]` above (the engine defaults to it if you omit
     `party`, but set it explicitly here so the config stays
     self-documenting).
   - `perspective.counterparty_type`: a short category for the counterparty
     (e.g. `"Educational Institution"`, `"Vendor"`, `"Landlord"`) — this one
     is **never** defaulted or fabricated. Derive it from the recitals (they
     usually name the counterparty's role) if you can; ask the human only if
     it's genuinely ambiguous. Leaving it unset means no playbook this skill
     produces ever carries a `perspective` block, even though `party` alone
     looked configured.

`mine` warns if none of `our_party_aliases` match any document text — that means
"us" is still wrong; fix it before trusting provenance. `mine` also warns
per-entry if a configured `known_entities` name matches **no** document text
(issue #136) — that name will not be pseudonymized anywhere; fix the spelling
(or remove the entry) before trusting the pseudonymized output. These lists
drive provenance judgment (step 7) and born-safe pseudonymization.

---

## Running commands: Docker vs. venv

Per the repo's decided runtime direction (see README.md § Installation),
**Docker is the engine runtime; this skill is the orchestration layer** —
every `playbook ...` invocation below is shown wrapped in the documented
`docker run` / `make docker-run` invocation from the README/Makefile. If
you're on the venv install path instead, drop the wrapper and run the bare
`playbook ...` command that appears inside each `ARGS="..."` value directly —
both runtimes are fully supported; venv is equally valid for born-digital
corpora (README § Installation has the tradeoff table).

Set these once, pointing at your corpus and output directories on the host:

```bash
export CORPUS=/path/to/corpus   # host corpus dir (or Step 1's staged output)
export OUT=/path/to/out         # host output dir — engine writes here, and
                                 # you write verdicts.jsonl here too
```

Build the image once (`make docker-build`), then every step below is:

```bash
make docker-run CORPUS=$CORPUS OUT=$OUT ARGS="<subcommand> ..."
```

which expands to the full form documented in the README:

```bash
docker run --rm -i \
  -v "$CORPUS":/work/corpus:ro \
  -v "$OUT":/work/out \
  -e ANTHROPIC_API_KEY \
  playbook-engine <subcommand> ...
```

(`-i` only, no `-t`: an agent-driven shell has no TTY, and `-t` aborts with
"the input device is not a TTY". `make docker-run` already uses the
non-TTY-safe form.)

What this changes about the steps below:

1. **Paths inside `ARGS=` are container paths** (`/work/corpus`, `/work/out`),
   not host paths — the `-v` mounts above do the translation. Config files
   (`playbook.config.yaml`) must live *inside* the corpus directory (so
   they're visible under the read-only mount) — put yours at
   `$CORPUS/playbook.config.yaml` and reference it as
   `/work/corpus/playbook.config.yaml`.
2. **Any file the agent writes for the container to read on the next call**
   (a verdicts JSONL for `judge-apply` or `segment-apply`) must be written under `$OUT` — the read-write mount. A file
   written anywhere else is invisible inside the container. `hints.yaml`
   edits are the one exception: those are written directly onto the host
   corpus tree with the agent's own file tools between runs, never through
   the container, so the read-only mount doesn't block them.
3. **Template mode — verify it actually activated.** When
   `baseline.template` is set, `playbook mine` prints
   `template standards: N clause(s) classified`. **If N is 0, template mode
   silently degraded to emergent** (no per-clause `our_standard`, so no
   deal can be `standard`) — do not proceed; investigate the template's
   segmentation/classification. On the agent/LLM segmentation path the
   template is segmented through the same store-backed path as the corpus
   documents (a blank form that also appears as a corpus version is a cache
   hit). Flipping a corpus from emergent to template mode needs no
   re-judging: there are no deviation verdicts to re-key — the standard check
   simply re-runs.
4. **Keep config + template inside the corpus.** The baseline template and
   `playbook.config.yaml` must live **inside** the corpus dir — a relative
   `../../..` template path escapes `/work/corpus` and won't resolve. Put the
   template beside the config under `$CORPUS`. (Staging itself no longer needs
   care here: `playbook stage` writes real copies by default, so a staged
   corpus already survives the read-only mount. If you inherit a corpus that
   was symlink-staged, `lint-corpus` will name it.)
5. **The image must match the source tree.** `make docker-run` now refuses to
   start if the image's engine version differs from the checkout's — a stale
   image otherwise produces a derivation missing the very fixes the run was
   for, and it looks like a success. If it refuses, run `make docker-build`.

**No API key? The deterministic path renders a full playbook.** Without
`ANTHROPIC_API_KEY` the engine uses deterministic segmentation and you act as
the judge — the pipeline still runs end-to-end to a validated
`playbook.opf.json` and rendered HTML. Clause boundaries are coarser and
clauses with no template match degrade to emergent/negotiable, but the run is
correct and honestly labelled. LLM segmentation (`segmentation.llm: true` +
a key) is the quality upgrade, not a requirement.

**Born-safe sidecar — keep it in one gitignored place.** Pass
`--entity-registry /work/out/entity_registry.json` to **every** `mine` *and*
`judge` invocation against this `$OUT` (both accept the flag identically) so
the sensitive alias→real-name registry co-locates with `alias_map.json`
under `$OUT` (both gitignored) instead of the machine-global
`~/.cache/playbook-engine/entity_registry.json` default. `judge` runs the
identical `mine_corpus` work every drain-loop round (see Step 6) — passing
the flag to `mine` alone is not enough, since a `judge` round without it
still loads/writes the machine-global default, and an operator alternating
`mine`/`judge` calls that disagree on the registry path can end up with the
SAME entity aliased differently between rounds. Under Docker the in-container
`~/.cache` copy is ephemeral anyway, so consistently passing `--entity-registry`
means no post-run "purge the global registry?" step is needed for those two
files — but **`$OUT/alias_map.json` and `$OUT/entity_registry.json` are not
the only durable sensitive artifacts under `$OUT`**: `$OUT/judge/pending.jsonl`
and every `$OUT/my-verdicts-*.jsonl` file carry raw, pre-pseudonymization
clause text (they exist for a human to read and answer *before* the born-safe
pass ever runs, so there is no aliased form to fall back to). Never hand an
out-dir to anyone outside the org on the assumption that removing
`alias_map.json`/`entity_registry.json` alone makes it safe — treat
`pending.jsonl` and every `my-verdicts-*.jsonl` file as sensitive too.
`$OUT/normalized/<document_id>/` is
*not* on this list (issue #139 fixed the gap that used to put it there): `mine`
now stale-clears and rewrites the whole directory — tree content, the
directory name, AND the per-version filename — under the ALIASED
document_id/version after the born-safe pseudonymization pass, mirroring
`trail/`'s treatment, so the *registered names* no longer appear in its
paths, filenames or `source_file`. That is name pseudonymization only: the
tree text itself, contact data (e-mail domains, phone numbers, street
addresses) and any name `known_entities` was not told about are still in
there, so it still needs its own review before it leaves the org.

---

## Pre-flight: estimate and confirm (do this BEFORE any expensive step)

Extraction/OCR is by far the most expensive step — a scanned PDF can OCR
5–10× slower than a born-digital one (docling with tesseract OCR on CPU, about
11 s a page; the per-file timeout grows with the page count). **Before running `stage`/`segment`/`mine`, give the human a
concrete ETA** so a multi-hour run is never a surprise. When the estimate shows
no scanned PDFs and an extraction ETA under about fifteen minutes, state it in
one line and go on — nothing to decide. Otherwise ask for the go-ahead as one
button question (below).

Run the bundled estimator against the (staged) corpus — it only uses
pdfplumber, so it runs on the host venv in seconds and needs no Docker:

```bash
.venv/bin/python .claude/skills/playbook-from-corpus/estimate_runtime.py <corpus_dir>
```

It classifies every version (born-digital PDF / scanned PDF / DOCX), prints a
wall-clock **extraction ETA range**, a rough extracted-token size, the `$0`
API-cost note (key-free), and the approximate judgment load (scope,
classification and provenance items; there are no deviation items). Show that summary
to the human verbatim, then ask ONE `AskUserQuestion` with the options **Proceed
as-is (Recommended)**, **Exclude the scanned agreements to finish faster** and
**OCR the scans separately**. Only start extraction once they have chosen. (Time constants are calibrated from a real 44-agreement / 161-version
run; they are estimates — present the range, not a promise.)

Once you have a corpus staged and an `$OUT` chosen, run this again as Step 2b
in the Ordered pipeline below — that version also checks the extraction
cache so a repeat run against the same `$OUT` reports the real remaining
cost, not the full corpus every time.

---

## Check the environment before anything expensive

Run this first, every time, on whichever runtime you are about to use. It is
instant, needs no corpus and no config, and it is the difference between
finding out now and finding out after a multi-hour run:

```bash
make docker-run CORPUS=./corpus OUT=./out ARGS="doctor"
# venv path: playbook doctor
```

It reports the engine version, whether you are inside the project's Docker
image and which commit it was built from, and every external tool the pipeline
can reach — naming, for each missing one, exactly what its absence costs. Read
the output rather than just the exit code.

Two things to check by eye:

- **`docling` present** if this corpus has PDFs or scanned documents. Without
  it, extraction quietly falls back to the legacy adapters: born-digital DOCX
  still works, scans yield almost nothing. This has happened for real — docling
  disappeared from a host venv between two runs and the next derivation
  quarantined 43 of 44 documents with nothing announcing the change. Set
  `extraction: {extractor: docling}` in the config to turn that silent
  downgrade into a refusal to start.
- **`runtime`** says what you think it says. If you meant to be in the
  container and it reports a host install, your `make docker-run` wrapper is
  not doing what you assume.

`make docker-run` separately refuses to start if the image's engine version
does not match the source checkout, so a stale image cannot answer for current
code. If it refuses, `make docker-build`.

---

## Ordered pipeline

### Step 1 — Stage (if needed)

If the corpus is in a nested export layout, stage it. **Run this on the host
venv, not through `make docker-run`.** Staging is pure file copying — it needs
no docling/extraction tooling, so Docker buys nothing here — and
`make docker-run` mounts `$OUT` directly at `/work/out`; `playbook stage`
recreates its `--out` directory from scratch on every run, which cannot
succeed against a bind-mount root itself (`OSError: [Errno 16] Device or
resource busy`):

```bash
playbook stage ./raw-corpus --out ~/.cache/playbook-engine/staging \
  --prior-template ./old-forms/2019-form.docx --prior-template ./old-forms/2016-form.docx
```

(`--prior-template` is repeatable — one per older version of our form you
collected in setup; drop the flags when there are none. Staging copies each one
beside the current template and lists it under `baseline.prior_templates`.)

Staging writes **real file copies** by default, so the staged tree is
self-contained and stays readable when it is bind-mounted read-only into a
container. (`--symlink` opts back into absolute symlinks; do not use it for a
corpus you intend to run in Docker — the links dangle inside the container and
the corpus reads as empty. `--copy` is still accepted and is now the default,
so leaving it in an older command line changes nothing.) Confirm the output:
each agreement has its own subfolder, a `hints.yaml`
with `order` and `signed_version`, and no raw corpus files are modified. The
staged output directory becomes `$CORPUS` for every step from here on — copy the
baseline template and `playbook.config.yaml` into it too (see Docker note above).

**Re-staging wipes this directory — back up your edits first.** Every
`playbook stage --out <same dir>` (including the `1 → 7` re-derive in Route
C below) deletes and recreates the whole staging directory from scratch, not
just what changed. That destroys the `playbook.config.yaml` and template you
copied in above, plus every hand-edited `hints.yaml` from Step 4's trail
corrections — staging regenerates `hints.yaml` from its own heuristics, which
is not the same file you edited. Before re-running Step 1 against an
already-staged `--out`, copy `playbook.config.yaml`, the template, and any
corrected `hints.yaml` files out to a safe location (or into version control),
then restore them once the fresh stage completes.

### Step 1a — Assemble the corpus story (layout `unknown`)

Run this when `playbook stage` reports layout `unknown`, or the operator
points at a messy directory with no per-agreement structure — loose files in
one folder, an email-export tree, ad-hoc naming. The deterministic core
can propose a plan from file contents and embedded metadata but
cannot resolve everything on its own; this stage is where the skill, acting
as the LLM, arbitrates the low-confidence parts.

1. Propose a plan instead of staging directly (host venv — see the note on
   Step 1 above):

   ```bash
   playbook stage ./raw-corpus --out ~/.cache/playbook-engine/staging --plan-only
   ```

   Read the resulting `staging_plan.json`: `deals` (each with `deal_id`,
   `counterparty_guess`, `confidence`, `files`), `unassigned`, `warnings`.

   No `--prior-template` here: `--plan-only` refuses it, because a plan only
   proposes deals. The older versions of our form from setup are staged in
   item 4, on the `--from-plan` run. Keep them out of deal assembly: files
   named `prior-template*` at the corpus root are already left out of the
   plan (`warnings` names each one), and any other older-form file you were
   given that shows up in `deals` or `unassigned` is not a deal document —
   take it out of the plan and pass it with `--prior-template` in item 4.
   That is not dropping it.

2. For each low-confidence cluster (`confidence` well below 1.0) or each
   `unassigned` file, read *that document's own text/metadata* and decide:
   same deal as an existing cluster? a new deal on its own? out of scope
   (leave it for the scope gate — do NOT delete)? Record a one-line
   rationale for every decision by appending to that file's `evidence` list
   in the plan — the same auditability discipline the scope gate already
   uses for its rationale log.

   Example — a plan before arbitration (one confident deal, one ambiguous
   singleton, one unassigned file):

   ```json
   {
     "layout": "unknown",
     "deals": [
       {
         "deal_id": "acme-corp",
         "counterparty_guess": "Acme Corp",
         "confidence": 0.92,
         "files": [
           {"path": "doc_003.docx", "proposed_version": 1, "signed": false,
            "evidence": ["fs_mtime:2026-01-10", "signed:none", "party_candidate:Acme Corp"]},
           {"path": "doc_007.pdf", "proposed_version": 2, "signed": true,
            "evidence": ["fs_mtime:2026-02-02", "signed:filename_signed_cue", "party_candidate:Acme Corp"]}
         ]
       },
       {
         "deal_id": "deal-2",
         "counterparty_guess": null,
         "confidence": 0.41,
         "files": [
           {"path": "Fwd-FWD-LEGALADMIN-redline.docx", "proposed_version": 1, "signed": false,
            "evidence": ["fs_mtime:2026-01-22", "signed:none"]}
         ]
       }
     ],
     "unassigned": [
       {"path": "draft-JKL-revised.docx", "reason": "no cluster above threshold (nearest content distance 0.94 to any other file)"}
     ],
     "warnings": []
   }
   ```

   After arbitration — the skill read `draft-JKL-revised.docx` and
   `Fwd-FWD-LEGALADMIN-redline.docx`, found the same counterparty named in
   both bodies (never trusting the editor-initials filename), and moved the
   unassigned file into `deal-2` with a recorded rationale:

   ```json
   {
     "layout": "unknown",
     "deals": [
       {
         "deal_id": "acme-corp",
         "counterparty_guess": "Acme Corp",
         "confidence": 0.92,
         "files": [
           {"path": "doc_003.docx", "proposed_version": 1, "signed": false,
            "evidence": ["fs_mtime:2026-01-10", "signed:none", "party_candidate:Acme Corp"]},
           {"path": "doc_007.pdf", "proposed_version": 2, "signed": true,
            "evidence": ["fs_mtime:2026-02-02", "signed:filename_signed_cue", "party_candidate:Acme Corp"]}
         ]
       },
       {
         "deal_id": "deal-2",
         "counterparty_guess": null,
         "confidence": 0.41,
         "files": [
           {"path": "Fwd-FWD-LEGALADMIN-redline.docx", "proposed_version": 1, "signed": false,
            "evidence": ["fs_mtime:2026-01-22", "signed:none",
                         "skill_rationale: body text names the same counterparty as draft-JKL-revised; same deal despite unrelated filenames"]},
           {"path": "draft-JKL-revised.docx", "proposed_version": 2, "signed": false,
            "evidence": ["fs_mtime:2026-02-14", "signed:none",
                         "skill_rationale: moved from unassigned — body text matches deal-2's counterparty despite the editor-initials filename"]}
         ]
       }
     ],
     "unassigned": [],
     "warnings": []
   }
   ```

3. Ask the operator only the questions the content genuinely can't answer,
   batched into one `AskUserQuestion` call (one question per unresolved item,
   its best reading as the recommended option, "Other" for anything else) —
   e.g. "These 3 files reference no counterparty I can identify" with the
   likely deals as the choices. Anything you *could* resolve from content or
   metadata proceeds without a question.

4. Show the operator the final assembled story — one short table per deal
   (deal, version order, which file is signed) — for a single confirm (an
   `AskUserQuestion` with **This is right — run it (Recommended)** and
   **Something is off**), then
   execute the plan (host venv — same reason as Step 1: this recreates
   `--out` from scratch, which a `make docker-run` mount of `$OUT` straight at
   `/work/out` cannot survive):

   ```bash
   playbook stage ./raw-corpus --out ~/.cache/playbook-engine/staging \
     --from-plan ~/.cache/playbook-engine/staging/staging_plan.json \
     --prior-template ./old-forms/2019-form.docx --prior-template ./old-forms/2016-form.docx
   ```

   (The same `--prior-template` flags as Step 1 — one per older version of our
   form you collected in setup; drop them when there are none. Check the
   `prior  :` line: it must count every older version you were given.)

Hard rules for this stage:
- **Never drop a file silently.** A file still unassigned after arbitration
  is not deleted — list it in your round summary and route it to a quarantine
  folder so a human can look at it later. (An older version of our form is not
  an unassigned file: it goes to `--prior-template`, never into a deal.)
- **Never trust filenames over content.** An editor-initials filename
  ("...-Redline-MBM-...") or an email-forward folder name is never evidence
  of deal membership or counterparty on its own — only document text or
  embedded metadata is.
- **Never fabricate an ordering.** If two versions in a cluster genuinely
  tie (no content or timestamp signal resolves them), leave them flagged —
  that's what the existing L2 arbitration is for. Guessing here would
  silently corrupt the negotiation trail.

### Step 2 — Lint until clean

```bash
make docker-run CORPUS=./corpus OUT=./out \
  ARGS="lint-corpus /work/corpus --config /work/corpus/playbook.config.yaml"
```

Fix every **ERR** before continuing. **WARN** items are advisory. Re-run until
exit 0. Common fixes:

| Error | Fix |
|-------|-----|
| `CORPUS_NOT_FOUND` | Check the path |
| `DOC_NO_SUPPORTED_FILES` | Add `.docx`/`.pdf`/`.rtf` to the subfolder |
| `CORPUS_DANGLING_SYMLINKS` | The corpus is symlinks pointing at files that aren't reachable from here — re-run `playbook stage` (real copies are the default). This wipes the staging directory first, so back up `playbook.config.yaml`, the template, and any hand-edited `hints.yaml` before re-running it (see the Step 1 warning above). |
| `CONFIG_NOT_FOUND` | Create `playbook.config.yaml` from the example |
| `CONFIG_TEMPLATE_NOT_FOUND` | Fix the `baseline.template` path or set to `null` |
| `CONFIG_TAXONOMY_NOT_FOUND` (e.g. `FILL_IN_TAXONOMY_PATH`) | `playbook stage` could not tell which vocabulary fits. Do the "Choose the taxonomy" step below, then set `taxonomy:` in `playbook.config.yaml` |
| `DOC_PDF_NO_TEXT` (warning) | The PDF is a scan with no text layer. Check the docling/OCR tooling is present (Step 2b); otherwise ask for a text PDF or DOCX. A deal whose every file fails is quarantined and left out of the playbook, never silently |
| `CONFIG_EXTRACTION_DOCLING_MISSING` | The config declares docling and it isn't installed — run in the container, or change `extraction.extractor` |

These same checks now run automatically as a preflight inside `mine`,
`segment`, and `judge`, which refuse to start if any of them fail
(`--skip-preflight` opts out). Running this step explicitly is still worth it:
it is fast, and it tells you about layout problems before you have committed
to a long run — including the drain loop's repeated `judge` rounds, where the
corpus can go bad between rounds (staged tree moved, symlinks now dangling).

### Step 2a — Agent segmentation (key-free, optional)

**Taking this path? Run Step 2b's extraction pre-flight below first.** The
`segment` command here pays for extraction/OCR immediately, on first call —
the same cost `mine` pays at Step 3 — so confirm the ETA before running it,
not after.

Without an `ANTHROPIC_API_KEY`, `mine` falls back to the **deterministic**
segmenter, whose clause boundaries are hit-or-miss on real agreements (fine on
clean born-digital DOCX, coarse on irregular/table-heavy layouts). With
`segmentation.agent: true` in the config, **the agent segments instead** — the
same store-backed loop the judges use, no API key:

**Resume rule (check FIRST, in this exact order):** if `$OUT/segment-verdicts.jsonl`
already exists from a prior session, run `segment-apply` on it **before**
re-running `segment` — a prior run may have banked hours of segmentation work
and died one command short, and applying while `segment/pending.jsonl` still
matches that work is what makes each verdict QA-gated. Re-running `segment`
first rewrites the pending queue out from under the old verdicts: `apply` then
finds no matching pending item for them, skips the QA gates entirely, and
caches them anyway behind a single `WARN: ... cached without QA gating` —
**not** rejected, not loud. If you see that WARN, stop: it means an ungated,
unvalidated segmentation just got cached; discard the verdicts file and
regenerate the queue rather than trusting the result. Only re-segment items
still pending after a clean (zero-WARN) apply.

```bash
# 1. Emit the segmentation queue (one item per un-cached document version):
make docker-run CORPUS=./corpus OUT=./out \
  ARGS="segment /work/corpus --config /work/corpus/playbook.config.yaml --out /work/out"
# 2. Agent: read $OUT/segment/pending.jsonl. For each item, partition its
#    `blocks` into contiguous clause ranges — one SegNode per clause, with a
#    heading and best-fit taxonomy_id (classification happens here, in the same
#    pass). Write $OUT/segment-verdicts.jsonl (see REFERENCE.md § SegNode).
make docker-run CORPUS=./corpus OUT=./out \
  ARGS="segment-apply /work/out --verdicts /work/out/segment-verdicts.jsonl"
# 3. Re-run `segment` to confirm 0 pending, then `mine` replays it — no API call.
```

**Context discipline:** the pending queue embeds each document's full text
twice and can run to several MB — NEVER bulk-read it into your context.
Stream it item-by-item with a script (`jq -c`, or Python `json.loads` per
line), and generate the verdicts file programmatically: echo `canonical_text`
byte-for-byte from the pending item (the cache joins on its hash — one
character of drift is a permanent miss) and emit only your `nodes` as new
content. Judge every document's structure yourself — scripting the ECHO is
required; scripting the SEGMENTATION JUDGMENT is fabrication.

**Benefits:** semantic (not heuristic) clause grouping, and first-pass
classification for free. The judge loop then has `classify` items only for the
nodes you left `taxonomy_id: null` that carry operative text (issue #253): a
null means "no entry fit" under the taxonomy you segmented with, and the
segmentation cache does not change when the taxonomy does, so a clause type
added later reaches that text only through these items. Answer them from the
taxonomy YAML (labels and descriptions); a no-fit stays `null`. A node that is
only its own heading, or has no letters, is never queued.

**Trade-off:** that first-pass classification carries no dedicated judge
verdict, so the engine stamps every one of it at a flat, deliberately-low
confidence (`pipeline._LLM_SEGMENTER_CONFIDENCE`, 0.45 — issue #86) rather
than asserting an unverified certainty. That is by design: it marks the
whole flat-confidence cohort as one sample to spot-check, not as hundreds of
individual doubts — which also means agent-segmented classifications are
unreviewed unless you spot-check that sample yourself.

**Honest ceiling:** the agent segments at **block boundaries** — it groups the
extractor's blocks but cannot sub-split one. So granularity is capped by
extraction (a document that extracts to a few giant blocks stays coarse);
character-exact within-block splitting remains the live-LLM segmenter's edge.
Skip this step and let `mine` use the deterministic segmenter when that's good
enough for the corpus.

### Step 2b — Extraction pre-flight (reuse the cache, confirm the ETA)

**Do this before Step 3's `mine` (or before Step 2a's `segment`, if you're on
that path) — both are what actually pay for extraction/OCR.** The standalone
"Pre-flight: estimate and confirm" section above already told you to check
before *any* expensive step; this is that same check, run for real now that
you have a corpus staged and an `$OUT` chosen, and it also covers the
cache-reuse mechanics the earlier check doesn't.

**Pre-flight — reuse a warm extraction cache; never re-OCR what's done.**
Extraction/OCR is the multi-hour step, and it is cached at
`$OUT/extraction_cache.jsonl` keyed by **file content hash plus the current
extractor environment** (docling on PATH or not) — so any run pointed at an
`$OUT` a prior or parallel run already used skips extraction for every
unchanged version extracted under the SAME environment, and goes straight to
segmentation/judging. **Always point `$OUT` at the same output directory
across runs** (that is the whole mechanism — a fresh `$OUT` throws the cache
away and re-OCRs from scratch). Installing or removing `docling` between runs
against the same `$OUT` deliberately does NOT replay the cache for affected
versions — each is re-extracted once under the new environment rather than
staying frozen at a possibly-worse legacy-only extraction (issue #77).

**You do not have to police this by hand.** A successful `mine`/`judge`/
`segment` stamps `$OUT/run_manifest.json` with the environment that produced
the output directory (engine version and build, resolved extractor, cache
format versions, config hash), and the *next* `mine`/`judge`/`segment`
against that `$OUT` checks itself against it before doing any work —
including the key-free agent path's `segment`, the first stage on that path
that pays for extraction, so a drifted environment is caught there rather
than surfacing later as segmentation verdicts keyed to the wrong
`canonical_text`. When everything matches it says nothing at all. When it
doesn't — docling gone from the venv, a stale
container image running an older engine, a changed clause splitter — it
stops before touching anything and prints a plain-English explanation of
what would be redone, how to fix it, and a copy-pasteable block of
environment facts (no corpus content) to send to the maintainers. Re-run
with `--accept-environment-change` if the change was deliberate and the
rework is acceptable (issue #121).

Run the pre-flight estimator (host venv, seconds, no docling needed). It
checks the cache for **both** the `docling` and `legacy` key variants of
each file, regardless of whether docling is installed on the host running
the script — so it correctly *detects* a warm cache hit even when the corpus
was actually extracted inside the docker container (which has docling; the
host venv typically does not). Pass the **same `$OUT`** so it reports
what's already cached:

```bash
.venv/bin/python .claude/skills/playbook-from-corpus/estimate_runtime.py ./corpus ./out
```

Only a hit under the **target environment** — the one the upcoming
`mine`/`segment`/`judge` run will actually extract under — counts as 0
wall-clock. This defaults to `docling`, since the documented pipeline always
extracts inside the container (`make docker-run ... mine/judge`, Dockerfile
has docling). A file cached under `legacy` only is reported separately (`N
version(s) cached under legacy only — will be re-extracted under docling`)
rather than folded into the "already extracted" count — it will genuinely
re-run. If you are intentionally extracting on the host instead of the
container (no docling there), set
`PLAYBOOK_ESTIMATE_TARGET_ENV=legacy` before running the estimator so
host-cached entries are credited correctly instead of being reported as a
needless re-OCR.

If it reports `~0m — corpus already extracted (cache hit)`, the expensive step
is done: proceed directly to `mine`/`segment`/`judge` (they replay the cache
automatically — no flag needed). If it reports uncached versions (including
any reported as cached under the non-target environment only), that count
is the real remaining OCR cost; surface the ETA to the human before
committing.

### Step 3 — Mine the backbone

```bash
make docker-run CORPUS=./corpus OUT=./out \
  ARGS="mine /work/corpus --config /work/corpus/playbook.config.yaml --out /work/out \
        --entity-registry /work/out/entity_registry.json"
```

`--entity-registry` pins the sensitive alias→real-name registry into the
gitignored `$OUT` (see the born-safe note under "Running commands"); omit it
only if you deliberately want the machine-global `~/.cache` default. Runs L1–L4
(ingest, scope gate, classification skeleton, alignment, and the deterministic
standard check — each observation records whether its text is our template
clause, `standard: true|false`, and its `deviation` is derived from that; no
judge runs and nothing is queued for it).
Writes `scope.json`, `trail/`, `observations.jsonl`, `corpus_manifest.json`,
`normalized/`. If `provenance.our_party_aliases` matched no document text, `mine`
prints a WARNING — treat it as a signal that "us" is misconfigured (see "Derive
party names").

`normalized/<document_id>/v<N>.clauses.json` holds one document version's
full clause tree (`clause_path`, `heading`, `text` per node) — the resource to
open when you need to see exactly how a version was segmented.

By default this uses the **deterministic** segmenter/classifier skeleton — no
LLM calls, no token spend. For a real corpus run, opt in to **LLM-first
segmentation** by adding a `segmentation:` block to `playbook.config.yaml`:

```yaml
segmentation:
  llm: true    # required to enable the LLM path at all
  batch: true  # submit the whole corpus as one Message Batch (~50% cheaper)
  cache: true  # cache segmentation verdicts in out/segmentation_cache.jsonl
```

- `llm: true` alone switches every document version to the LLM segmenter
  (`playbook_engine/llm_segmenter.py`), which also classifies each clause in
  the same pass — the deterministic classifier is bypassed for these
  documents. **There is no deterministic fallback**: if an LLM call errors,
  `playbook mine` fails loud rather than silently degrading.
- Add `batch: true` to use `llm_segmenter_batch.py`'s corpus-wide Message
  Batches call instead of one synchronous call per document version.
- Add `cache: true` so repeat runs over unchanged document content skip
  re-segmenting those versions.
- Add `normalize_trail: true` to additionally run LLM-based cross-version
  clause-label normalization.

This path requires a real `ANTHROPIC_API_KEY` in the environment (real token
spend) — it is not the stub/mocked path used in CI. Docling extraction
activates automatically inside the container when available (no flag needed;
`playbook_engine/extraction.py` prefers docling via `shutil.which`).
`playbook mine` prints which segmentation mode is active (e.g.
`segmentation: llm+batch+cache`) so you can confirm the intended path ran.

### Step 4 — Checkpoint: inspect before judging

**Do not spend judgment effort until the backbone is healthy.**

```bash
make docker-run CORPUS=./corpus OUT=./out ARGS="inspect /work/out"
```

Sanity-check before proceeding:

- Are trails ordered correctly (earliest draft → latest → signed)?
- Is the signed copy identified for each agreement?
- Are reversals detected where expected?
- Does provenance signal look plausible (not all documents the same)?
- Read `out/quarantine.json` — any entry is a document the playbook silently
  lost (excluded before it could contribute any observations). Triage it now
  rather than at Step 6, where a thin-but-clean-looking drain can mask it
  (see Step 6 below).

If trails or provenance signals are wrong, add `hints.yaml` files to the
relevant corpus subfolders (see the "Step 4 — Review the intermediates" section of `docs/QUICK-COMPILE.md`), then re-run
`playbook mine`. These edits live in the staging directory, so they do not
survive a re-run of Step 1 (see the warning there) — keep a copy outside the
staged tree before re-staging.

This is also the point to note where `normalized/<document_id>/v<N>.clauses.json`
landed: those per-version clause trees are what you read to check how a
version was segmented.

### Step 5 — Estimate and trial

The extraction-cache pre-flight and ETA estimator now live at Step 2b, above
— run before Step 3's `mine` (or Step 2a's `segment`), not here. If you
skipped straight to this step, go back and run that check first: it is what
confirms the multi-hour extraction/OCR cost before it's paid.

**Plan:** count pending items and estimate judgment token cost.

**`--plan-only` is not a dry run for segmentation.** On the LLM-segmentation
path (`segmentation.llm: true`), `--plan-only` runs the real pipeline through
segmentation: any document version not already in `segmentation_cache.jsonl`
gets a genuine LLM segmentation call *during this plan run*, billed at the
moment it happens. The `Segmentation: N version(s) not yet cached` line is
printed *after* those calls complete, so it reports spend that already
occurred this run, not a forecast of spend to come — only the judgment-token
estimate above it is a genuine before-the-fact number. **Before running
`--plan-only`, set `segmentation.cache: true` in `playbook.config.yaml`** so
that spend is at least banked (a `cache: false` config repeats the identical
segmentation calls, and their cost, on the real run right after `--plan-only`
paid it once already). No tool in this repo currently forecasts segmentation
cost before spend — the pre-flight estimator (`estimate_runtime.py`) only
probes the extraction cache, not `segmentation_cache.jsonl`, so it reports
`~0m` even when every version still needs a first, billed segmentation call.
Setting `segmentation.cache: true` doesn't give you a number either; it only
ensures spend that happens isn't repeated. Treat the first `--plan-only` (or
`judge`/`mine`) run on the LLM-segmentation path as the point where that
spend actually happens, and budget for it accordingly before invoking
`--plan-only` at all.

```bash
make docker-run CORPUS=./corpus OUT=./out \
  ARGS="judge /work/corpus --config /work/corpus/playbook.config.yaml --out /work/out \
        --entity-registry /work/out/entity_registry.json --plan-only"
```

Review the deduped counts by kind (classification, provenance, scope —
deviation is never judged, see "Judging each item" below) and the judgment
token estimate (scaled from the real pending payload sizes,
not a flat guess) — this part is a genuine forecast, made before any
judgment spend. The `Segmentation: N version(s) not yet cached` line next to
it is a receipt for calls this `--plan-only` invocation just made, not
something to weigh before proceeding; weigh it before invoking `--plan-only`
in the first place, since no pre-flight number exists for segmentation cost
(see above) — budget for it as a real, billed step rather than expecting a
forecast. Surface all of this to the human.

**Subset trial:** judge a small sample to validate judgment quality.

```bash
make docker-run CORPUS=./corpus OUT=./out \
  ARGS="judge /work/corpus --config /work/corpus/playbook.config.yaml --out /work/out \
        --entity-registry /work/out/entity_registry.json --subset 20"
```

Read `out/judge/pending.jsonl`. Apply verdicts for the sample items, confirm
the format is correct, then proceed to the full drain.

### Step 6 — Unattended judge-drain loop

**Loop invariant:** repeat until `out/judge/pending.jsonl` is empty. This
drains judged clauses only — a document that was **quarantined** during
`mine` (SegmentationQAError, HintsError, all-versions-failed-ingest) never
queues any pending items for it, so the loop above converging tells you
nothing about quarantined documents. Before moving to Step 7, also check
`out/quarantine.json` (rewritten fresh every `mine` run) and triage every
entry — re-segment and re-run `mine`, or explicitly accept the exclusion by
name in your round summary to the human running this skill (`quarantine.json`
is tool-generated and cannot itself record a human decision). See
REFERENCE.md's done-criterion 4 for the exact check.

```bash
# Round N:
make docker-run CORPUS=./corpus OUT=./out \
  ARGS="judge /work/corpus --config /work/corpus/playbook.config.yaml --out /work/out \
        --entity-registry /work/out/entity_registry.json"
# → writes $OUT/judge/pending.jsonl (freshly rewritten each round)

# Agent: read $OUT/judge/pending.jsonl; judge each item; write this round's
# verdicts to a NAME UNIQUE TO THIS ROUND — e.g.
# $OUT/my-verdicts-<date>-r<N>.jsonl (must live under $OUT so the container
# can see it). Do not write or append to a bare $OUT/my-verdicts.jsonl: on a
# re-run against a copied out-dir, a file already sitting at that literal
# path is a *previous* run's artifact, not a template for this round — writing
# to it either clobbers that prior audit trail or silently re-applies stale
# verdicts. judge-apply may be pointed at each round's file in turn; nothing
# requires the name to match across rounds or runs.
make docker-run CORPUS=./corpus OUT=./out \
  ARGS="judge-apply /work/out --verdicts /work/out/my-verdicts-<date>-r<N>.jsonl"

# Loop: re-run judge to confirm queue is drained or get next batch
make docker-run CORPUS=./corpus OUT=./out \
  ARGS="judge /work/corpus --config /work/corpus/playbook.config.yaml --out /work/out \
        --entity-registry /work/out/entity_registry.json"
# → if pending.jsonl is empty, loop exits
```

**Judging each item** (see `REFERENCE.md` for prompts):

- **Classification:** assign the best-fit `taxonomy_id` from the taxonomy, or
  `null` if the clause does not fit any entry. Low-confidence items: mark
  `needs_review: true` in the verdict, do not guess — see REFERENCE.md
  Guardrail 2, this is a store audit-trail flag, not a reporting channel.
- **Deviation: not judged — there are no deviation items to drain.** The
  consumer (the review model reading the playbook) does the judging; the
  playbook supplies precedent. Every clause's deviation is the deterministic
  standard check (its text matches our template clause → `none`, otherwise
  `substantive`), and `project` reads no stance, tolerance or fallback out of
  it. `project` emits OPF 0.6, the one format the engine reads and writes (no
  version flag): no stance at all — `evidence.precedent` holds one
  verdict-free record per (deal, clause) (what the deal signed, whether that
  is our standard, whether the clause moved, the asks refused before
  signing), and each clause carries distinct-deal counts (`n_deals`,
  `n_signed_standard`, `n_variants`, `n_refused`). Do not route the human
  through deviation judging; the engine has no deviation judge.
- **Provenance:** read the document's recital/header text to determine
  `our_paper` vs `counterparty_paper`. Unknown entity aliases: record for
  human review; do not silently guess.
- **Equivalence** (`kind: equivalence`, template mode only): for each
  distinct non-standard text (a signed text, a non-standard opening, a
  refused ask, or the clause of an OLDER form of ours that reads differently
  from today's: role `prior_standard`) judge it PART BY PART against our standard's numbered parts
  (`our_standard_parts`), for `perspective_party`: every part `present`
  (with a `relation`: `equivalent`, `more_protective`, `less_protective`) or
  `omitted` (with the omission's `effect`: `more_protective`,
  `less_protective`, `neutral`), a one-sentence reason for each part that is
  not equivalent or neutral, the `additions` no part covers, a one-sentence
  top-level `reason` and `"basis": "agent"`. The label (`equivalent`,
  `more_protective`, `less_protective`, `mixed`, `different_concept`) is
  DERIVED by the engine from the parts — do not choose it. These are queued
  by `judge` in the same round as any classify, scope and provenance items,
  and new ones can appear after classification verdicts land, so keep
  looping until `pending.jsonl` is empty. See REFERENCE.md § "Equivalence".
  Each text is judged ONCE, however many deals and roles carry it, and
  never by deal or paper side. A former form's clause is judged exactly like
  any other text, against TODAY's parts: the question is how our old wording
  compares with our current wording, and the payload does not name the form or
  say why anything changed (you must not guess a reason).
- **Signing date** (`kind: deal_date`): for an executed copy whose preamble
  and signature block the engine could not date on its own (two dates, or a
  numeric date that reads two ways such as `03/04/2021`), say when the deal
  was signed from the date passages the item shows, or `null` when they do
  not say. Answer `{"signed_on": "YYYY-MM-DD" | "YYYY-MM" | null, "basis":
  "document_text" | "signature_block" | null, "quote": "<the words, copied
  exactly from that source's passages>" | null}`. A date you cannot quote
  from the passages is refused by `judge-apply`, and an invented date is the
  one wrong answer: `null` sends the engine on to the file name and the file's
  own metadata. These are queued by `judge` after mining, in the same round
  as the others. See REFERENCE.md § "Signing date".
- **Former form origin** (`kind: prior_form_origin`): with no older form files
  supplied, the engine rebuilds our former forms from the corpus' first drafts
  on our paper. Each recurring wording is put to you once: is it really OUR
  former language, not a counterparty form that recurs? Answer `{"ours": true |
  false, "reason": "<one sentence>", "basis": "agent"}`; when in doubt, `false`.
  It counts only after the blind check (`playbook judge --check
  prior_form_origin`, a separate `claude-opus-5-5` / `xhigh` agent, then
  `judge-apply --check`). See REFERENCE.md § "Former form origin".
- **Sub-split** (`kind: subsplit`): queued while mining, once per distinct text
  of a classified clause one of whose sentences reads like a second clause type
  (term with renewal, entire agreement with severability). Partition its
  numbered units into consecutive spans of one clause type each, `{"split":
  true, "spans": [{"start": "u0", "end": "u1", "taxonomy_id": "..." | null},
  ...], "reason", "basis": "agent"}`, or answer `{"split": false, "reason",
  "basis": "agent"}`; when in doubt, no split (a false boundary is worse than a
  mixed clause). It cuts the clause only after the blind check (`playbook judge
  --check subsplit`, a separate `claude-opus-5-5` / `xhigh` agent, then
  `judge-apply --check`). See REFERENCE.md § "Sub-split".
- **Absence check** (`kind: absence_check`): a sample (at most 40) of the clause
  types the engine counted as verified absent from a signed deal, queued by
  `judge` after mining. Say whether the clause is really absent from the signed
  text shown: `{"absent": true | false, "reason": "<optional, one sentence>"}`.
  Nothing waits on it and it changes no playbook text; the scorecard reports
  how many of the sample you found present (`absence.wrong`), and any such item
  means the engine's guard must be lowered. See REFERENCE.md § "Absence check".
- **Re-segmentation check** (`kind: resegment_check`): a sample (at most 60) of
  the splits and joins the engine's re-segmentation pass made, queued by
  `judge` after mining. Say whether a split puts the text under the right
  clause type, or whether two passages are one clause: `{"resegment_ok": true |
  false, "reason": "<optional, one sentence>"}`. Nothing waits on it and it
  changes no playbook text; the scorecard reports how many of the sample you
  found wrong. See REFERENCE.md § "Re-segmentation check".

**The blind check (Step 6b).** Every drafted equivalence verdict is then
checked by a separate agent pinned to `claude-opus-5-5` at `xhigh` effort
(never the drafter):

```bash
playbook judge --check equivalence $OUT --config <config>
# Agent (a DIFFERENT agent, claude-opus-5-5 / xhigh): answer each line of
# $OUT/judge/check-pending.jsonl with the same part-by-part judgment,
# {"key","parts","additions","reason","model","effort"}
# (the model id you actually ran on) into $OUT/my-checks-<date>.jsonl, then:
playbook judge-apply $OUT --check $OUT/my-checks-<date>.jsonl
# A disagreement lands in $OUT/judge/adjudication-pending.jsonl; a FRESH
# claude-opus-5-5 / xhigh agent answers it the same way.
```

`--allow-checker-model` overrides the pinned model/effort explicitly;
`playbook judge --check equivalence --api` answers both queues through the
API when credentials resolve. Checks never block: an unchecked draft is still
projected (`check: null`) and `playbook scorecard` reports it as unchecked.
An owner correction is re-applied with `"basis": "owner"` and wins.

**Low-confidence verdicts:** mark `needs_review: true` in the verdict as your
audit trail. **It is not read by any gate today** (see REFERENCE.md
Guardrail 2). If a doubtful call needs a human's eyes this round, say so in
your round summary to the human running this skill.

`needs_review` is **not** a valid OPF observation enum value — do not let
un-applied `needs_review` verdicts reach `project`. The drain loop must finish.

**Fresh queue each round:** `pending.jsonl` is rewritten from scratch each
`playbook judge` run. Do not accumulate across rounds.

**Termination guard:** the pending count must strictly shrink every round.
If it fails to shrink for 2 consecutive rounds, STOP and diagnose — do not
keep re-emitting the same verdicts. `playbook judge` now prints a WARNING
when pending items are re-queues of stored verdicts that failed replay
validation (bad enum value, wrong `basis` — see REFERENCE.md for the
exact enums); `judge-apply` also rejects those verdicts
up front with a line number. A queue that will not drain is a malformed-
verdict bug, never something to wait out.

**Rubric staleness:** `playbook judge` also reports stored verdicts whose
rubric no longer matches the one in force ("N stored verdicts were made under
an older rubric") and stored verdicts carrying no rubric version at all. The
first group is re-queued and must be re-judged; the second is the
pre-versioning bank, replayed but of unknown validity. Neither is a
malformed-verdict loop, and both are expected to grow the queue on the round
after a taxonomy or rubric edit. See REFERENCE.md § "Rubric versions".

### Step 7 — Project the playbook

Once `pending.jsonl` is empty:

```bash
make docker-run CORPUS=./corpus OUT=./out \
  ARGS="mine /work/corpus --config /work/corpus/playbook.config.yaml --out /work/out"
make docker-run CORPUS=./corpus OUT=./out \
  ARGS="project /work/out --config /work/corpus/playbook.config.yaml"
```

`mine` replays the verdict store to populate full semantics. `project` compiles
L5 (playbook assembly) deterministically from the observation store, and also
writes `out/coherence_flags.json` — the fragment-quarantine warn list: one
`warn` flag per clause type that had sub-sentence fragments (page-number
artifacts, a bare heading with no body) excluded from the playbook (issue
#210). It is `[]` only when nothing was quarantined; check it — each flag
names how many observations of that clause type the playbook does not carry.

### Step 7a — Posture interview (Rung 1) — OPTIONAL, route B or on request

Run this step only on Route B, or when the user asks for it at any point (the
closing of Step 9 tells them they can). A route A run never waits for it.

Everything before this was derived from the corpus. Posture cannot be: it is
*forward-looking intent*, and no pile of past agreements contains it. This is
why a freshly projected playbook always has `posture: {}` — not a failure, just
the boundary of what derivation can know (OPF-SPEC.md §7).

**Never ask an open-ended question.** Every question is presented as
multiple choice with options computed from the corpus you just mined, and the
free-text escape is always available (`AskUserQuestion` renders an "Other"
choice automatically — never remove it, and never tell the user to type instead
of choosing). A blank "what is your risk appetite?" prompt makes the user do the
analysis you already did for them.

**Compute the options before asking.** Read `$OUT/observations.jsonl` and
`$OUT/round_moves.jsonl` and turn them into concrete choices:

```bash
# reversal candidates (seeds `sacred_clauses`), outcome + provenance mix
# (`risk_appetite`/`leverage`), and rounds-to-settle per document (`rounds`)
PATH="$PWD/.venv/bin:$PATH" python3 - <<'PY'
import json, collections, statistics
from pathlib import Path
from playbook_engine.config import load_config
from playbook_engine.taxonomy import load_taxonomy

D = "OUT_DIR_HERE"
CONFIG = "CONFIG_PATH_HERE"  # the same playbook.config.yaml passed to `mine`/`project`
obs = [json.loads(l) for l in open(f"{D}/observations.jsonl") if l.strip()]
pb  = json.load(open(f"{D}/playbook.opf.json"))
titles = {c.get("taxonomy_id") or c.get("id"): c.get("title")
          for c in (pb["evidence"].get("clauses") or [])}

# Same exclusions `playbook floor propose` applies (issue #106/#129) — an
# UNCLASSIFIED reversal (taxonomy_id None) is segmentation debris, and a
# STRUCTURAL one (taxonomy_id curated `structural: true`, e.g. Parties &
# Recitals) is administrative framing, not a negotiating position. Leaving
# either in makes them look like the corpus's biggest fights when they are
# not real candidates at all.
structural_ids = frozenset(
    e.id for e in load_taxonomy(load_config(Path(CONFIG)).taxonomy_path).entries
    if e.structural
)
rev = collections.Counter(
    o.get("taxonomy_id") for o in obs
    if o.get("outcome") == "proposed_then_reversed"
    and o.get("taxonomy_id")
    and o.get("taxonomy_id") not in structural_ids
)
print("most REVERSED:", [(titles.get(k, k), v) for k, v in rev.most_common(8)])

# Rank the SECOND axis too — see the warning below. A clause that is usually
# ABSENT barely registers as reversed, because it was never there to fight over.
def doc_of(o):
    c = o.get("citation"); return c.get("document_id") if isinstance(c, dict) else None
docs = {doc_of(o) for o in obs} - {None}
seen = collections.defaultdict(set)
for o in obs:
    if o.get("taxonomy_id") and doc_of(o): seen[o["taxonomy_id"]].add(doc_of(o))
absent = sorted(titles, key=lambda t: len(seen.get(t, ())))
print("most ABSENT:", [(titles[t], f"{len(seen.get(t,()))}/{len(docs)}") for t in absent[:8]])
print("provenance:", dict(collections.Counter(o.get("provenance") for o in obs)))
rm = [json.loads(l) for l in open(f"{D}/round_moves.jsonl") if l.strip()]
per = collections.defaultdict(int)
for m in rm:
    if m.get("round"): per[m["document_id"]] = max(per[m["document_id"]], m["round"])
v = sorted(per.values())
print("rounds/doc: median", statistics.median(v), "mean", round(statistics.mean(v),1),
      "p90", v[int(len(v)*0.9)-1], "n", len(v))
PY
```

**Ask in order of importance, not in spec order.** OPF-SPEC.md §7 numbers the
questions 1–6, but only one of them creates hard-binding content. Lead with it:

| Order | id | Why it ranks here |
|---|---|---|
| 1 | `sacred_clauses` | **The only answer that can become hard-binding.** A bare clause-type name writes straight into signed `floor.invariants`, forcing the outcome on every future review — but a sentence-shaped item does NOT self-promote (see the rules below). |
| 2 | `risk_appetite` | Governs the default disposition on every non-material change — the most-exercised sentence in the Posture. |
| 3 | `leverage` | Frames whether the model argues from strength or accommodation. |
| 4 | `rounds` | Sets when to escalate rather than keep trading. |
| 5 | `flexible_clauses` | The mirror of Q1, but soft — shapes concession order, binds nothing. |
| 6 | `audience` | Style of the rationale, not the substance of the judgment. |

`flexible_clauses` "binds nothing" in `floor.invariants`, but it is not inert:
floor candidates whose clause type you name here are written to
`floor.candidates.json` already marked `"decision": "rejected"`, attributed
back to this answer — you can still sign one with `playbook floor sign`.

Batch them as **two `AskUserQuestion` rounds** (the tool takes at most 4
questions and 2–4 options each): rounds 1–4 first, then 5–6. Do not send six
separate prompts.

**Write options at medium depth.** Each option label is a short phrase; each
`description` states what choosing it *commits the playbook to*, and cites the
corpus number behind it. Not `"Collaborative"` — rather
`"Collaborative — we usually want the placement"` with a description naming
what share of *this run's own* observations are on our own paper — a past
corpus measured 94% that way. **That 94% is this document's illustration, not
a value to reuse.** Recompute the real figure from `$OUT/observations.jsonl`
(the `provenance:` counts the analysis script above just printed) immediately
before you write the sentence — not from memory, not from an earlier round of
this same interview, and never by echoing this example. Say which population
you measured: percent of *observations* and percent of *documents* answer
different questions and can diverge by several points (a clause type can be
near-universal by observation count while still missing from a meaningful
share of documents) — name the one you're citing so a reader can tell which
denominator produced the number.

**Order options within a question by what the corpus supports**, most-supported
first, so the likely answer is the first thing read. Never pad to four options
when two are honest.

**Rank the sacred-clauses options on BOTH axes — reversal count AND absence
rate.** This is the one mistake in this step that is easy to make and hard to
notice. Ranking candidates by "most reversed" surfaces the clauses that get
*fought over*, and is structurally blind to the clauses that are silently
*missing* — a clause that is not in the document cannot be reversed, so it
scores zero on the axis you are sorting by, no matter how badly it is needed.
Measured on a real corpus: Limitation of Liability appeared in **9 of 43
documents (20%)** — the single most-absent clause — and drew only 4 mentions
across 2,662 observations, so a reversal-ranked option set omitted it entirely
while the user's actual top hard line was *"limitation of liability must always
be present."*

So offer both kinds and say which kind each is:

- **"don't let them weaken X"** — from the reversal ranking; X is present and
  contested.
- **"X must be present at all"** — from the absence ranking, **only for a clause
  the taxonomy says belongs in this agreement type**; the Floor's job here is
  to fix what the history got wrong, not to encode it. Say the absence rate out
  loud in the option description ("present in 9 of 43 — your history is the
  argument FOR this hard line, not against it").

**Absent does not mean wanted.** The absence ranking only says a clause is
missing from many documents; it does not say it should be there. Before you
offer "X must be present", read X's `description` in the taxonomy
(`$OUT/playbook.opf.json` → `taxonomy.entries[]`, or the taxonomy YAML). If it
says the clause is normally absent, to be flagged if a counterparty introduces
it, or that it undercuts the agreement (a mutual NDA's limitation of liability
or residuals clause is the typical case), the high absence rate is the playbook
working as intended: offer **"never accept X"** instead (a refuse line), or
nothing at all. If the description is silent either way, offer neither
direction as a default and ask which way the owner wants it. Never present a
clause as a must-have because it is the most-absent one.

An absence-shaped invariant is often the most valuable thing in the whole
Floor, precisely because the corpus cannot propose it: the corpus is the record
of it not happening.

**Write the answers to a file as you collect them**, then apply them. The
interview is the expensive thing to lose — a crash mid-way should never cost
the user their answers:

```bash
# Question ids, if you need to confirm them:
playbook posture questions

# Write $OUT/posture-answers.json as you go, then:
playbook posture interview $OUT --answers-file $OUT/posture-answers.json --signed-by "<the human's name>"
# Docker form (CORPUS=./out is the harmless Route B placeholder from the
# mechanical caveat under Step 0 — posture interview never reads /work/corpus):
# make docker-run CORPUS=./out OUT=./out ARGS="posture interview /work/out --answers-file /work/out/posture-answers.json --signed-by '<the human's name>'"
```

Rules that are easy to get wrong:

- **Three answers is enough — and also the enforced minimum.** Each answered
  question becomes one sentence of `posture.system_prompt`. Skipping questions
  is legitimate; inventing answers is not. But fewer than 3 answers is
  rejected by `posture interview` (OPF §7) — make sure at least three
  questions get answers before you submit.
- **Show the binding note before you ask Q4, word for word.** Q4 is the one
  answer with binding force, and `playbook posture questions` prints the
  `binding_note` that goes with it. Put that note in front of the user in the
  same message as the question (as plain text, not folded into an option
  description), and wait for the answer. Do not paraphrase it away and do not
  ask Q4 as one of four quick-pick questions without it.
- **How Q4 is read.** Separate clause names with `;` or `,` (a comma inside
  parentheses does not split). A non-answer — "none", "n/a", "not sure", "tbd"
  — signs nothing. Each name is matched against the playbook's own taxonomy by
  id or label (case, plurals and "&"/"and" are ignored); a match is stamped
  with `x_taxonomy_id` so the line is tied to its clause. A name that matches
  nothing is still signed as a plain "Do not concede on ..." line, with no clause
  tie. A name that points the other way — "no limitation of liability",
  "uncapped liability", "unilateral termination" — is signed as **"Never accept
  ..."**, not as a hold-firm line. A name that starts "never", "not", "don't",
  "without" or "avoid" is **not guessed at**: `posture interview` prints a
  `floor sign` command so the owner words it themselves. `posture interview`
  prints every statement it is about to sign *before* it writes anything, and
  `--signed-by "<the human's name>"` records who signed them (`x_signed_by`);
  without it the command refuses to sign them (2.0.0+). **Read the printed
  statements back to the user and confirm each says what they meant**, or stop
  and fix the wording with `floor sign`.
- **Q4 is different in kind, and signs itself — for name-shaped items.** Naming
  what is non-negotiable is a human authoring a hard line in natural language,
  so a bare clause-type name ("Uncapped liability") is written **directly into
  signed `floor.invariants`**, attributed to the interview. This is *not* the
  auto-promotion OPF-SPEC.md §3.7 rule 4 forbids — that rule bars promoting a
  **compiler-derived** candidate without an explicit accept. A human-authored
  statement's sign-off is the act of writing it. Do not ask the user to
  "confirm" Q4 a second time in Step 7b; it will render there as an inert
  already-signed row.
- **A sentence-shaped Q4 item does NOT self-promote.** The rule above only
  covers a short clause-type name. An item longer than 7 words, or containing
  "if"/"unless"/"must"/"shall"/"provided", is skipped from promotion instead
  (issue #104) — the templated "Do not concede on {item}." would garble a
  conditional statement into a fail-closed invariant that doesn't say what the
  human meant. `posture interview` prints a `playbook floor sign ...` WARN
  naming the exact command instead of writing anything. This is not a rare
  edge case: the absence-shaped wording this very step recommends below
  ("limitation of liability must always be present") IS sentence-shaped and
  hits this path. Always run the printed command and confirm the invariant
  landed — `jq '.floor.invariants[].id' $OUT/playbook.opf.json` — before
  treating the answer as signed.
- **Re-running adds and keeps; it never removes.** The same statement always
  resolves to the same id — never a duplicate (a repeated id is a blocking
  validator error, §3.13) — and a line the owner edited on the page is left as
  edited. A re-run with the SAME (unchanged) answers file is a true no-op end
  to end: `posture.version` is left untouched too, and so is the Posture text
  (issue #132) — nothing is written, so re-offering the interview "just to be
  safe" never inflates the version.
- **Dropping a Q4 name does NOT drop its hard line.** If the user's new answer
  no longer names something an earlier run signed, the line stays binding in
  `floor.invariants` and `posture interview` prints a WARN naming it. Tell the
  user plainly, and if they want it gone run the printed command, with the
  human's own name:
  `playbook floor retire $OUT --id <invariant-id> --signed-by "<the human's name>"`.
  That removes the line and records who retired it and when (`floor.x_retired`);
  later re-runs will not sign that id again. This is the only sanctioned way to
  remove a hard line.
- **`posture.version` only carries forward on its own when OUT_DIR is
  recompiled in place** (Route C reuses the same out-dir, so `project`'s
  carry-forward keeps the version climbing automatically — nothing to do
  here). A re-derivation into a **different or wiped** OUT_DIR has no prior
  Posture of its own to bump from, so a plain re-run there silently restarts
  at `version=1` — an OLDER number than the playbook it's meant to supersede
  (issue #126). Before running the interview into a new/wiped OUT_DIR, check
  whether a prior playbook exists and read its `posture.version`; if so, pass
  it forward: `playbook posture interview $OUT --answers-file ... --base-version
  <prior playbook's posture.version>`. This makes the new version
  `max(OUT_DIR's own version, --base-version) + 1`, so the counter only ever
  moves forward.

**If the human is not available**, stop here. Do not fabricate a Posture. Leave
`posture: {}`, note it as pending human input in your round summary, and say
plainly that the playbook is a complete evidence-only document (Rung 0) that can
ship as-is — evidence is advisory by contract (OPF-SPEC.md §5), and a consumer
that wants binding guidance asks for a Posture and a Floor.

**What a consuming review application sees at Rung 0:** stopping here is a
legitimate endpoint. `contract-toaster` accepts an empty `posture` and runs the
review on the Evidence alone (its review pipeline always passes
`accept_empty_posture=True`, so there is no refusal and nothing to opt into).
What it loses is binding guidance: with no Posture and no Floor the reviewing
model weighs the precedent without the owner's stated intent or walk-away lines.
Say this to the user before they walk away.

### Step 7b — Floor: propose, then let the human sign (Rung 2)

Every ask the user's own history reversed is a *candidate* hard line — a pattern
the compiler may surface but must never assert on its own.

```bash
playbook floor propose $OUT --config $CORPUS/playbook.config.yaml
# writes $OUT/floor.candidates.json + a summary table.
# --config is OPTIONAL — pass it whenever a config is available; it supplies
# the taxonomy, so candidates classified under a 'structural: true' entry
# (e.g. Parties & Recitals) are excluded. If the user genuinely has only an
# out-dir (Route B, no config), omit --config and run the command as-is —
# structural exclusion silently turns off, so warn the user that structural
# entries may appear among the candidates and must be rejected in review
# (issue #106).
# --min-deals (default 2) additionally requires a reversal be corroborated
# across at least that many distinct documents before it becomes a candidate.
```

`floor propose` is a **review artifact only**. It never writes to the OPF `floor`
section and never promotes a candidate. Accepting is a human act, and it goes
through `floor sign` (and removal through `floor retire`) — do **not** hand-edit
`floor.invariants`. Read the
printed table (or `$OUT/floor.candidates.json`, where each candidate carries
its evidence citations) with the human, one candidate at a time, and for each
one they want as a hard line, sign it (below) using the candidate's
`statement` or their own wording. A candidate nobody signs simply reappears
the next time you propose — **nothing expires unreviewed** — so they can stop
halfway without losing anything or leaving a landmine.

**A conditional hard line needs `floor sign`'s own wording, not a template.**
The Posture interview's Q4 and a derived candidate only ever produce "Do not
concede on {clause type}." — fine for an unconditional rule, but a real hard
line is often conditional ("limitation of liability, *if present*, must not be
unilateral in the counterparty's favor"), and a template can't express that;
forcing it through one just garbles the sentence. Whenever the human settles on
a hard line — a candidate they accept or one they dictate — show them the
EXACT statement you are about to sign and get an explicit in-chat "yes, sign
it" before running the command: `floor sign` writes it into the Floor
immediately, so this confirmation is the only human-in-the-loop check before it
takes effect. Then write it down **verbatim**, with `--signed-by` naming the human who just
confirmed it (required — the command refuses to run without it):

```bash
playbook floor sign $OUT --statement "Limitation of liability, if present, must not be unilateral in the counterparty's favor." --signed-by "<the human's name>"
# Optional: --id a-slug, --rationale "legal justification only", and --clause TAXONOMY_ID
# (validated against --config's taxonomy — pass --config when you use --clause)
```

`--clause` is also what ties the hard line to its clause in the playbook's
hard-rule `manifest` and in that clause's critic dossier. Three more optional
flags make the rule machine-checkable for the consuming reviewer, and only when
the human states them: `--requires-presence` (the clause's absence is itself a
hard rejection), `--condition '<json>'` (one of `{"type": "required_phrases",
"phrases": [...]}`, `{"type": "numeric_bound", "pattern": "<regex with one
capture group>", "max": n}` or `{"type": "cross_reference", "clause_id": "..."}`;
unstated means judged by the model), and `--proof "<what satisfies the rule>"`
(repeatable). Never invent them. `--requires-presence` and any non-judged
`--condition` need `--clause` too: a rule with no clause has nothing to check
and `floor sign` refuses it. `floor sign` re-derives the manifest and the
dossiers for you.

`--signed-by` is recorded as a structural `x_signed_by` field, not folded into
`--rationale` — `playbook validate` warns on any `floor.invariants` entry that
carries neither this nor a Posture-interview attribution
marker, so never type a placeholder name; use the human's own. `--rationale` is
legal justification ONLY, never the signer's name or a sign-off date: it ships
verbatim into every consumer's model-facing review prompt, while `x_signed_by`/
`x_signed_at` never do. `floor sign` refuses a `--rationale` that repeats the
`--signed-by` name (issue #209) rather than let attribution leak into it.

Re-running with the identical `--statement` under the same id is a no-op;
re-running with a different `--statement` under an id that already carries one
is refused, never silently overwritten: retire the old one first with
`playbook floor retire $OUT --id <id> --signed-by "<the human's name>"`. This is the ONLY sanctioned way to put
a hand-authored statement into `floor.invariants` outside of Q4 —
never hand-edit `floor.invariants` directly, even for
a one-word fix.

Keep the Floor small. §3.7.1's admission test is the standard — a Floor
invariant is something that forces the outcome on every review, fail-closed, so
a bloated Floor turns into noise the consumer must still evaluate on every run.

**Same caveat for an empty Floor:** if `floor.invariants` stays empty,
`floor_judge` has nothing to check — hard-line enforcement is inert for any
review this playbook drives (no Binding block, no fail-closed coverage, no
invariant that can ever force a `REQUEST_CHANGE`). That is valid Rung 0 OPF,
not a defect, but tell the user plainly: an empty Floor is not merely
advisory, it is *absent* enforcement, and they should know that before
deciding to stop here.

### Step 8 — Validate (must exit 0)

None of Steps 8-9 read `/work/corpus` — `CORPUS=./out` below is the harmless
Route B placeholder from the mechanical caveat under Step 0 (`make docker-run`
always mounts `CORPUS`, so a Route B user with no corpus directory needs a
real path to point it at; `./out` already exists). Route A/C users may
substitute their real corpus path instead — it makes no difference here.

```bash
make docker-run CORPUS=./out OUT=./out ARGS="validate /work/out/playbook.opf.json"
```

A non-zero exit here means the pipeline is not done. Common causes:

- Residual `needs_review` verdicts that were not applied — drain the loop.
- Schema violations in a verdict — fix the malformed verdict and re-apply.

Do not paper over validation failures. Fix the root cause.

### Step 9 — Build index.html, run the residue check, and close

**First, fold in any edits the user made in the page.** If `$OUT/overrides.json`
exists, run `apply-overrides` - always, never only when the file looks newer: a
`posture interview` re-run with the same answers regenerates the Posture text
and makes the playbook the newer file, silently dropping an edit that was
already applied, and `apply-overrides` is a no-op for edits already in effect.
The file holds the user's confirmed or changed model judgments and edited
Posture/Floor text. The engine recomputes the digest, dossiers and
`identity.content_hash`; you never edit the playbook by hand:

```bash
test -f "$OUT/overrides.json" && \
make docker-run CORPUS=./out OUT=./out ARGS="apply-overrides /work/out"
make docker-run CORPUS=./out OUT=./out ARGS="validate /work/out/playbook.opf.json"
```

A rejection (a malformed file, an id the playbook no longer carries after a
re-derivation, or an edit to a signed or interview-attributed Floor field) changes
nothing: read the one-line reasons it prints, tell the user which entries to
drop, and continue without them. `playbook project` is lenient: it skips such
entries, reports how many and why, and projects the rest, so a re-derivation
never stops on the optional review file.

**Then build the page:**

```bash
make docker-run CORPUS=./out OUT=./out ARGS="view bundle /work/out"
```

Writes exactly **one** human-readable artifact, self-contained, no network
(open it from the host — the container has no browser):

- `$OUT/index.html` — the **playbook and an optional editor**, in five tabs:
  **Start here** (what this is, the playbook's identity, file paths, the toaster
  install steps), **Playbook** (Posture, Floor and the digest per clause),
  **Evidence** (per clause: how each deal's draft opened, what was signed, the
  signed variants, the openings not signed as proposed, the refused asks, the
  clause types with no evidence), **Review (optional)** (the shortest useful
  list of model judgments — the `vs_standard` labels the consuming model is
  shown, worst first — each with Confirm / Change label / change one part
  (each with the owner's reason, which the digest then carries) / note; and,
  when older forms of ours were supplied, an optional **"Why we changed this"**
  field per clause that appears in one, in the owner's own words — the only
  reason the playbook ever gives for a change; leave it blank unless the owner
  has one) and **Posture &
  Floor** (the authored text, with edit fields). Edits save to
  `$OUT/overrides.json`: the page's **Connect folder** button (Chrome, Edge)
  writes it straight into the out-dir on every change, and **Download edits**
  (Safari, Firefox) saves the same file for the user to drop there. The page
  also embeds the CANONICAL OPF JSON plus digest verbatim in
  `<script type="application/json">` blocks (ids `opf-canonical`/`opf-digest`).
  It takes no alias map by design — it embeds the canonical JSON, so
  resolving real names would break hash verification. **This is NOT a
  guarantee of pseudonymization.** `known_entities` matching is best-effort
  (whole-word, contiguous-sequence — see the verbatim-spelling requirement
  above); a misconfigured or incomplete `known_entities` list leaves real
  counterparty names in this file (skill-QA finding #57, 2026-08-24: hundreds
  of real-name occurrences reached `playbook.opf.json`/the page this way). Run
  the **mandatory residue check** below before treating its *names* as scrubbed (it does not cover contact data).
  The engine has no command that anonymizes a playbook for public release;
  treat anything leaving the org as needing its own review.

The digest — the model-facing projection — is the `digest` section inside
`playbook.opf.json` (for a 0.6 playbook, `digest_version` 5: per clause our
standard, how many deals opened with it and kept it, the signed variants (each
with how many were conceded from our standard and how many signed as proposed;
the variants judged equivalent to our standard collapse into one entry), the
refused asks and the openings not signed as proposed, grouped by exact
normalization with distinct-deal counts and citations, a `standard_history`
(each older form of ours with its in-use dates, how its clause compares with
today's standard part by part, and how many deals opened on it, kept it and
moved to today's; our own former wording is never a "changed opening"), plus the clause types
with no evidence at all; verdict-free except the one judged `vs_standard` judgment on each text, carried as its label plus a compact part map (one token per part of our standard, one per addition) a one-sentence reason and `settled`, how settled the judgment is (`agreed`, `adjudicated`, `unchecked` or `owner`, derived from its basis and blind check; the collapsed equivalent entry carries `settled_counts`); target ~40K tokens). There is no standalone digest file.

The bare `$OUT/playbook.opf.json` remains the **canonical source of truth on
disk** — the page contains it, never replaces it. A consumer extracts the
`opf-canonical` block, JSON-parses it, and verifies `identity.content_hash`
against `playbook_engine.canonicalize.content_hash`.

**Mandatory residue check (issue #136) — run before sharing anything from
this step; it checks registered *names* only, not contact data.** `$OUT/alias_map.json` (written by `mine
--entity-registry`, see "Born-safe sidecar" above) holds every real name the
registry actually registered. A plain substring search for those values is
NOT enough: `pseudonymize_text` registers whatever spelling
`provenance.known_entities` configured even when that spelling never
actually matched the corpus (the exact-spelling trap above) — so a
misconfigured entry's `alias_map` value is the WRONG spelling, and grepping
canonical output for the wrong spelling finds nothing even when the
right-spelled real name is sitting there unredacted (confirmed: this is
precisely how skill-QA finding #57 slipped past an earlier, naive version of
this check). `find_residue` (`playbook_engine/entity_registry.py`) instead
matches on each registered name's *distinctive word tokens* individually
(case-insensitive, whole-word, stopword/short-word filtered) rather than the
full phrase in registered word order — so a stopword-stripped or
reordered registration still catches the real spelling wherever it shares a
distinctive token (e.g. registering `"Example Institute Fictional City"`
still flags `"Example Institute of Fictional City"` in the output, because
`"Fictional"`/`"City"` are common to both):

```bash
PATH="$PWD/.venv/bin:$PATH" python3 -c "
import json, pathlib
from playbook_engine.entity_registry import find_residue

alias_map = json.loads(pathlib.Path('$OUT/alias_map.json').read_text())
texts = {
    p: pathlib.Path(p).read_text()
    for p in ('$OUT/playbook.opf.json', '$OUT/index.html')
}
hits = find_residue(alias_map, texts)
if hits:
    print('RESIDUE FOUND — do not share:')
    for path, name, token in hits:
        print(f'  {path}: {name!r} (matched distinctive token {token!r})')
else:
    print('no residue — no distinctive token of a registered name appears in the canonical output.')
"
```

A hit means a real name likely survived pseudonymization; fix
`known_entities` (verbatim spelling — see above), re-run `mine`, and
re-check. A clean result does **not** make `index.html` "shareable": the
engine pseudonymizes the *names* you registered and nothing else — it does
not scrub contact data (e-mail domains, phone numbers, postal addresses),
which can still identify a counterparty, and this check cannot see it.
Anything leaving the org needs its own review. Three honest
limits, not overclaimed: (0) names only — contact data is out of scope for
both the pseudonymizer and this check; (1) a hit can be a coincidental match of a
short/common word that slipped the stopword filter — read the flagged token
in context before assuming a leak; (2) an empty result confirms only that no
distinctive token of a name `known_entities` was told about survived — it is
not exhaustive over every name-shaped string, and a name with no token
distinctive enough to survive the filter (e.g. registered only as `"State
University"`) cannot be checked this way at all.

**Before you hand the result over, say what is and is not in it.** If
`posture`/`floor` are still empty, say so explicitly and offer Step 7a rather
than filing it as a defect: evidence-only is Rung 0, a legitimate endpoint,
not an unfinished state. Remind the user what that means downstream too: a
consuming review application will either refuse until an operator opts in
(empty Posture) or run with no hard-line enforcement at all (empty Floor) —
see the consumer notes under Step 7a/7b. A playbook in a retired format
(OPF 0.1–0.5) is rejected by `playbook validate`; re-project it from its
out-dir (`playbook project`). List anything still unresolved — quarantined
documents you accepted, unknown aliases, a thin `floor.candidates.json` — by
name in your round summary.

**Close — always, in this order** (this is the "Closing" beat of "The standard
flow"; do it even when you stop early, as long as `playbook.opf.json`
validates). Use the user's real host paths — `$HOST_OUT` is the host directory
you mounted as `OUT` (an absolute path), never the container's `/work/out`:

```bash
# (a) open the page in the default browser; skip with a note when headless
case "$(uname -s)" in
  Darwin) open "$HOST_OUT/index.html" ;;
  Linux)  if [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then xdg-open "$HOST_OUT/index.html"; \
          else echo "no display here - open $HOST_OUT/index.html in a browser"; fi ;;
  MINGW*|MSYS*|CYGWIN*) start "" "$HOST_OUT/index.html" ;;
esac
# (b) print the absolute paths
echo "playbook: $HOST_OUT/playbook.opf.json"
echo "page:     $HOST_OUT/index.html"
# (c) the toaster install steps, from the engine's one constant
make docker-run CORPUS=./out OUT=./out ARGS="install-steps --file $HOST_OUT/playbook.opf.json"
# (d) one line
echo "Reviewing the model's judgments in the page is optional - what was derived stands as it is."
```

(a) opens the page, (b) names both files, (c) prints the numbered install steps
for the exact file to upload, (d) is the one optional-review line — then say
what is and is not in the playbook (below) and stop.

### Correcting a result after you have read it

Corrections to the model's clause-level judgments (the `vs_standard` labels), and
to the Posture and Floor text, belong in the **Review** and **Posture & Floor**
tabs of `index.html`: the user makes them there, they save to `overrides.json`,
and Step 9 folds them in. Everything else is corrected at the input, and you
re-run the affected stages.

- A **document-level fact** (provenance, which version is the signed one,
  version order): set it by hand in the deal's own
  `$CORPUS/<deal-folder>/hints.yaml` with the agent's own file tools (see
  "Running commands" above).
- A **verdict** you now disagree with (a clause's classification, a
  provenance call, a scope decision): write a corrected verdict for the same
  `key` and `judge-apply` it — the store keeps the last record per key, and the
  stage cache refuses to replay a document built on the overwritten one. For a
  segmentation, re-issue the document's verdict and `segment-apply` it.

Then re-judge, re-mine and re-project:

```bash
make docker-run CORPUS=./corpus OUT=./out \
  ARGS="judge /work/corpus --config /work/corpus/playbook.config.yaml --out /work/out \
        --entity-registry /work/out/entity_registry.json"
# Agent: judge any new pending items, write $OUT/correction-verdicts.jsonl
make docker-run CORPUS=./corpus OUT=./out \
  ARGS="judge-apply /work/out --verdicts /work/out/correction-verdicts.jsonl"
make docker-run CORPUS=./corpus OUT=./out \
  ARGS="mine /work/corpus --config /work/corpus/playbook.config.yaml --out /work/out"
make docker-run CORPUS=./corpus OUT=./out \
  ARGS="project /work/out --config /work/corpus/playbook.config.yaml"
make docker-run CORPUS=./corpus OUT=./out ARGS="validate /work/out/playbook.opf.json"
make docker-run CORPUS=./corpus OUT=./out ARGS="view bundle /work/out"
```

`project` carries the prior `playbook.opf.json`'s `posture`/`floor` forward
**verbatim** (issue #123), so a signed Floor survives this recompile — nothing
here re-wipes it — and folds `overrides.json` in again, so the user's edits in
the page survive too. `view bundle` is the last line on purpose: `index.html` is
whatever Step 9 last wrote, which is stale after a correction round.

---

## Guardrails

- **No manual step is ever a gate.** The model's judgments stand unless the
  owner overrides them; review in `index.html` is optional, and nothing in a run
  (nor in the final re-derivation) waits for it. Never ask the user to
  review something as a condition of finishing, and never write an owner
  override yourself — the page does, with the user's own click.
- **Do not fabricate legal content.** Every verdict must be traceable to the
  actual clause text. Low-confidence judgments are flagged, not invented.
- **Unknown entity aliases** (party names not on the known-alias list) must be
  listed for human review — do not silently assume they are "us".
- **Real corpus stays out of git.** Stage under the user-owned cache dir
  (`playbook stage` defaults to `~/.cache/playbook-engine/staging/<corpus-name>`,
  not the world-readable `/tmp`) and keep local scratch files out of the repo (add
  any local scratch dir to `.gitignore`). Never commit corpus files or
  derivation outputs.
- **Token efficiency.** Deduplicate clauses by content hash before judging;
  `playbook judge` does this automatically. Judge changed hunks, not full
  documents. Use `--plan-only` to get a genuine before-the-fact estimate of
  judgment token cost — but note it is not a dry run for LLM segmentation,
  which it performs and bills for real on a cache miss; no tool in this repo
  forecasts that cost before spend, so see Step 5's "Plan" section for how to
  budget for it instead.
- **Posture and Floor are never derived, and never invented.** They are
  forward-looking intent; no corpus contains them. When the human is available,
  run Step 7a/7b and let them author it. When the human is not available, leave
  `posture: {}` / `floor: {}` and list them as pending human input in your
  round summary — an evidence-only playbook is a complete OPF document, not a broken
  one. The only content that may enter `floor.invariants` without an explicit
  per-candidate sign-off is the interview's own Q4 answer and a `floor sign`
  statement, because a human wrote them (OPF-SPEC.md §3.7 rule 4). A
  compiler-derived candidate NEVER auto-promotes; it becomes a hard line only
  when a human signs it with `playbook floor sign`.

---

## Reference

- `REFERENCE.md` — judge prompts, guardrails, and machine-checkable
  done-criteria.
- [`docs/QUICK-COMPILE.md`](../../../docs/QUICK-COMPILE.md) — no-LLM smoke
  run: non-engineer corpus layout guide and hints format, stub judges only
  (structurally valid, semantically blank output).
- `docs/REAL-CORPUS-DERIVATION.md` — two-phase plan/execute discipline and
  guardrails for running a real (non-fixture) derivation end to end.
