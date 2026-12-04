# Adopting OPF: from a folder of deals to a playbook your team trusts

This is the adopter's path. Each stage is useful on its own; stop wherever
you like. Time-to-value is deliberately front-loaded — the first two stages
take minutes.

## Stage 0 — See it work (1 minute once installed, no API key)

Run the [quickstart](../examples/README.md) on the committed synthetic
corpus. One-time setup (venv + `make install`, ~10 min) is Step 0 of the
quickstart — see the main [README's Installation
section](../README.md#installation) for the Docker alternative. After
that, the fixture walkthrough itself is well under a minute. You end with
a validating `playbook.opf.json` and — the part worth pausing on —
`playbook view bundle`, which writes `index.html`, the one human-readable
artifact: your hard lines, your posture and, per clause, what your deals
actually signed. That loop
(corpus → playbook → a reviewer's reading) is the whole product in miniature;
the consuming review application reads the same `playbook.opf.json`.

## Stage 1 — Point it at your own agreements

**Gather one agreement type.** One playbook covers one type (MSAs, NDAs,
affiliation agreements, ...). You need, per deal, whatever versions you
have: ideally the signed copy plus the drafts exchanged along the way.
DOCX with tracked changes is the richest signal (it carries who proposed
each change); PDF and RTF work; scans need the Docker runtime's OCR path (below).

> **Runtime note — scanned PDFs.** OCR (docling plus `ocrmypdf`) only runs
> on the `extract_blocks` ingest path: the Docker runtime with
> `segmentation.agent: true` (no API key needed) or `segmentation.llm: true`
> in `config.yaml`. The default deterministic segmenter has no OCR in any
> runtime, Docker included: a PDF with no usable text layer fails loud,
> naming that setting, rather than coming back as an empty agreement. On the
> OCR path, a PDF that docling's own OCR returns nothing for gets a second
> pass through `ocrmypdf` (tesseract) before the version is recorded as
> failed. A version that timed out is never cached as failed (in neither the
> extraction cache nor the per-deal stage cache), so the next `mine` retries
> it. Either way, check the compiled playbook afterwards:
> `corpus.documents[].x_mixed_extractors` is `true` for a deal whose versions
> came through different extractors (a common source of noisy clause
> alignment), and `x_ingest_reason` gives the per-version reason in the same
> order as `version_ingest` (for example `backend-error` for a docling
> fallback that read the file's own text layer, `ocr-recovered` for a scan
> whose text only the `ocrmypdf` pass recovered, or `timeout` / `no-text` for
> a failed version). A version that a fallback recovered after a docling
> timeout is not cached either, so the next `mine` retries docling on it.

**Lay out the corpus.** The expected shape is one directory per deal
([docs/CORPUS-LAYOUT.md](CORPUS-LAYOUT.md)). `playbook stage` recognizes a
few common shapes — that one, a `manifest.jsonl`, or CLM-style nested
folders — and stages a recognized shape directly (your source files are
only ever read, never modified). Exported from a CLM or DMS in some other
shape it can't recognize? `playbook stage` refuses and proposes a
`staging_plan.json` from the files' contents and metadata instead — you
review the plan, then `playbook stage <path-to-corpus> --from-plan
staging_plan.json` to execute it (add `--prior-template FILE` there for each
older version of your form). Nothing moves until you approve that
plan. Want the same preview-then-approve step even on a shape `stage`
would otherwise recognize? Pass `--plan-only` explicitly.

**Write the config.** Four decisions, one YAML — save it inside your corpus
folder, next to the agreement subfolders (e.g. `corpus/playbook.config.yaml`),
so it's visible under the Docker runtime's read-only mount too:

```yaml
agreement_type: { id: msa, name: "Master Services Agreement" }
baseline:
  template: template/our-msa-template.docx   # or null
  prior_templates:                            # optional: every older version of that form
    - { path: template/our-msa-2019.docx, label: "2019 form", in_use_from: 2019, in_use_until: 2021-06 }
taxonomy: builtin:cuad-base.yaml       # or your own; see below
provenance:
  our_party_aliases: ["YourCo", "YourCo Holdings, LLC"]  # every name variant you sign under
  our_authors: ["Jane Attorney", "J. Attorney", "jattorney@yourco.example"]  # the PEOPLE who redline on your side
  known_entities: ["Counterparty A Inc.", ...]           # enables born-safe pseudonymization
perspective: { party: "YourCo", counterparty_type: "Vendor" }
```

Two of these matter more than they look:

- `our_party_aliases` and `our_authors` are two different namespaces, and
  both drive attribution. `our_party_aliases` (entity/org names) drives
  provenance detection — whose paper a document is on. `our_authors`
  (personal names, initials, or emails exactly as they appear in Word
  tracked-change metadata) drives who-proposed-what attribution — which
  side proposed or moved a given change. An author matching neither list
  is recorded as `"unknown"`; it is never guessed as the counterparty.
- `known_entities` activates the **born-safe rule**: counterparty names
  listed there are replaced with stable aliases *at ingest*. Matching is
  best-effort (whole-word, contiguous-sequence), so a misconfigured or
  incomplete list can still leave real names in the output — this is not
  a guarantee of pseudonymization. Configure the list before the first
  real run, and always run the mandatory residue check (see the skill's
  Step 9) before treating any artifact as shareable. Aliasing does **not**
  cover every artifact under `$OUT`: `judge/pending.jsonl` and every
  `my-verdicts-*.jsonl` file are written from the raw, pre-pseudonymization
  source — they exist for a human to review and answer *before* the
  pseudonymization pass ever runs, so there is no aliased form to fall
  back to — treat those as sensitive too (see the skill's
  entity-registry guardrail). `normalized/<document_id>/` is stale-cleared
  and rewritten under the ALIASED document_id/version after the
  pseudonymization pass (mirroring `trail/`), so — unlike the files
  above — registered names no longer appear in it; it is still name
  pseudonymization only (contact data such as e-mail domains, phone numbers
  and addresses is never scrubbed), so it needs its own review before it
  leaves the org. The reverse
  map is written to a restricted sidecar that never enters the playbook. If
  you skip `known_entities` entirely, real names flow into every artifact,
  including the compiled playbook — configure it before the first real
  run.

**Taxonomy:** start with `builtin:cuad-base.yaml` (the genuine CUAD v1
41 categories) plus `builtin:general-commercial.yaml`, prune what doesn't
apply (`status: inactive` — never delete), or induce one from your own
corpus with `playbook induce-taxonomy` and curate the result.

**Compile:**

```sh
playbook lint-corpus ./corpus --config ./corpus/playbook.config.yaml   # catches layout problems first
playbook mine ./corpus --config ./corpus/playbook.config.yaml --out ./out
playbook project ./out --config ./corpus/playbook.config.yaml
playbook validate ./out/playbook.opf.json
```

The LLM-judgment stages run two ways — pick one
([docs/PLAN-FIRST.md](PLAN-FIRST.md)):

1. **Claude plan, no API key** (first-class path): the packaged
   `playbook-from-corpus` Claude Code skill drives the pipeline and acts
   as the judge interactively. It writes the config above for you: it
   asks a few multiple-choice questions (the corpus folder, your standard
   form if you have one, the agreement type, and which party is "us",
   offered from the names it reads in the recitals) and derives the rest,
   including `provenance` (see "Derive party names automatically" in the
   skill).

   Install [Claude Code](https://claude.com/claude-code), open this
   repository folder in it, and say: *"derive a playbook from my
   corpus"* — the skill's trigger phrases do the rest.

   (CLI users: the whole path is one command from the repo root —
   `claude "$(cat docs/prompts/create-playbook.md)"`.)
2. **Stub judges** (default): everything deterministic still
   runs; judgment-dependent fields are conservatively capped and the
   playbook is watermarked `stub_basis_present`. It is a smoke-test
   artifact: [Contract Toaster](https://github.com/contract-opf/contract-toaster) refuses it, so do not share or install it.

An `ANTHROPIC_API_KEY` does not add a third way. There is no headless
judging path today: the key only powers LLM segmentation
(`segmentation.llm`) and the equivalence blind-check queue
(`playbook judge --check equivalence --api`). With a key set, `mine` + `project`
still produce a stub-basis playbook.

## Stage 2 — Read what it found

```sh
playbook inspect ./out          # inspection report: coverage, confidence, flags
playbook view bundle ./out      # ./out/index.html: the playbook and an optional editor, one self-contained file
```

With a template, each distinct non-standard text a deal signed, opened with
or had refused also carries a `vs_standard` judgment, made PART BY PART: your
standard for a clause type is its template passages in order, and for each
one the judgment says whether the text keeps it (with the same effect, or
more or less protective) or leaves it out (and whether that helps, hurts or
does not matter), plus what the text adds. The label follows from that:
*equivalent* to our standard, *more protective*, *less protective*, *mixed*
(better in one part, worse in another) or a *different concept* (none of
your passages kept). It is judged once per text against your standard
(never per deal or per side of the table), with a one-sentence reason, and
the consuming model is shown a compact part map, so it does not redo the
comparison on every review. It lets "the same concept phrased five ways"
read as one thing instead of five. An independent model (`claude-opus-5-5`
at `xhigh` effort) checks every drafted judgment blind, label and parts, and
settles disagreements; nothing waits for you. The consuming model is told how settled each judgment is (`agreed`, `adjudicated` when the checker disagreed and a fresh agent decided, `unchecked`, or `owner`), so it can look harder at a contested label. Start from the labels that
matter: `less_protective` and `mixed`. The Review tab of `index.html` lists
exactly the judgments the consuming model is shown, worst first, each with
its part map, Confirm / Change label / change one part (each change with a
reason the consuming model reads) / a note; it is
optional and nothing waits on it. **Connect folder** (Chrome, Edge) saves your edits straight to
`./out/overrides.json` as you make them; elsewhere **Download edits** gives you
the same file to drop there. `playbook apply-overrides ./out` (or the next
`playbook project`, which skips and reports any entry it cannot apply instead of
stopping) folds it in: a part you changed re-derives the label (with your
reason when you type one; without one the model's reason, written for the
old part map, is replaced by a placeholder), a label you
set is recorded with your reason over the model's parts (the digest and the
dossiers then mark it `label_by: "owner"` and carry your reason, not the
model's), and either is re-stamped `"basis": "owner"`,
your word wins over any agent or check answer, and the digest and
`content_hash` are recomputed by the engine. `apply-overrides` rejects a malformed file, or an entry for a
text the playbook no longer carries, with the reason and changes
nothing. The Posture & Floor tab edits the authored text the same way, except a
Floor invariant you signed (change it with `playbook floor sign`) and the
attribution rationale of an interview-promoted one, which are shown read-only. A text
with no label yet is `null`, and `playbook project` says how many are left.

Judge the output the way you'd judge an associate's memo: every position
cites `document / version / clause`. Follow a few citations —
`playbook resolve-citation` verifies you're holding the exact cited bytes
(sha256 content addresses). The negotiation trails are usually where teams
have the "oh, it really *does* know" moment: round-by-round, who asked for
what, and where it landed.

## How much control do you want?

A compiled, validating playbook is already useful — everything from here
is optional, and each step buys something specific rather than being
required busywork. Think of it as a ladder: climb as many rungs as the
deal, or your risk tolerance, calls for.

- **Rung 0 — ship it as-is (0 min).** Stop right after `playbook
  validate`, before running the Posture interview. An evidence-only
  playbook — no Posture, no Floor — is a complete, legitimate OPF
  document. Evidence is **advisory by contract** (OPF-SPEC.md §5): the
  app reading it reasons over the history and is free to weigh it
  however its own rules see fit — a review engine's system prompt, a
  human reviewer's judgment. The rendered bundle says so plainly: an
  empty Posture or Floor is labelled "pending (optional)" rather than
  omitted. Stopping here is a real endpoint, not an unfinished state.

- **Rung 1 — say what you want (~10 min).** `playbook posture interview`
  asks six questions — rounds, leverage, risk appetite, sacred clauses,
  flexible clauses, audience (OPF-SPEC.md §7 has the exact wording) —
  interactively, or non-interactively via `--answers-file` for scripting.
  Answer at least three and each becomes one sentence of
  `posture.system_prompt`: soft-binding intent that shapes judgment but,
  by itself, never gates a decision (§5). The sacred-clauses question is
  different in kind: naming what's non-negotiable regardless of deal
  value is a human authoring a hard line in natural language, so a
  bare clause-type name is written directly into signed
  `floor.invariants`, with attribution back to the interview. This is
  not the auto-promotion OPF-SPEC.md §3.7 rule 4 forbids — that rule
  bars promoting a *compiler-derived* candidate (a machine inference
  read off the Evidence) without an explicit accept; a human-authored
  statement's sign-off is the act of writing it. This self-promotion
  only fires for a short, name-shaped item, though: one that reads as a
  full sentence or conditional clause (over 7 words, or containing
  "if"/"unless"/"must"/"shall"/"provided") is skipped instead (issue
  #104) — the interview prints the exact `playbook floor sign` command
  to run by hand, and nothing is written until you run it. Re-run the
  interview as often as you like: the same statement always resolves to
  the same id and updates in place, never a duplicate (a repeated id is
  a blocking validator error, §3.13).

- **Rung 2 — sign the corpus's proposals (~minutes).** Every ask your
  history reversed before signing is a *candidate* hard line — a pattern
  the compiler can surface but must never assert on its own. `playbook
  floor propose` collects them into `floor.candidates.json` and prints a
  table (folding in Rung 1's sacred-clauses answer too, if you've already
  signed one; clause types your flexible-clauses answer names arrive
  pre-marked `"decision": "rejected"`, attributed back to that answer).
  Read the table with the evidence citations beside it; for each candidate
  you want as a hard line, run `playbook floor sign` with its statement or
  your own wording — a conditional hard line ("limitation of liability, if
  present, must not be unilateral in the counterparty's favor") needs your
  words anyway, since a candidate only ever reads "Do not concede on …".
  `floor sign` records who signed it. A candidate nobody signs just
  reappears next time — nothing expires unreviewed, and nothing is inferred
  into force.

- **Rung 3 — correct the record (open-ended, optional).** There is no
  review surface to annotate; corrections go in at the input and you
  re-run the affected stages. A document-level fact (provenance, which
  version is the signed one, version order) goes in that deal's
  `hints.yaml`; a clause's classification or a provenance call you now
  disagree with gets a corrected verdict (`playbook judge-apply`; an
  equivalence label you disagree with is re-applied with `"basis": "owner"`); then
  re-mine and re-project. The Posture and Floor you authored survive the
  recompile verbatim. There's no finish line — audit one clause or every
  clause, once or after every recompile.

**Which rung do you need?** Only Rungs 1 and 2 create binding content — a
Posture (soft) or a signed Floor invariant (hard); Rung 3 only improves
the evidence those judgments rest on, it authors nothing new. Every rung
past 0 is optional and independent — sign a hard line without ever
running the interview, or run the interview and never correct a record. What makes stopping early safe is the same asymmetry
OPF-SPEC.md §5 sets out: your consuming app's own rules always keep the
last word over advisory Evidence — Rung 0 leans on exactly that — but a
signed Floor invariant is the one section a conformant consumer may never
quietly override, no matter how far up the ladder you climb.

## Stage 3 — Make it yours (posture + floor)

The concrete tools behind Rungs 1–3 above, roughly in the order you'd
reach for them:

- **Run the posture interview.** A short structured interview (rounds,
  risk appetite, what's sacred, audience) becomes `posture.system_prompt` —
  your negotiation intent, grounded in the compiled evidence.
- **Author the Floor.** The compiler *proposes* candidates from every
  ask your history reversed; you decide which become invariants, with
  `playbook floor sign`. Keep it minimal — the admission test in the spec
  (§3.7.1) exists so the Floor never regrows into a rigid per-clause script.
- **Fix what the corpus gets wrong at the input.** `hints.yaml` for
  document-level facts, a corrected verdict for a judgment, then re-mine.

## Stage 4 — Use it

- **In tooling:** consume `playbook.opf.json` directly — it's stable,
  schema-validated JSON with content-addressed citations. The
  [bundle boundary](OPF-BUNDLE-BOUNDARY.md) doc says exactly what a
  review engine owns vs what the playbook owns.
- **Query precedent** instead of loading the whole document (see below).
- **Recompile on every new deal.** The playbook is not a trained model;
  "retraining" is re-running the compiler. Caches make incremental runs
  cheap, your Posture and Floor survive, and `corpus.snapshot.manifest_hash` records exactly
  which corpus state produced which playbook.

### Querying precedent

An OPF 0.6 playbook keeps one `evidence.precedent` record per (deal,
clause type), each with a stable id (`prec.<sha>`). Three ways to get at
them without scanning the whole document:

- **CLI.** `playbook precedent playbook.opf.json --clause governing_law`
  lists one clause's records, ranked by how many distinct deals signed the
  same text, then by most recent signing; records of unsigned deals, whose
  text is the last draft rather than signed precedent, come after every
  signed record (`--refused` lists the asks refused before signing instead;
  `--limit N`; `--format jsonl|table`).
  `playbook precedent playbook.opf.json --id prec.<sha>` prints one record.
  When the output is records (no `--refused`), each `--format jsonl` line is
  the record exactly as the playbook carries it. With `--refused`, each line
  is one refused ask: the ask's own fields (`text`, `round`, `ref`) merged
  with the `precedent_id`, `document_id` and `taxonomy_id` of the record
  that carries it.
- **Library.** `playbook_engine.opf_accessors.find_precedent(doc,
  taxonomy_id, refused=False, limit=None, order=("n_deals",
  "last_signed"))` and `precedent_by_id(doc, id)` return the same records.
  Paper side never enters the ranking.
- **Sidecar.** `playbook project` also writes `precedent.jsonl` next to
  `playbook.opf.json`: one record per line, sorted by id, a good fit for
  indexing in a vector store. The playbook records the sidecar's sha256
  under `x_sidecars["precedent.jsonl"]`, so you can check that a
  `precedent.jsonl` belongs to it (`verify_precedent_sidecar(doc, path)`).
  `playbook precedent playbook.opf.json --format jsonl` with no filter
  prints the same bytes.

To open the source text a record cites, run `playbook resolve-citation
playbook.opf.json --precedent-id prec.<sha> --corpus-dir <corpus>`. It
returns the hash-verified file and the clause's location in it.

## Stage 5 — Share it (optional)

The engine has no command that anonymizes a playbook for public release.
What it gives you is born-safe pseudonymization at ingest (every configured
counterparty name becomes a `Counterparty-N` alias before anything is
written) and, in the
[`playbook-from-corpus` skill](../.claude/skills/playbook-from-corpus/SKILL.md),
a mandatory residue check to run over the compiled playbook and the bundle.
That check is best-effort — it only knows the names you told the engine
about — so anything leaving the org needs its own review. A public example
of a real derived playbook stays available as a static artifact at
[contract-opf/playbooks](https://github.com/contract-opf/playbooks).

## Why bet on the format?

Because it's the part designed to outlive everything else. OPF is
CC-BY-4.0 spec text plus a JSON Schema; documents carry their own
integrity (content hash, section digests) and their own provenance
(citations that resolve by sha256 against your corpus). Vendor needs go in
the reserved `x_*` namespace instead of forks. If this engine disappears
tomorrow, your playbook is still a self-describing, self-verifying record
of your negotiation knowledge — which is precisely the property you'd want
before investing your history in it.

Questions the spec doesn't answer? Open a
[spec question](../.github/ISSUE_TEMPLATE/spec-question.yml). Found a
problem? [CONTRIBUTING.md](../CONTRIBUTING.md) has the dev loop
(`make install`, `make all`).
