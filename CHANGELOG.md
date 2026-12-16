# Changelog

All notable changes to the OPF standard and the playbook-engine are
documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses semantic versioning (`opf_version` for the format).
As of 1.0, the format's stability policy (spec §11) applies: 1.x changes
are additive-only, and any new or changed normative MUST — even one that
touches no schema field — gets its own entry under a `### Normative rule
changes` heading in the release it ships under.

## [Unreleased]

### Behavior change (read before upgrading)

- **A headed clause whose heading resembles no taxonomy label now goes to the classification judge instead of being dropped.**
  - **What went wrong:** below `classification.ambiguity_threshold` (default 0.70), the classifier marked such a clause `unclassified` without any judge reading it. Unless its text happened to match our standard's own clause, it was missing from the playbook with no warning. The worst case is a clause type our form never carries: a refused "Residual Knowledge" clause scored 0 against the label "Residuals" and vanished from a 50-deal synthetic NDA corpus where it had been struck in 8 of 8 deals. Common form headings ("Survival", "Venue", "Counterparts", "Trade Secrets") were lost the same way, including from our own template.
  - **What happens now:**
    - A below-threshold headed node with body text beyond its heading is asked of the judge, with no hint.
    - A bare heading stays `unclassified`.
    - Nodes the not-a-clause filter recognises are still never asked.
    - Heading and label words are now compared in a light singular form, so "Residual" matches "Residuals" and "Notice" matches "Notices".
  - **What to expect after upgrading:** the first `judge` run after an upgrade queues more `classify` items, once. Stored verdicts replay, and the stage cache is busted by a new classifier version in its key. `ambiguity_threshold` now only decides whether the judge gets a hint. Lowering it is no longer needed to stop clauses disappearing.

### Maintenance

- **`playbook stage` seeds version order from more than the bare file name.** For folder-per-agreement and CLM `Versions/` exports it ordered each agreement's files by name alone, so on CLM-style names the executed copy (`NDA_<party>_EXECUTED.pdf`) often sorted *first*: on a 50-deal synthetic export the seed matched the true order in 11 deals and put the signed PDF first in 22. The file with a signed cue in its name now always goes last, and the rest are ordered by a date in the name, then a version token (`v2`, `R3`), then modification time, then natural sort, compared pairwise so mixed naming still works. On the same export the seed now matches all 50 deals, and 30 of 50 from names alone with every modification time flattened. `order` still only seeds the content-based ordering; see `docs/CORPUS-LAYOUT.md`.
- **`playbook stage` no longer stages a CLM deal's `EXECUTED_*.pdf` twice when the deal folder has no `Versions/` subfolder.** The fallback listed it as a version and the executed-copy sweep appended it again.

## [2.1.0] - 2026-12-04

Launch-readiness release. `opf_version` stays "0.6" and `digest_version` stays
"5", with no schema or conformance-vector change: every 0.6 playbook that
validated under 2.0.0 still validates, and a consumer has nothing to change.

### Behavior change (read before upgrading)

- **`posture interview` now refuses to sign Q4 hard lines into the Floor without a signer.** It exits 1 and writes nothing when the interview would sign Q4 lines and no `--signed-by` is given (or answered at the prompt). Scripts that ran it without `--signed-by` must add it. Answering `n` at the sign prompt still saves the Posture without signing the lines (closes #267).

### Maintenance

- **Instrument detection no longer flags a short full agreement as an amendment or cover sheet on three generic cues.** A web address in a notice block plus the word "terms" anywhere, a governing-law clause ("governed by the laws of ... terms"), and "ratifies" of anything (an authority representation) each flagged the deal, which made its absences `unverifiable` and dropped its opening facts. Now "terms" must sit within a line's distance of the address, a governing-law clause is skipped, and ratification must name the agreement or its terms. A labelled synthetic sample test pins precision and recall. The real-corpus hand-labelled review in #272 is still needed (refs #272).
- **New end-to-end test: mine + project with `known_entities` and a template.** The 2.0.0 ordinal document alias once aliased the reserved `template` id, and no test combined the two. The synthetic NDA example now runs both ways and the template-derived standards and precedent count must match (closes #264).
- **`ruff` and `mypy` are pinned to exact versions in the `dev` extras** (`ruff==0.17.4`, `mypy==2.4.1`), so local, hook and CI lint agree; an unpinned newer ruff had turned `main` red on an untouched line (closes #263).
- **`validate` no longer warns that a pseudonymized text is "longer than the clause span it cites" when only the aliases made it longer.** Spans index the original text and `Counterparty-<n>` is usually longer than the name it replaced, so a single clause could trip the warning; each alias now counts as one character. A real join (a whole extra clause) still warns. The warning stays a warning; promoting it to an error waits on a clean real-corpus run (refs #262).
- **The 0.6 conformance manifest's `engine_version` stays `1.0.0`, and now says why.** It is the stamp every vector input carries (`compiler.version`, which is hashed), not the engine's release; moving it would change the frozen hashes. `spec/conformance/README.md` records this and two tests pin it (closes #274).
- **`lint-corpus` now checks every PDF page for a text layer.** It used to look at the first three pages only, so a partly scanned PDF passed. A PDF with some pages and not all of them textless draws the new warning `DOC_PDF_PARTIAL_TEXT` (naming how many); `DOC_PDF_NO_TEXT` still means no page has text (refs #270, part 1).
- **`validate` cross-checks interview-attributed Floor lines against the recorded Q4 answer.** A line whose rationale claims the Posture interview, but whose `id` the recorded `sacred_clauses` answer does not promote, draws a non-blocking warning (a later answer dropped it, or the attribution does not belong). It stays binding; `playbook floor retire` drops it (refs #266, part 1 and 3).
- **Python 3.14 compatibility:** two docstrings in `version_orderer.py` carried an invalid `\w` escape, a `SyntaxWarning` today and an error in a future Python.
- **The NDA example is re-stamped by engine 2.1.0** (only `compiler.version`, timestamps and the hashes over them change), and its README's reproduction recipe now signs the interview as `Legal Owner`, as the committed file and the CI test do.

### Documentation

- **README rewritten for a first-time reader.** A "Derive a playbook from your own agreements" section up front (the four inputs, one command, the outputs), "Use your playbook" (introduces and links Contract Toaster, with its upload flow), and "Share the format, keep your positions" (private by default, best-effort pseudonymization, opt-in sharing). New PyPI and prebuilt-image install paths; corrected public-example figures; one version story (OPF specification 2.0; documents carry `opf_version` "0.6").
- **Version and retirement text made consistent** across OPF-SPEC, OPF-BUNDLE-BOUNDARY, ARCHITECTURE, CONTRIBUTING and the skill (0.1–0.5 retired; the stability policy stated per major version).
- **`playbook judge --check equivalence --api`** replaces an invalid `--check --api` in ADOPTING and PLAN-FIRST; ADOPTING and the skill describe the skill's actual setup questions.
- **An internal 2026-08 skill audit moved out of `docs/`**; it was never user documentation.

### Normative rule changes

- **OPF §3.7 item 5 states the Q4 signer rule.** A producer SHOULD NOT write a Posture-interview Q4 hard line without a named signer (the reference engine refuses, #267; a SHOULD rather than a MUST so that no MUST changes within `opf_version` 0.6, per §11), and a validator SHOULD warn on an interview-attributed Floor line whose `id` the recorded Q4 answer does not promote. The same item documents `floor.x_retired` as the way to drop a line (refs #266).

## [2.0.0] - 2026-11-03

### Breaking changes (read before upgrading)

- **`apply-overrides` exit codes changed.** It applies the good entries and names
  the refused ones, and now exits 1 if any entry was refused (it used to exit 0).
  Scripts that treat any non-zero exit as failure will start failing on stale or
  invalid `overrides.json` entries.
- **`validate` has new blocking checks.** Playbooks that validated before can now
  fail (a producer MUST emit `perspective`; a list citation carrying a
  `char_span`; empty Floor statements; unknown `x_taxonomy_id`; an altered signed
  Floor line). **Existing playbooks must be re-derived** (or re-projected) with
  this engine.
- **Persisted document ids change when known entities are configured.** A
  document id in which no registered name matched becomes an ordinal alias
  (`document-N-<hash>`), so observation ids, citations, trail and `normalized/`
  names differ from earlier runs. Re-mine to get them; ids in older out-dirs and
  playbooks stay as they were.
- **OPF stays 0.6, deliberately.** Vector 014 of the 0.6 conformance set is
  re-stamped in place and vector 015 is new, which departs from the §11
  immutability rule. Maintainer decision, 2026-11-06: no OPF 0.7. Consumers must
  re-vendor `spec/conformance/0.6/`.

Fixes from the 2026-11-03 product QA sweep. `opf_version` stays 0.6 and
`digest_version` stays 5, with no schema change. The major version follows §11:
new blocking checks can fail a playbook that validated before, and
`apply-overrides` exit codes changed. Re-derive existing playbooks.

### Normative rule changes

- §3.1: a producer MUST emit `perspective` (the toaster already refused a
  playbook without it).
- §3.5.5, §4: a text joined from several clauses cites every one of them in list
  form with no `char_span`, and a validator MUST reject a list citation that
  carries a `char_span`.
- §3.7, §10.1: `x_signed_hash`, `x_direction` and `floor.x_retired` are reserved
  keys, and an invariant whose `x_signed_hash` does not match MUST NOT be
  presented as signed.
- §3.10: the number rule moves into the spec. §3.13: the id-uniqueness list is
  complete, including taxonomy entry ids.
- §10.1, §11: reserved and vendor `x_*` keys are separated, and the stability
  policy now states what actually binds and discloses the 0.4 to 0.6 history.

### Evidence

- A refused ask is the counterparty's verbatim words, never the diff's token
  stream, and a proposal of 8 or more words signed on another row is not a refusal.
- Joined signed and opening texts cite every node they join.
- New `instrument` detection: a deal whose executed copy is an amendment, a cover
  sheet over incorporated terms or a form switch records absence as unverifiable
  and makes no struck, opening or refused-ask claim. The scorecard also scores the
  absence judge's stated reason.

### Floor and Posture

- Q4 rejects non-answers, splits comma lists, binds items to taxonomy clauses,
  keeps polarity ("Never accept ..."), holds back what it cannot read, and echoes
  the exact statements before writing. `posture interview --signed-by` records a
  signer.
- New `playbook floor retire`. A Q4 re-run warns about dropped lines, which stay
  binding until retired, and never reverts an owner's page edit.
- A sign-off is bound to its text. `validate` and `project` refuse an altered
  signed line; a page edit of a signed Q4 line drops the sign-off.
- `project` refuses an unreadable prior playbook. Stale `overrides.json` entries
  are refused instead of reverting newer work. `apply-overrides` applies good
  entries and names the refused ones, exiting 1 if any were refused.
- `validate` blocks empty Floor statements and unknown `x_taxonomy_id`s, and warns
  on stale `grounded_in`, stub output and non-portable numbers.

### Confidentiality

- Real names removed from engine source and tests. History is not rewritten.
- New tracked `scripts/pre-push-confidentiality.py` scans every pushed commit's
  message, identities, paths and added lines, including merge resolutions, against
  a private term list, and fails closed.
- Pseudonymization now matches behind the `NN__` staging prefix, and a document id
  with no registered name becomes an ordinal alias.

### Pages, onboarding and robustness

- A deal whose files all fail extraction is counted as quarantined. Pages show
  absence and per-deal basis, and state pseudonymization only when it happened.
  `view bundle` banners an invalid playbook. Bulk confirm covers only rows shown
  and never disputed ones.
- The skill covers taxonomy choice, and `stage` picks a builtin when the folder
  name is unmistakable. The quickstart yields a playbook the toaster accepts. API-key
  headless judging claims are removed.
- `lint-corpus` flags text-less PDFs and duplicate deals or versions. `judge-apply`
  refuses out-of-taxonomy verdicts, and judged item counts are recorded.
- `template_ref.source` is a file name, not a host path. L1-L4 cache version is 25.

- **The interactive Q4 prompt now says it is binding before you answer (issue
  #125).** `playbook posture interview` (without `--answers-file`) prints a
  warning ahead of the `sacred_clauses` question that each bare clause-type
  name is signed into the Floor as a hard line no review may override, and
  `playbook posture questions` lists the same note. The question text and the
  promotion rules are unchanged; the skill already led with this disclosure.

- **A clause left on two rows by two extractions no longer reads as a removal
  plus an addition in a round (issue #122, the two gaps left when it closed).**
  When the aligner could not bind a heading split off its body, round moves
  reported the whole clause removed and the heading (and body) added.
  `clause_differ` now reconciles each consecutive version pair: a removed and an
  added row with the same words (numbering, quote style and whitespace folded;
  case kept, except between two bare headings) are one relocated clause; a row
  that is exactly a bare
  heading plus a body, against a heading row and a body row on the other side,
  is one clause (a run-in heading with a closing `.` or `:` counts); a bound row
  whose sides differ only by a heading that sits on the other side as its own
  row is unchanged; and a bare heading row the other version carries at the
  start of a row is dropped from the changes. The rows are relabeled
  `unchanged`, never removed, and only in the consecutive diffs: the net diff's
  rows and the OPF/digest formats are unchanged, but round moves, reversal
  records, and the `proposed_then_reversed` observations built from them, lose
  the false entries a differently extracted draft produced (a heading or body
  row there is no longer a refused ask). Only a heading's words are compared
  without regard to case: a body whose case differs (a defined term) is a real
  edit and still surfaces, as does a `[Reserved]` / `Intentionally Omitted`
  placeholder (striking a clause is a change), a heading nobody carries and any
  other change of wording. The other gap, unrelated clauses paired by index drift, no longer
  exists: since #222 the aligner binds only on similarity (Jaccard of at least
  0.70, or the single-edit rescue), so it cannot pair them; a regression test
  now pins that through the real aligner. The L1-L4 stage-cache version
  (`_DEVIATION_VS_TEMPLATE_VERSION`) is bumped to 24.

- **Version-pair diffs no longer report partition artifacts as changes (issue
  #122).** When two versions of one agreement were extracted differently, the
  same clause could diff as `modified` only because one side kept its leading
  clause number (`2.9. `, `(a) `, `Section 4. `), used curly instead of straight
  quotes, wrapped differently, or was only the bare section heading the other
  extraction merged into the body. `clause_differ` now compares the two sides
  with leading clause numbers, quote style and whitespace folded away, and
  treats a pair where exactly one side is a bare heading (short, title or upper
  case, no sentence punctuation, no operative verb, not a `[Reserved]` /
  `Intentionally Omitted` placeholder) as `unchanged`; neither yields a round
  move. A bare number is only stripped with a closing `.` or `)`, so a clause
  that opens on content ("30 days") still diffs. Added and removed rows are
  untouched. The L1-L4 stage-cache version (`_DEVIATION_VS_TEMPLATE_VERSION`)
  is bumped to 23; the OPF digest and format are unchanged.

- **Agent-judged sentence-level sub-split of multi-topic nodes (issue #257,
  epic #245).** After #255/#256 about three in ten compared texts on the private
  acceptance corpus were still mixtures, concentrated in co-located pairs (term
  with renewal, entire agreement with severability and amendments, termination
  for cause with convenience): the block-aligned agent segmenter cannot cut
  inside a block and the word-count split pass is conservative on purpose. A new
  re-segmentation step (`playbook_engine/subsplit.py`) runs after the split and
  join passes. A classified node is a **candidate** when one of its sentences or
  list items gives a second clause type a meaningful score (at least two of the
  unit's content words, and at least 0.2 of them, characteristic of a split
  target other than the node's own, against profiles learned from the same
  exemplars at a looser dominance, 0.3); a node the split or join pass already
  made is not. Each candidate asks a new judge kind, **`subsplit`**
  (`StoreBackedSubsplitJudge`, queued while mining), keyed on the node text and
  the allowed clause types: the text cut into numbered units (sentences and list
  items, a leading heading line folded into the first) and every
  classifier-eligible taxonomy entry. The agent answers `{"split": false}` or a
  partition `{"split": true, "spans": [{"start": "u0", "end": "u1",
  "taxonomy_id": "term" | null}, ...]}` with `reason` and `basis`. Answers are
  **grounded** as the segmentation gates ground a segmenter's block references:
  spans contiguous from `u0`, none empty, covering every unit, at least two,
  neighbours of different types, ids from the allowed list, and units that are
  exactly the text's sentences and reconstruct it; `judge-apply --verdicts`
  refuses one that does not ground. Only a **settled** verdict is applied (an
  owner's, or a draft whose blind check agreed or that was adjudicated): `playbook
  judge --check subsplit OUT` writes `judge/subsplit-check-pending.jsonl` (the
  question, no draft) and `judge/subsplit-adjudication-pending.jsonl` from
  `judge/subsplit-subjects.jsonl` (every question the last mine asked); a
  `claude-opus-5-5` / `xhigh` agent answers `{key, split, spans, reason, model,
  effort}`, recorded with `judge-apply --check` (agreement is the same split
  decision and the same span boundaries and ids). The first span stays the node
  (path, heading, and its classification when the span keeps the node's type);
  each later span becomes `<path>.s<k>` with `classification.basis` `subsplit`
  (confidence 0.9) or unclassified for a `null` span; every node records
  `x_resegmented: {subsplit_from, basis: "agent", origin_span, span, of, key}`
  and cites a `char_span` inside the original block. Deterministic given the
  store; the stage cache records each verdict as a dependency. The corpus manifest
  gains a per-deal `subsplit` count (internal, never published) and `playbook
  scorecard` (version 14) a `subsplit` section (candidates, split, no-split,
  spans added, observations, questions, answers, check states, agreement rate).
  Equivalence keys of the affected texts move.

- **Verified absence counts: "we signed N deals without clause X", with a missed
  classification never read as an absence (issue #251, epic #245).** A deal with
  no precedent for a clause was counted as signed without it, but on the private
  acceptance corpus about one observation in six is still unclassified, so the
  clause may have been in the deal all along. New `evidence.absence`
  (`{guard, records[]}`, OPF-SPEC §3.5.8, `playbook_engine/absence.py`): one record
  per signed deal and clause type with no signed text (a clause struck before
  signing included; an unsigned deal never), `absent_verified` when none of the
  deal's signed-text nodes (the unclassified ones AND those filed under another
  clause type, since a clause stated inside a block filed under a neighbouring type
  is a missed classification too; nodes that are no clause are left out) scores at or above `ABSENCE_GUARD` (0.10,
  well below the 0.25 content-similarity assign threshold) against the clause
  type, `possibly_present` otherwise, with the cited `candidates` (best score
  first, at most three, each with the clause type the classifier filed the node
  under or `null`), `n_checked`, and `basis` `scored` or `unverifiable`
  (the executed copy produced no readable text or has 1,000 characters or more of
  passages that extracted as junk, such as columns of digits, or the clause type has
  no reference text: never verified). The score is the content-word Jaccard
  similarity of #235, the best over the node and each of its paragraphs,
  sentences and list items (a big node holding the clause among others would
  dilute it), against our standard's parts, our former forms' clauses and every
  text any deal signed, opened with or had refused for the clause; a node the
  classifier filed under the clause but that was too short to be precedent scores
  1.0; a node that is no clause (`x_non_clause`) is ignored. A neighbouring clause's shared
  vocabulary can keep a deal out of the verified count; the error is always towards
  `possibly_present`. Digest 5 gains per
  clause `n_signed_without_verified`, `n_signed_without_possible` (facts, no
  verdict) and `verified_absent_deals` (`document_id`, `signed_on`, `absence_id`;
  latest first, capped with the other lists). A new judge kind, `absence_check`
  (`StoreBackedAbsenceCheckJudge`, queued by `playbook judge`): "is this clause
  type really absent from this signed text?", asked of a deterministic sample of
  the verified absences (all when 40 or fewer, else the 40 with the lowest payload
  hash; payload: clause type, our standard, the deal's whole signed text; no
  deal, counterparty or paper side in the payload or key); it gates nothing,
  and a confirmed-present answer means the guard is too weak. `playbook
  scorecard` (version 13) gains an `absence` section (pairs, verified, possible,
  unverifiable, per-clause spread, the digest totals, `check_sample`, `checked`,
  `wrong`). The validator checks completeness (a record for exactly the signed
  deals crossed with the clause types, less the pairs that have a signed text),
  ids, statuses against basis and candidates, candidate order, scores against
  the guard and that candidates cite their own deal; conformance vector 014 pins
  it and vectors 001-013 are re-stamped. OPF 0.6 is replaced in place.

- **Reconstruct our former forms from the corpus when none are supplied
  (issue #250, epic #245).** The owner of the private acceptance corpus has no
  older form files, so prior-standard origin (issue #249) had nothing to read
  against. Our former wording is what we sent: per clause type with an
  `our_standard`, the first drafts of signed deals on our paper that are not
  today's standard are clustered by a deterministic method (word 3-gram Jaccard
  similarity of the grouping key at 0.85 or above, and the same numbers, digits
  or spelled out, and the same count of negators; most-deals-first, each wording
  joining the first cluster whose seed it matches). A cluster is a reconstructed
  clause when it is the first draft of at least `MIN_DEALS` (3) distinct deals,
  its medoid is the first draft of at least half of them and it differs from
  today's standard; clauses that co-occur in the same deals with overlapping
  signing dates are one form, otherwise a form per clause. A recurring wording
  might be a counterparty's, so each cluster is put to the new `prior_form_origin`
  judge kind (drafted by an agent, blind-checked by a separate pinned agent,
  adjudicated on disagreement; `playbook judge --check prior_form_origin`, its
  own queue files, `judge-apply --check` takes its answers): only a confirmed
  cluster becomes a prior standard, and a cluster with no verdict, an unchecked
  draft or a disputed one is pending and changes nothing. Confirmed forms are
  `basis: "reconstructed"` in `baseline.prior_templates` with `n_deals` and the
  `first_signed` / `last_signed` span, have no file (so no `sha256`; their
  `prior_standards[]` cite the medoid in the corpus document it was read from),
  and feed everything a supplied form feeds: the `vs_standard` judgment against
  today's standard, `opened_with: prior_standard` with `opened_with_form`, the
  `n_opened_prior` / `n_kept_prior` / `n_moved_to_current` counts and the digest's
  `standard_history` (which gains `basis`), and our former wording struck before
  signing: a row struck before signing whose text is a confirmed form clause's
  wording, whole or one contiguous piece (the supplied-form test, also read under
  the grouping key), is no refused ask and is counted under
  `corpus.stats.dropped_observations` `removed_prior_standard`, exactly as mining
  counts it for a supplied form. A supplied form always wins: with any
  form supplied nothing is reconstructed. Payload and key carry no document,
  counterparty or paper side. Paper side only chooses the candidates a form is
  built from: once a cluster is confirmed, every signed `non_standard` opening
  of that clause type whose first draft has the form clause's grouping key reads
  `prior_standard`, on any paper side, exactly as a supplied form's does, and
  the form's `n_deals` and span count those deals. `project`
  writes the counts (no text) to `prior_reconstruction.json`; scorecard 12 reads
  it (`prior_reconstruction`: clusters confirmed, rejected, pending; forms) and
  splits `prior_standards.forms` by basis. The validator checks a reconstructed
  form's `n_deals` and span against the precedent records that name it, that no
  refused ask has the grouping key of a reconstructed form's clause, and that
  supplied and reconstructed forms never appear together;
  conformance vector 013 pins one, and vector 012 is re-stamped for the digest's
  `basis`.

- **Re-segmentation: tighten the split and join thresholds after the blind check
  found 3 of 10 sampled items wrong (issue #256, epic #245).** The #255 pass
  was measured by the orchestrator's blind `resegment_check` on the private
  acceptance corpus: 8 splits judged, 7 right and 1 wrong; 2 joins judged, both
  wrong (the same passage set, differing only in whitespace). The wrong join
  was one author's tracked insertion of a whole run of clauses that the
  segmenter had all typed alike (a recital, a lead-in, an obligation, a list of
  exceptions, a return duty, a term, a carve-out), stitched into one clause
  because the redline basis needed only the insertion and a shared type. A
  redline join now also needs the text itself to continue across the cut: the
  piece before ends open (mid-sentence, or on a colon or semicolon), or the next
  opens in lower case or with a back-reference ("Such ...", "The foregoing ...",
  "However, ..."); a later list marker ("2.", "(b)") on the next counts only when
  the piece before ends open, since after a complete sentence it numbers a clause
  of its own. Two pieces that each read as complete,
  the second opening a sentence of its own, stay two clauses whatever the
  insertion says, and a lead-in is never taken in as the end of a complete piece
  before it. The wrong split was a one-line sentence of generic words (four
  profile words in six) that cleared the share threshold; a unit must now hold
  at least five profile words of the target (`MIN_UNIT_HITS` 4 to 5). The check
  sample drops a passage that differs from another only in whitespace (a
  no-break space, a double space), keeping the variant with the lowest hash, so
  one passage is queued once; it still holds every split and join when there
  are 60 or fewer, else the 60 with the lowest hash. Version 4 of the pass
  (`_RESEGMENTATION_VERSION`) re-keys the L2-L4 cache. On the private acceptance
  corpus the pass went from 13 splits and 18 joins to 9 splits and 0 joins
  (non-clauses 411 to 412); the 6 distinct items now sampled are every
  recorded split, and a self-check of all 6 found 0 wrong.
- **Re-segmentation: split mixed-in provisions to their own clause type, rejoin
  truncated clauses, and mark what is not a clause (issue #255, epic #245).** A
  deal's "clause" either held provisions of other clause types (a preamble that
  swallowed an insurance paragraph) or was cut short, so precedent, the
  `vs_standard` part maps and absence counts compared fragments and mixtures as
  if they were whole clauses. An agent segmenter can only cut at extractor block
  boundaries, so the new stage `resegmentation.py` works *inside* a block. After
  a version is segmented and classified it (1) cuts each node into paragraphs,
  then sentences and list items, and scores every unit against the clause-type
  vocabulary of the whole corpus (our standard plus the classified exemplars of
  each type across deals, so types with no `our_standard` such as insurance are
  covered); a unit is re-homed only when at least half its content words are
  characteristic of another type, it leads the node's own type and every other
  type by a margin, and that type is seen in at least three deals; contiguous
  re-homed units become a new node (`<clause>.r<k>`, a child of the node it was
  cut from) typed `resegmented` at a confidence below 0.70, and the first unit of
  a node never moves; (2) merges a node cut off mid-sentence or mid-list with the
  next sibling when that one starts in lower case, continues the list numbering,
  and both share a type or the next is unclassified, and also when one
  author's tracked insertion runs across the cut (the extractor records one
  insertion span per paragraph and an agent segmenter cuts at every block, so
  the pieces of one insertion meet at the cut) and the next piece is positively
  of the node's type: typed so, or unclassified with at least two of that type's
  characteristic words and more of them than of any other type's, or a lead-in
  followed by such a piece (an insertion alone is no such evidence, since a
  counterparty often inserts several whole clauses at once, so a node with no
  type never extends on it); such a join needs no sentence break and has no
  chain cap, only the size cap, so a redline split across segments is stitched.
  On every basis a piece that opens with a heading of its own (one the
  extractor found, a title line, or the segmenter's label when the text begins
  with it) is never joined, while the segmenter's label alone is not a clause
  start; no join takes in or extends a piece, typed or not, that the
  not-a-clause test of (3) rejects (a lead-in or a fragment aside), so a
  signature block, header or OCR junk is never folded into a typed clause; and
  no join takes in an unclassified piece the split pass's scorer reads as
  another clause type;
  (3) marks an unclassified node that is not a clause (`numbering_only`,
  `signature_block`, `heading_or_placeholder`, `header_footer`, `fragment`,
  `lead_in`, `ocr_junk`, `email`) as `x_non_clause`, never deleting it, and
  keeps it out of the second-look classify queue (on the deterministic path too:
  the first-pass judge is not asked either), the scorecard's classified share,
  the coverage line and the playbook's `corpus.stats.unclassified`. A phrase
  about signing marks a signature block only when the text states nothing
  operative, so a counterparts or e-signature clause stays a clause. Every split and join is recorded on the node
  (`x_resegmented`: `split_from` or `joined_with`, `basis`, `scores` (empty for a
  join), `origin_span` / `origin_spans`, and for a join `at`, kept true when
  names are pseudonymized) and on the observation built from it, and every new span lies
  inside the original, so citations still resolve; the pass is a pure function
  of the mined version, so `mine` and `project` see the same answer. Because the
  split pass needs the whole corpus's vocabulary, `mine` now runs L1 for every
  document before classifying any. A new store-backed judge kind,
  `resegment_check`, queues a deterministic sample (all, when 60 or fewer) of the
  splits and joins after mining ("is this text really that clause type?" / "do
  these passages form one clause?"); it measures the pass and gates nothing.
  `playbook scorecard` (version 10) gains a `resegmentation` section (splits,
  joins, observations built from them, sample size, checked, wrong) and
  `classification.clauses` / `non_clause` / `non_clause_by_reason`;
  `classified_share` is now over the clauses. `spec/clause-tree.schema.json`
  gains the two vendor keys. No OPF change: nothing is written into `evidence`.

- **Affiliation taxonomy: five clause types the corpus showed it lacked, and a
  second look at segmenter nulls (issue #253, epic #245).** Text the taxonomy
  had no home for stayed unclassified, so it never reached precedent and an
  absence count could not tell "not there" from "nowhere to file it".
  `spec/taxonomy/affiliation-agreement.yaml` gains `compliance_with_laws`,
  `student_access_and_removal`, `survival`, `student_health_and_safety` and
  `program_administration` (all `custom`, generic definitions that name their
  boundary on both sides), activates `ip_ownership` (widened to assignment by
  a participant who is not a contracting party), rewords `severability` so it
  no longer reads as survival, tightens `assignment` to a party's transfer of
  the agreement (it had been matching clauses about placing students), and
  points the inactive `exclusivity`, `minimum_commitment` and `audit_rights`
  at the types that took their one anticipated member. Because the
  segmentation cache is keyed on the document and not on the taxonomy, a type
  added later never reached text segmented earlier; every node the LLM/agent
  segmenter left `null`, that our own form does not already place by content
  similarity (issue #235, which still runs first), and that carries operative
  text now gets one dedicated classification pass under the taxonomy in force
  (`clause_classifier.reclassify_unclassified`; the store-backed judge's
  rubric is derived from the taxonomy, so editing it re-asks exactly those
  nodes). A null verdict leaves the node unclassified; a `judge_error` or
  `needs_review` answer stays visible on the node, as in `classify_tree`; and the
  segmenter's own assignments are never second-guessed. `playbook judge` now
  queues `classify` items on an agent-segmented corpus.

- **OPF 0.6 / digest 5: our own former forms, recorded as ours, with a
  factual standard history (issue #249, epic #245).** Past deals mostly
  opened on older versions of our form (on the private acceptance corpus, 573 of 642 signed precedents
  read `non_standard`), so our own former wording read as the counterparty's.
  The forms supplied under `baseline.prior_templates` (issue #246) are now
  segmented and classified exactly like the current template (same producer,
  same front-matter rule; `mine` persists them as `prior_templates.json`, and
  a run with none writes nothing new). A first draft that is not today's
  standard but is a former form's clause text (the `standard` fact's exact
  check; today's standard wins; the form is decided per deal: among the forms a
  clause matches, the one most of the deal's clauses match, then the first listed) is
  `opened_with: "prior_standard"` with `opened_with_form`, the form's label:
  its origin is ours, so it is never a "changed opening", and a clause of ours
  struck before signing is no refused ask (it is counted under
  `corpus.stats.dropped_observations`, `removed_prior_standard`). Held and
  conceded are computed against the form we actually sent:
  `evidence.clauses[].n_opened_prior` / `n_kept_prior` / `n_moved_to_current`.
  Each form's clause is kept per clause as `prior_standards[]` (parts with
  stable `part_id`s, the same rule as `our_standard`, and a citation of the
  clause in the form's own bytes: `document_id` `prior_template:<label>`,
  `version` `prior_template`, resolved through the form's
  `baseline.prior_templates[].sha256` by OPF-SPEC §4.1, `playbook
  resolve-citation`'s resolver and the validator, never through `template`,
  which is today's form) and judged against
  today's standard once, part by part, with the issue #243 machinery: the new
  equivalence subject role `prior_standard`, the same cache key (so the same
  words signed in a deal share one verdict), drafts and blind checks drained
  as for any other text, and nothing in the payload naming the form. Digest 5
  gains `standard_history` per clause: for each form its label, its in-use
  dates (the owner's, else inferred from the signing months of the deals that
  opened on it, with `in_use_basis` saying which), its part map against
  today's standard, its opened / kept / conceded / moved-to-current deals and
  its own parts. The only reason a change is ever shown is the owner's
  optional `why_changed`, written in the Review tab's "Why we changed this"
  field (saved to `overrides.json` as a `why_changed` entry, `basis: owner`;
  never required). `playbook scorecard` (v11) counts the forms, their
  clauses, judged texts and the deals that opened on them. Converted in place:
  `spec/playbook.schema-0.6.json`, `spec/conformance/0.6/` (new vector 012),
  `examples/nda/`. No backward compatibility.

- **OPF 0.6 / digest 5: how settled each judgment is (issue #248, epic
  #245).** A contested label deserves more scrutiny at review time, so the
  model-facing projections now say how settled each `vs_standard` judgment
  is. `settled` is `agreed` (the independent blind check reached the same
  label and parts), `adjudicated` (the check disagreed and a fresh agent
  decided), `unchecked` (no completed check, including a disagreement still
  awaiting adjudication) or `owner` (the owner set or corrected it; an owner
  judgment is never checked, and wins over any check on file). It is derived
  from the basis and the check, never stored on the evidence. Every
  non-equivalent signed variant, refused ask and changed opening in the digest
  carries it (null when the text is unjudged), the collapsed equivalent entry
  carries `settled_counts` (how many of its texts are in each state), each
  dossier excerpt's `vs_standard` carries it, and `part_map_legend.settled`
  says what the values mean. `playbook scorecard` (v9) reports the judged
  texts by outcome per role (`equivalence.*.settled`), the same outcomes
  counted over the uncapped digest (`digest.settled`) and, per list, the
  judged texts the digest leaves out for a named reason, counted directly from
  the precedent records (`digest.settled_not_listed`: the last draft of an
  unsigned deal, and an opening that repeats one of its own deal's refused
  asks, which the digest lists as a refused ask). What remains after those
  (`digest.settled_unreconciled`, equivalence minus digest minus not listed)
  must be 0 in every cell; a nonzero or negative value is a bug. Converted in place:
  `spec/playbook.schema-0.6.json` and `spec/conformance/0.6/` (new vector 011).

- **OPF 0.6 / digest 5: when each deal was signed, recorded as a fact (issue
  #247, epic #245).** The toaster can weigh recency, and the engine can tell
  which of our forms was current, only if every deal carries the date it was
  signed. `corpus.documents[].signed_on` is an ISO date (`YYYY-MM-DD`) or
  `YYYY-MM` when only the month is known, or `null`; `signed_on_basis` says
  where it was read, tried in this order of trust: `document_text` (the date
  the document states for itself: "dated as of", "made and entered into on",
  "Effective Date", "this 3rd day of March, 2021"), `signature_block`
  (the latest date when signatories dated their signatures apart),
  `filename`, `file_metadata` (DOCX core properties, PDF info dictionary).
  A source that finds two different dates, a numeric date that reads two ways
  (`03/04/2021`), an impossible date or a year outside 1980-2099 says nothing;
  a date is never invented, and only a deal with a detected executed copy has
  one. When the text says nothing the new store-backed judge kind `deal_date`
  (`playbook judge`, `judge-apply`) is asked, with only the passages that hold
  a date (no signatory names), and must answer with the source and the words it
  read, which `judge-apply` checks against the passages it was shown; a pending
  question never blocks, the date just falls through to the file name and the
  metadata. Mining records the evidence once per deal (`deal_date_evidence` in
  the corpus manifest, stage cache v20); `project` derives the date from it and
  the verdict store. Every precedent record carries the document's `signed_on`
  (required; it replaces the optional `signed_at`, and the `YYYY-Qn` quarter
  form is gone), and `find_precedent()` ranks by it. Digest 5 adds
  `first_signed` / `last_signed` months (`YYYY-MM`) to every signed-variant
  group, the collapsed equivalent entry, every refused-ask group and every
  clause; the corpus span is to the month too. New validator MUSTs: well-formed
  real date, a basis exactly when there is a date, no date without an executed
  copy, a precedent's date equal to its document's. `playbook scorecard` (v8)
  reports signed deals dated by basis and the null count. **One format,
  converted in place:** `spec/playbook.schema-0.6.json` replaces 0.5 and
  `spec/conformance/0.6/` (new vector 010) replaces `0.5/`; the emitter,
  validator, `playbook precedent` and `find_precedent()` support 0.6 only and
  a 0.5 playbook is rejected as an unsupported version. A store mined before
  this change carries no date evidence: re-mine it. The synthetic NDA example's
  executed copies now carry signature-block dates (one ambiguous and one
  absent, so null) and its playbook is regenerated.

- **Text extraction no longer loses or garbles versions silently (issue #252,
  epic #245).** On the reference corpus 31 of 161 versions had bad L1 text,
  not the 20 the fallback tally showed: 11 were labelled `docling` and were
  wrong. Each class is fixed at its cause. (A) A DOCX with an XML comment
  (`<!-- ... -->`) directly under `w:body` crashed docling's Word backend, in
  the pinned release and the newest; the engine now converts a copy with those
  nodes (and processing instructions) removed, before the first attempt, and
  the normalized retry strips them too. Word comments and tracked changes are
  left alone. (B) The extraction cache replayed a `backend-error` written by an
  older docling forever, because its environment key was just `docling`; every
  docling entry now records its stack (docling release, OCR engine, OCR
  language) and a different stack is a miss, as is an entry with no stack, so
  the first run after upgrading re-extracts the docling-extracted versions
  once; the pre-flight estimator applies the same rule, and a stale-format
  entry refused for its stack is counted as invalidated, not migrated. The L1
  stage-cache fingerprint carries the stack too. (C, D) docling
  is pinned to 2.140.0 (with its sibling packages) and told which OCR to use:
  `--ocr-engine tesseract --ocr-lang iso:en`. 2.113.0 ignored `--ocr-lang
  eng` and ran the Chinese recognizer (130-150 s a page, about 40% of words
  lost, 18-28 tokens joined per document). tesseract was chosen over
  2.140.0's RapidOCR on measured speed and yield: 107-124 s against 345-551 s
  for the same 10-page scan, with 0-10% more words. That release and engine
  are what recover classes C and D, the two partial-text-layer scans included,
  in docling's default OCR mode. As a defensive guard, a PDF whose text layer
  is only a stamp over scanned pages (under 50 words a page, image-dominated)
  is also OCR'd full page (`--ocr-mode full_page`). On the reference corpus
  the 11-page partial-text-layer scan does not trip that switch, because
  pdfplumber reports no page images on it, and on the 3 files that do trip it,
  full-page mode changes the word count by at most 4. The
  docling timeout for a PDF is 120 s plus 60 s a page (floor 600 s, ceiling
  3600 s), so a 10-page scan gets 720 s; and the ocrmypdf second path may open
  a signed scan (`--invalidate-digital-signatures` on its temp copy). A docling
  failure that leaves no text now says why in the error instead of reading as
  an empty page. `playbook doctor` lists tesseract. `corpus_manifest.json`
  `version_ingest` rows gain `words` and `docling_timed_out` (engine-internal,
  stripped from the published playbook), `mine` warns, and the inspection
  report flags `version_ingest_thin`, for any version under a fifth of its
  deal's median word count. The Docker smoke test now OCRs a plain and a
  stamped scan and asserts the words, not just `extractor=docling`, and
  extracts a DOCX with an XML comment.

- **Setup asks for every older version of our form (issue #246, epic #245).**
  `baseline.prior_templates` is a new optional config list of
  `{path, label, in_use_from?, in_use_until?}` (dates are ISO, `YYYY-MM` or a
  year). Paths must exist, labels must be unique and a date range may not run
  backwards; a missing or empty list means none were supplied and is valid.
  The `playbook-from-corpus` skill asks for them straight after the current
  standard form ("I have older versions" / "I don't have any" / "Not sure"),
  `playbook stage --prior-template` (repeatable, or `prior-template*` files at
  the corpus root) copies them beside the current template and writes the
  entries (for a loose corpus, on the `--from-plan` run: `--plan-only` refuses
  the flag, and the plan leaves root `prior-template*` files out of the deals),
  and `lint-corpus` reports invalid entries and warns, never fails,
  when none are listed for a template-mode corpus of 10 or more deals. Nothing
  reads the older forms yet; mining and the digest use them in a later ticket.

- **`vs_standard` is judged part by part, and the label is derived (issue
  #243, epic #236).** One whole-text label left about three quarters of the
  acceptance corpus's judged texts `different_concept`: texts that keep some
  of our passages, change others, drop one and add something cannot be ranked
  as a whole, so the consuming model had to redo the comparison on every
  review. Now `our_standard.parts[]` lists the template passages of a clause
  type in order (`{part_id, order, text}`; `part_id` is a short content hash,
  stable across edits elsewhere; `text` is the parts joined). The judge
  answers, for every part, `present` with a `relation` (`equivalent`,
  `more_protective`, `less_protective`) or `omitted` with an `effect`
  (`more_protective`, `less_protective`, `neutral`), one-sentence reasons for
  the parts that differ, the `additions` no part covers, and a one-sentence
  `reason`. The `label` is derived by a pure function and gains `mixed`
  (effects both ways); a text with no part present is `different_concept`,
  and one that only drops a neutral recital is `equivalent`. The cache key
  covers the ordered part texts, so every text is queued again (equivalence
  rubric v2). The blind check answers the same structured question and
  records `label_agreed` and `parts_agreed` (agreement is both); the
  scorecard (v7) reports them separately with part-map token counts and
  parts per standard. Digest 4 carries our standard as its parts, a
  `part_map_legend`, and on every judged variant, ask and changed opening a
  compact `part_map` (`=`, `+`, `-`, `x+`, `x-`, `x0`), `additions` tokens
  and the `reason`, plus `label_by: "owner"` only on an owner-set label (a
  label derived from the parts, the default the legend states, carries no
  key, so the budgeted digest spends nothing on it); `mixed` variants lead
  with `less_protective`.
  Dossier excerpts carry their judgment's part map, `label_by`, reason and
  part reasons. The Review tab shows each row's part map; an owner override
  may set per-part relations (the label is re-derived) or the label itself
  (`owner_label`), each with a reason typed on the page. An
  owner-set label reaches the consuming model as `label_by: "owner"` with the
  owner's reason, never beside the model's reason for the label it replaced,
  and the Review row shows the owner's reason. Changed parts carry the
  owner's reason; without one, the model's reason is kept only while the part
  map and additions it was written for are unchanged, and is otherwise
  replaced by a fallback, so a re-derived label never sits beside the
  model's reason for the old one. The validator recomputes the label from the parts and
  rejects a mismatch, an unknown `part_id`, a part judged twice or not at
  all, and a present part without a relation. The 0.5 conformance vectors and
  the NDA example's canned verdicts are regenerated (synthetic, CI only); new
  vector 009 pins a standard of several parts (a repeated passage's `-2`
  `part_id`, multi-token part maps, part reasons beyond the first part) and an
  owner label.
  OPF 0.5 is changed in place: nothing outside the engine had vendored it.

- **`our_standard` is the template's complete clause, not its first node, and
  never a cover table (issue #242, epic #236).** Template mode took the first
  template node classified to a clause type as that type's `our_standard`.
  Where a clause is several template nodes (a lead-in sentence and its
  operative limbs) the standard was the lead-in alone, and where the form's
  fill-in cover table was classified to a clause type it was the table. Both
  made every real clause of that type "unrankable" against the standard, so
  `vs_standard` collapsed to `different_concept`. `our_standard.text` now joins
  every template node of the type in document order (the standard check and
  the origin reference already read every node), and a template node that is a
  fill-in table with no operative sentence, ahead of the form's first
  operative clause, is form front matter that contributes to no standard
  (`playbook_engine.template_standards`; `mine` logs how many nodes it
  excluded). Front matter is decided once, by the template-observation
  producer over the whole classified template (an unclassified operative
  sentence still ends it, so a later fee schedule of blanks keeps its
  standard), and persisted on the template observation as
  `x_form_front_matter`, so `project` reads the verdict `mine` computed. A
  store mined before this change carries no verdict: re-mine it. Front matter is still a template observation and still the origin
  reference, so our own cover-table text struck before signing stays our
  concession, never a refused ask; the content-similarity exemplars are the
  standard, so they leave it out too. A joined
  standard's `source_ref.clause_path` lists its nodes' paths and carries no
  `char_span`. Equivalence keys include the standard, so every clause whose
  standard changed is queued again for a fresh `vs_standard` label.
- **One standard flow: `index.html`, optional overrides, toaster install steps
  (issue #241, epic #236).** `playbook view bundle OUT` now writes
  `OUT/index.html` (it replaces `playbook.opf.html`): one self-contained page,
  no network, with five tabs: **Start here** (identity, file paths, the toaster
  install steps), **Playbook**, **Evidence**, **Review (optional)** and
  **Posture & Floor**. Review lists the shortest useful set of model judgments:
  each distinct text carrying a `vs_standard` label that the digest shows,
  `less_protective` and `different_concept` first, with Confirm / Change label /
  note; it never gates anything. Edits save to `OUT/overrides.json` through the
  File System Access API (**Connect folder**, Chrome and Edge, the folder handle
  remembered in IndexedDB per page location, and a folder read or written only
  when its `playbook.opf.json` is the page's own playbook: same agreement type,
  perspective and `content_hash`) or download as the same file where the API is
  missing.
  `overrides.json` is a small versioned file (`overrides_version` 1) whose
  entries are keyed by stable ids (a `vs_standard` verdict cache key, the
  Posture `system_prompt`, a Floor invariant id and field), each `basis:
  "owner"`; `playbook project` folds it in and the new `playbook apply-overrides
  OUT` does so on demand: a `vs_standard` override re-stamps the label `basis:
  "owner"` (and writes the owner verdict into the verdict store), the digest,
  dossiers, `precedent.jsonl` hash and `identity.content_hash` are recomputed,
  and `apply-overrides` rejects a malformed or unknown-id entry (or an edit to a
  signed Floor invariant, or to the interview's attribution rationale) with the
  reason and changes nothing, while `playbook project` skips such entries, counts
  them, says why and still projects. New `playbook install-steps [--file PATH]` prints the toaster install
  steps (one constant, shared with the page's Start-here tab). The
  `playbook-from-corpus` skill now opens with at most six lines, asks every
  choice as a multiple-choice question (recommended option first) and always
  closes by opening `index.html`, printing the absolute paths, printing the
  install steps and saying review is optional; route A no longer waits on the
  Posture interview or the Floor.

- **Hard-rule manifest, critic dossiers and provenance index (issue #228,
  epic #236).** Three optional top-level sections join the single OPF 0.5
  schema beside `digest` (OPF-SPEC section 3.12.3); each is a pure function of
  the document that `playbook validate` recomputes and `identity.content_hash`
  covers, and none holds a judged verdict. `manifest.hard_rules[]` has one
  rule per `floor.invariants[]` entry, in Floor order and never from precedent
  counts: `{rule_id, clause_id, taxonomy_id, statement, required_presence,
  condition, permissible_proof, fallback_language}`. `condition` is a
  machine-evaluable predicate spec (`required_phrases`, `numeric_bound`,
  `cross_reference`) or `"judged"`; `fallback_language` is the clause's
  `our_standard.text`. The Floor stays free-form natural language, so a signer
  states the rest with the vendor keys `x_taxonomy_id`, `x_required_presence`,
  `x_condition` and `x_permissible_proof` (validated), and unstated means
  presence not demanded and judged. `playbook floor sign` gains
  `--requires-presence/--no-requires-presence`, `--condition` and `--proof`.
  `dossiers[clause_id]` is one bounded dossier per evidence clause with at
  most two excerpts: our standard, the signed Floor's own statements and
  rationale for the clause and the excerpts, each one precedent
  record as a verbatim opening to signed pair with its precedent id. The
  excerpts are chosen by a fixed order over digest 4's groups (a concession on
  record, then the first changed opening, then the remaining signed variants
  and the refused asks), each showing its group's latest-signed record, ties
  broken on the lowest precedent id (a concession's record is always one that
  opened with our standard). No text is ever cut part-way, because a cut-off
  clause can lose its carve-out or cap: every excerpt, our standard and listed
  Floor rule is whole. The budget is `max(1000, 3 x tokens(our standard))`
  tokens (1,000 with no standard); over budget, whole listed Floor rules are
  dropped, last first, only while they do not fit beside our standard, the
  identifiers and the first excerpt (`n_floor_rules` still counts them all and
  the manifest states each), then whole excerpts in reverse selection order
  keeping the first, until it fits. A dossier always keeps one complete
  excerpt (when the clause has any), even if that alone puts it over budget:
  that is the only case where a dossier may exceed its budget, and the
  validator refuses any other over its budget. Each dossier names the
  excerpts it dropped (`n_omitted`, `omitted_precedent_ids`). A Floor rule that
  demands presence or carries a predicate must name its clause
  (`x_taxonomy_id`); `playbook floor sign` and the validator refuse it
  otherwise. `provenance_index` (not for
  a model) lists the compiler, the corpus snapshot hash, the source deals and
  file hashes behind the excerpts, kept or dropped, and which excerpts each
  dossier selected, each marked `omitted` when it was dropped, so every
  omitted id resolves to its deal.
  `playbook floor sign` and the Posture interview's Q4 promotion re-derive the
  sections when they change the Floor. `playbook scorecard` now reports the
  dossier count, sizes, texts cut (always 0), excerpts dropped and the dossiers
  over budget, each holding its single kept excerpt
  (`over_budget_single_excerpt`). Conformance: every `spec/conformance/0.5/` vector
  expects the new sections and vector 008 pins rules, selection order and the
  budget. The NDA example is regenerated: 3 rules and 26 dossiers, the
  largest 615 tokens.

- **Digest 4: held and conceded counts, variant provenance, openings not
  signed as proposed, uncovered clause types and the equivalence label
  (issue #234, epic #236).** `digest_version` "4" replaces digest 3 in place
  (the digest-3 builder is deleted; nothing consumed it). The digest is still
  a deterministic projection of the precedent record, and the model still does
  the judging. Per clause it now adds `n_opened_standard` (signed deals whose
  clause opened with our standard) and `n_kept_standard` (of those, the ones
  that signed it); `positions` (signed deals by standard, each `vs_standard`
  label, or unjudged); on each signed variant `n_from_standard` (deals that
  conceded it from our standard) and `n_unchanged` (deals that signed the
  counterparty's opening exactly as proposed); and `changed_openings`
  (non-standard opening language that was not signed as proposed, grouped by
  the section 3.5.4 key, each with `n_to_standard` and `n_struck`, excluding
  an opening that is also the same deal's refused ask) with its uncapped
  `n_changed_openings_total`. At the top level `uncovered_clause_types` names
  every classifier-eligible taxonomy entry with no evidence clause, so the
  consuming reviewer can switch to its own direction instead of reading
  silence as acceptance. **The #240 label is used here:** variants, refused
  asks and changed openings carry their `label`; signed variants labelled
  `equivalent` collapse into one "equivalent to our standard" entry (`n_deals`,
  `n_texts`, at most two exemplar texts and refs); `less_protective` and
  `different_concept` variants are listed first, then unjudged ones, then
  `more_protective`, with the collapsed entry last; the cap applies after
  collapsing. `evidence.clauses[]` gains `n_opened_standard`,
  `n_kept_standard` and `n_changed_openings`, recomputed by the validator.
  Conformance: `spec/conformance/0.5/` is regenerated for digest 4 (vectors
  001-005 re-expected, 006 pins the opening rules, 007 the label collapse and
  `uncovered_clause_types`). `playbook scorecard` (shape v5) reports the
  digest counts for the acceptance run. `document_renderer` (the `view bundle`
  page) states the new facts in plain words ("opened with our standard in N
  signed deals; kept it in K", "from our standard in n", "signed as proposed
  in n", a "Not signed as proposed" list and one line naming the uncovered
  clause types). The NDA example is regenerated; its digest grows from about
  6,000 to about 8,100 tokens, under the 40,000-token budget. OPF-SPEC gains
  section 3.12.2.

- **Judge each distinct text once against our standard: the `vs_standard`
  equivalence label (issue #240, epic #236).** The exact-match `standard`
  fact says "they signed our words unchanged", which on counterparty paper
  is almost never true even where the concept is the same (0 of 16 signed
  counterparty-paper NDA records match exactly, 85 of 97 on our paper), and
  grouping by exact text turned one concept phrased five ways into five
  one-deal variants. Every distinct non-standard text of the OPF 0.5
  precedent record (a signed text, a non-standard opening, a refused ask)
  now carries `vs_standard: {label, reason, basis, check} | null`: `label` is
  `equivalent` | `more_protective` | `less_protective` | `different_concept`
  relative to `perspective.party`, judged once and shared by every deal,
  paper side and role carrying the text (cache key: sha256 over the agreement
  type, clause type, perspective party, the text's grouping key and our
  standard's; never paper side, document id or opening draft). This narrows
  owner decision #227 (c) for this one label only; nothing else on the
  consumer path is judged, and `null` is "not yet judged", never a guess.
  New judge kind `equivalence` on the store-backed machinery: `playbook
  judge` queues one item per distinct eligible text after mining (template
  mode only; a `standard: true` text and emergent mode queue nothing),
  `playbook judge --plan-only` reports `equivalence: N`, and `playbook
  project` reads the verdict store (read-only) and writes the labels,
  reporting how many texts are left unjudged. **Correctness is checked, never
  gated on the owner:** `playbook judge --check equivalence OUT` writes
  `judge/check-pending.jsonl` (the drafter's payload without the label or
  reason) for a separate `claude-opus-5-5` / `xhigh` agent, and `playbook
  judge-apply --check FILE` records each answer with the checker's model id
  and effort, rejecting any other model or effort unless
  `--allow-checker-model`; an agreement keeps the verdict, a disagreement is
  adjudicated by a fresh pinned agent (`judge/adjudication-pending.jsonl`),
  an unchecked draft still reaches the playbook with `check: null`, and an
  `owner` correction wins over every agent or check answer. `--api` answers
  both queues through the Message Batches API (`claude-opus-5-5`, `effort:
  xhigh`, structured outputs, no `thinking`, no forced `tool_choice`, no
  refusal fallback; CI uses a fake client). Schema (still-unfrozen 0.5):
  optional `vs_standard` on `textRef` and `refusedAsk`; three new validator
  rules, including that every label must trace to a stored verdict when the
  run's verdict store is present (`validate_document(verdict_store=...)`,
  automatic for `playbook validate` beside a `judge/verdicts.jsonl`).
  `playbook scorecard` (shape v4) gains an `equivalence` section: drafted /
  checked / agreed / adjudicated / unchecked per role, the agreement rate and
  the checker model ids seen in the store. `digest_version` stays "3": the
  digest hook that collapses equivalent variants is #234. The NDA example
  ships 27 canned equivalence verdicts and is regenerated. OPF-SPEC gains
  section 3.5.6; the skill's judge step, REFERENCE.md and ADOPTING.md
  document drafting, the blind check and owner overrides.

### Normative rule changes

- Digest 5 (issues #247, #234): a present `digest` MUST equal `build_digest_v5`
  over the document (the digest-3 and digest-4 constructions no longer
  validate), and each `evidence.clauses[]` entry's `n_opened_standard`,
  `n_kept_standard` and `n_changed_openings` MUST equal what `evidence.precedent` implies.

- OPF 0.6 (`spec/playbook.schema-0.6.json`, still unfrozen): a non-null
  `vs_standard` MUST NOT sit on a signed text whose `standard` is true or on
  a text of a clause with a null `our_standard`; `vs_standard.check.adjudicated`
  true implies `check.agreed` false; and, when the run's verdict store is
  present, every non-null `vs_standard` MUST trace to a stored verdict under
  its cache key with the same label.

- **Record what every clause opened with: OPF 0.5 (issue #233, epic #236).**
  A signed variant means much more when the record says where the deal
  started. Until now `opening_text` was recorded only for our standard
  language struck before signing, so an edited clause lost its opening
  (#232 made it one `modified` row) and a struck non-standard clause left no
  precedent at all. Every precedent record of a signed deal now carries
  `opened_with` (`standard` | `non_standard` | `absent` | `null`), and
  `opening_text` holds the first-draft text of the clause type whenever it
  differs from what was signed (under the section 3.5.4 grouping key) or the
  clause was struck, **whatever its origin and whatever paper the deal is
  on**. The record states facts only: whether an opening was held, conceded
  or moved to standard is for the consumer to derive. New engine-internal
  observation outcome `opening` (`observation_builder.OUTCOME_OPENING`) and
  a new optional `Observation.opened_with` (serialized as `opened_with` only
  when set); the opening row is written last, so every other observation id
  is unchanged. Only a deal with a detected executed copy records openings:
  an unsigned deal gets `opened_with` null and no opening row. Relocation
  guard: for a clause type with no terminal row, a first-draft node whose text
  survives in the signed copy is relocated, not struck, and produces no
  opening. `conceded_before_signing`, refused-ask and survival logic are
  unchanged; the position compiler, Floor candidates and the `inspect`
  tables ignore or list the new outcome as before (`playbook scorecard` and
  the `mine` coverage line leave `opening` rows out of the classification
  counts, so they stay comparable). `opening_text` no longer comes from
  `conceded_before_signing` rows. A struck non-standard clause whose origin
  is undetermined (e.g. no template clause) is now precedent with
  `signed_text` null and an `opening_text`, but is still not claimed as a
  refused ask. **One format, converted in place: `spec/playbook.schema-0.5.json`
  replaces `playbook.schema-0.4.json`** (deleted, with `spec/conformance/0.4/`;
  the conformance set is regenerated as `spec/conformance/0.5/` with a fifth
  vector for the opening evidence). The validator, assembler, `playbook
  precedent` and `find_precedent()` support 0.5 only; there is no
  `--opf-version`. OPF 0.5 also drops the optional `curation` section (the
  review loop that produced pins was retired in #239): the schema has no
  top-level `curation` property, no `curationPin` definition and no
  `identity.section_digests.curation`, `canonicalize` computes three section
  digests (evidence, posture, floor), and the validator rejects a 0.5
  document that carries `curation`. `digest_version` stays "3" until digest 4
  (#234); 0.5 has no consumer until contract-opf/contract-toaster#128 vendors it.
  `_DEVIATION_VS_TEMPLATE_VERSION` moves to 19 (L4 output changes for
  identical inputs): re-mine, not only re-project, a store written before
  this change. `playbook scorecard` (shape v3) gains `opening_drift` (per
  clause with `our_standard`, the share of our-paper signed deals that
  opened with our standard) and `template_drift.over_one_third_below_half`,
  the trigger for the deferred decision on older Exos forms. OPF-SPEC gains
  section 3.5.5. `examples/nda/` is regenerated: 128 precedent records
  (theta-logistics limitation of liability is a new, struck precedent) and
  14 openings: the eleven pairs the ticket predicted (`standard` 7,
  `non_standard` 4) plus three clauses that #235 newly classifies on the two
  counterparty-paper deals (see examples/nda/README.md).

- **Keyless content-similarity classification, so counterparty-paper clauses
  reach precedent (issue #235).** The heading-only classifier left clauses
  under a counterparty form's own headings ("Exceptions", "Protection",
  "Required Disclosure") unclassified, so third-party deals barely reached
  precedent. `clause_classifier.classify_tree` gains an optional
  `content_exemplars` mapping (taxonomy_id -> our standard's clause text, every
  template node joined; the pipeline passes the template's own standards).
  After the heading paths, the judge and parent inheritance, a node still
  `unclassified` that has body text is compared with each eligible exemplar by
  stopword-filtered token Jaccard (numerals kept) and assigned only when its
  best score is at least `CONTENT_ASSIGN_THRESHOLD` (0.25) and at least
  `CONTENT_MARGIN_RATIO` (2.0) times the runner-up's, under the new basis
  `content_similarity` at a confidence of `min(score, CONTENT_CONFIDENCE_CAP)`
  (0.5, below `AMBIGUITY_THRESHOLD`, so it never reads as a verified judge
  verdict). It runs on every segmentation path (default, LLM, agent) through
  `assign_by_content`, is a no-op in emergent mode and never runs on the
  template. Paper side is not an input: the same rule applies to every deal.
  `playbook mine` prints one line of classification coverage by basis
  (`exact_match`, `heading_similarity`, `judge`, `inherited`,
  `content_similarity`, `unclassified`, plus any other non-zero basis) and the
  same counts go into `run_manifest.json` under `classification_coverage`;
  nothing is added to the OPF document. `playbook scorecard` counts the new
  basis. `_DEVIATION_VS_TEMPLATE_VERSION` moves to 18 (L3 output changes for
  identical inputs). `examples/nda/` is regenerated: `theta-logistics` and
  `zeta-diagnostics` each gain precedent for seven more clause types
  (exclusions, standard of care, compelled disclosure, survival, injunctive
  relief, venue, entire agreement; `n_deals` 4 -> 6), 113 -> 127 precedent
  records, every previously-classified record unchanged. OPF-SPEC §3.3 names
  the basis in prose; no schema change.

- **Retire everything off the corpus -> playbook -> toaster path (issue
  #239).** The deal is the unit of precedent and the consumer's model does the
  judging, so the engine keeps only what turns a corpus into a playbook the
  toaster reads. Commands removed (no deprecation, no installs to protect):
  `curate`, `digest`, `judge-migrate`, `publish`, `render-prompt`, `report`,
  `view render` and `view apply`. `view bundle` stays as the one
  human-readable artifact; `inspect` stays as the skill's checkpoint, minus
  its deviation and risk columns (it shows each observation's `standard`
  fact instead) and its floor-candidates and coherence-flag sections.
  Modules deleted: `curation.py`, `chat_curate.py`, `viewer.py` (the review
  HTML, its feedback loop and `--alias-map` page), `aar.py`, `prompt_renderer.py`,
  `publisher.py` and `export_profile.py`. The `curation` section is no longer
  emitted or carried forward by `project` (OPF 0.4's schema allowed it; the
  0.5 schema, #233, drops it). The
  `digest` lives only inside `playbook.opf.json`: there is no
  `playbook.digest.json` sidecar. Config keys `scan_role_words_extra` and
  `scan_stopwords_extra`, which only `publish` read, are rejected as unknown
  keys. Floor candidates are accepted with `playbook floor sign`; the
  accept/reject plumbing behind `view apply` (`promote_floor_candidate`,
  `apply_floor_review`, the prior-decision carry-over in `floor propose`)
  is gone.
  **No judged deviation or risk.** The per-hunk deviation judge is retired:
  `--with-deviation-judge` on `mine`/`judge`, `StoreBackedDeviationJudge`,
  `BatchedDeviationJudge`, `DeviationJudge`/`assess_deviations` and its
  relocation fast paths, `RiskDelta`, the `deviation` kind of the pending
  queue, `judge-apply` and the rubric framework, the deviation section of the
  skill's REFERENCE.md, the `x_judgments` layer (`build_x_judgments`) and the
  `deviation_mode` run-manifest key. `DeviationResult` now carries only the
  deterministic `none` / `substantive` standard-check outcome; every
  observation keeps its `deviation`, `risk_delta` (a constant neutral/none
  placeholder) and `basis` ("deterministic") fields, so the observation store
  and the precedent record are byte-identical for the same corpus.
  `normalize_for_standard` and `is_standard_text` are untouched. `stub_basis_present`
  now watermarks on a stub scope decision only: no observation carries an
  unjudged basis any more.
  **A seam for new judge kinds.** The generic judge machinery stays and is
  now kind-extensible: `agent_judge.register_verdict_kind(kind, validate,
  matches)` teaches `judge-apply` a new pending-item kind (apply-time
  validation and kind inference), and `rubric.register_judge_kind(kind,
  prompt_version, surface)` adds its rubric version. `VerdictStore`,
  `PendingQueue`, the rubric stamp, `judge` / `judge-apply` and the plan
  output already work per kind. Add the kind to `scorecard.PENDING_KINDS` too.
  The L1-L4 stage cache version (`_DEVIATION_VS_TEMPLATE_VERSION`) moves
  to 17. The quickstart ends with `view bundle`, and its canned verdicts lose
  the four deviation lines (7 verdicts load).

- **One format: OPF 0.1–0.3, digest_version 2 and the 0.3 compiler surfaces
  are retired (issue #238).** There are no installed consumers, so nothing
  needs backward compatibility: the engine emits and validates exactly OPF
  0.4 / digest_version 3. `playbook project` loses `--opf-version`; the
  validator rejects any other `opf_version` (0.1, 0.2 and 0.3 included)
  with one "unsupported opf_version" error, and `playbook digest`,
  `playbook view bundle` and `render-prompt` refuse such a document with
  the same error (exit 1) instead of rendering it. Deleted: the 0.3 assembler
  branch, the digest 2 builder, `clause_library_compiler.py`, every 0.3-only
  surface of `clause_position_compiler.py` (observed positions, the rollup,
  `historical_stance` / `stance_detail`, `acceptable_if`, fallbacks,
  rejected, `negotiation_trail`, the coherence judge), the 0.3 accessors in
  `opf_accessors.py` and the 0.3 branches of every renderer that read them,
  the 0.1–0.3 schema files, the 0.3 / digest 2 conformance set, the 0.1 and
  0.2 example playbooks and validator fixtures, and the config key
  `provenance.min_evidence_n` (it only capped the 0.3 stance; a config that
  sets it is now rejected as an unknown key). The review HTML, the review
  prompt and the after-action report drop their stance, confidence and
  thin-evidence displays, which only a 0.3 document could fill. `playbook
  view apply` loses `--corpus-dir` and no longer writes `hints.yaml`
  (review items are clauses, which cite no single deal): `provenance`,
  `signed_version` and `order` corrections are reported as not applied and
  are set by hand in the deal's `hints.yaml`. OPF 0.4
  output is unchanged: the NDA reference playbook's `evidence`, `digest`
  and `floor` regenerate byte-identically. git history and contract-opf/opf
  keep the retired formats.

- **`playbook scorecard`: a counts-only scorecard of a derivation out-dir
  (issue #237).** Writes `<out-dir>/scorecard.json` and prints it as a
  table: documents, versions, signed and in-scope deals; template standards
  classified and `our_standard` coverage; classification by basis, the
  classified share of observations and distinct classified clause types
  per deal, each also split by paper side as a parity diagnostic only;
  precedent records, signed variants, refused asks and openings;
  `corpus.stats.dropped_observations` by reason; the template-drift
  distribution (per clause with `our_standard`, the share of our-paper
  signed deals that signed it); digest token estimate and capped clauses;
  and unanswered judge and segmentation queue items. The split of openings
  (precedent records with a non-null `opening_text`) by `opened_with`, the
  split of all precedent records by `opened_with` (#233) and dossier sizes
  (#228) are `null` until a playbook carries them.
  `--compare <scorecard.json>` prints the delta against an earlier card.
  The output is integers, ratios and closed-vocabulary labels only: every
  label read from the out-dir outside its vocabulary is written as
  `"other"`, every number read from it must be an integer count or is
  `null`, and nothing is keyed by a deal, file or clause type. To feed
  the basis counts, observations gain the vendor key
  `x_classification_basis`: how the cited node's taxonomy_id was reached,
  or `"aligned"` when it came from the aligned row. The L1-L4 stage cache
  version (`_DEVIATION_VS_TEMPLATE_VERSION`) moves to 16.

- **An earlier draft's copy of a clause joins the move row it belongs to
  (issue #232).** The aligner's global move phase chains a clause across
  drafts only at a near-exact or high-Jaccard match, and takes every clause
  it chains out of the taxonomy-bucket path. A clause edited in round one and
  then carried unchanged into the signed copy (v1 "five (5) years" → v2
  "three (3) years" == v3) was therefore chained from v2 onwards only. v1's
  copy had nothing left to bind to, and the deal showed a same-round
  `removed` + `added` pair. Downstream, that pair turned the opening text
  into a fabricated refused ask, or into a fabricated concession when it
  was our standard. After the move phase, a backward pass now offers each
  earlier draft's unmatched clauses to the move rows that start at the next
  draft, within one taxonomy bucket and under the bucket path's own bind
  rule (#222: Jaccard >= 0.70, or the localized-edit rescue, ranked Jaccard
  first). The bucket's free clauses in the next draft compete in the same
  ranking, so a row never takes a clause from a better partner. The pass
  runs newest draft pair first, so a row can be extended one draft at a
  time across several early edits. A clause a row already holds is never
  re-bound, and the row keeps its taxonomy_id (its latest member's). An
  extended row is `match_basis` "content_jaccard", and its
  `alignment_confidence` is its worst link's Jaccard. In the NDA example,
  six clauses become one row each. Four precedents change: governing law in
  `beta-industries` and two `gamma-holdings` clauses lose a fabricated
  concession, and `epsilon-systems`' compelled-disclosure clause loses a
  fabricated refused ask. Each now has `rounds` 1 and `opening_text` null,
  because the store records an opening text only for a clause struck before
  signing. `corpus.stats.dropped_observations` falls from 7 to 5. The L1-L4
  stage cache version (`_DEVIATION_VS_TEMPLATE_VERSION`) moves to 14.

- **A docling timeout recovered by a fallback is no longer cached; OCR-
  recovered text has its own reason (issue #231).** When docling times out
  on a version and the legacy fallback (pdfplumber for PDF, pandoc for RTF,
  python-docx for DOCX) or the `ocrmypdf` pass then recovers its text, that
  text is used for the run but stored in neither the extraction cache nor
  the per-deal L1-L4 stage cache, so the next `mine` retries docling on the
  version instead of leaving one legacy-extracted version among docling
  siblings for good (a mixed-extractor trail, the source of #122's alignment
  artifacts). A fallback after a docling crash, and a docling result the
  normalized-DOCX retry produced after a timeout, are cached as before.
  `version_ingest[].reason` and the published `x_ingest_reason` gain the
  value `ocr-recovered` for text recovered by the `ocrmypdf` pass;
  `backend-error` now means only a fallback that read the file's own text
  layer. `ocr-recovered` counts against `extraction.max_fallback` and in the
  `mine` fallback tally, and the inspection report flags it. The extraction
  cache format moves to 5: only stored `backend-error` fallbacks are
  re-extracted once (each may have been a timeout recovery or an OCR
  recovery), and `_VERSION_INGEST_REASON_VERSION` moves to 5.
  Also from #218, not noted at the time: on the deterministic segmenter, a
  scanned PDF (no text layer) used as `baseline.template` now raises
  `NoOCRRuntimeError` during template ingest. `mine` does not abort: it
  prints `WARNING: could not ingest template: ...` with the OCR remedy and
  runs WITHOUT a template (emergent mode, no "template standards" line).
  Before #218 such a template ingested as an empty tree and the run
  reported 0 template standards without saying why.

- **Signed anchors and version order from the documents themselves (issue
  #221).** Placeholder signature lines never count as signed: a `By:` value
  that is a bracketed placeholder (`[Name]`, `<Signature>`), `Name:`/
  `Title:`/`Date:` label residue, or has no run of two or more letters is
  blank, and `/s/ [Name]` is not an electronic signature. A section whose
  only filled values are generic captions (`By: Authorized Signatory`) is no
  longer `dual_signatures` at 0.90: it reads as not signed at 0.60 and
  escalates to a wired `signed_judge`. Each version's own timestamp (DOCX
  core-properties `modified`/`created` and the latest tracked-change
  `w:date`; PDF `/ModDate`) now seeds `order_versions`, so an unsigned
  deal's chain direction is no longer a lexicographic tie-break; `hints.yaml`
  timestamps still override per version, and the trail records
  `version_timestamps`. A deal with no detected signed copy gets no
  reversal detection and no `proposed_then_reversed` observations (counted
  under `dropped_observations` reason `refused_ask_no_signed_copy`), so its
  OPF 0.4 precedent records (`signed: false`) carry no `refused_asks`; the
  per-clause count of unsigned deals is what `evidence.precedent[].signed`
  already implies. No schema change. The L1-L4 stage cache moves to
  `_DEVIATION_VS_TEMPLATE_VERSION` 12.

- **Extraction reliability on scanned and slow documents (issue #218).** On
  the `extract_blocks` path (docling environment), a PDF that docling and
  pdfplumber return no text for gets a second OCR pass through
  `ocrmypdf --skip-text` (tesseract, already in the Docker image) before it
  is recorded as failed. A failure now carries a closed-enum reason
  (`timeout` or `no-text`) in `version_ingest[].reason`. A timeout is never
  cached, neither in the extraction cache nor in the per-deal L1-L4 stage
  cache (`out/.cache`), so the next `mine` retries it; a docling-environment
  no-text failure recorded while `ocrmypdf` was absent stops counting once
  it is installed, and `ocrmypdf` availability is part of the stage-cache
  fingerprint. The deterministic segmenter, which has no OCR in any runtime,
  now raises `NoOCRRuntimeError` on a PDF with no text layer instead of
  returning an empty tree, and the message names `segmentation.agent: true`
  / `segmentation.llm: true` on the Docker runtime. The published
  `corpus.documents[]` gains two `x_` extensions (no schema file changes):
  `x_mixed_extractors` (the deal's ingested versions came through more than
  one extractor) and `x_ingest_reason` (per-version reasons, index-aligned
  with `version_ingest`). `playbook doctor` lists `ocrmypdf`. The extraction
  cache format moves to 4 (only docling-environment PDF failures are
  invalidated) and `_VERSION_INGEST_REASON_VERSION` to 4.

- **The origin test for text removed before signing is the exact standard
  check (issue #229).** Whether a first-draft clause struck before signing
  was our standard language (our concession, `conceded_before_signing`) or
  theirs (their refused ask, `proposed_then_reversed`) is now decided by
  `deviation_classifier.is_standard_text`, the same exact match after
  `normalize_for_standard` (known party names neutralized) that #220 put on
  the consumer path, instead of the order-blind token Jaccard >= 0.92 it
  retired. A draft that flips a negation ("Neither party may assign" ->
  "Either party may assign"), deletes a mid-clause carve-out or negates a
  protection is their ask, no longer recorded as our concession. A fragment
  of a multi-node standard still counts as ours: its normalized text must
  occur on word boundaries inside the normalized whole standard (both sides
  run through `normalize_for_standard` with the same party names), so
  "either" no longer matches inside "neither". As before, a fragment that is
  a leading or trailing piece of our clause is still read as ours. The L1-L4
  stage cache identity (`_DEVIATION_VS_TEMPLATE_VERSION`) is bumped to 10.

- **OPF 0.4 + digest_version 3: the verdict-free per-deal precedent record
  (issue #223).** `playbook project` now emits `opf_version` "0.4"
  (`spec/playbook.schema-0.4.json`, a new file; 0.1/0.2/0.3 schemas are
  untouched and keep validating). `evidence` becomes `{clauses, precedent}`:
  one `precedent` record per (deal, clause) carrying the deal's signed text,
  whether it is our standard language (the deterministic exact check),
  `rounds`/`moved`, the text it opened with when our standard was struck,
  the asks refused before signing, and paper side as three-valued metadata
  that gates nothing; each clause carries `n_deals`, `n_signed_standard`,
  `n_variants` and `n_refused`, all distinct deals or distinct texts. No
  stance, band, risk or deviation verdict remains in evidence or digest;
  verdicts from an opt-in judged run go under the root `x_judgments`
  extension. The digest (`digest_version` "3") carries `perspective`,
  `agreement_type`, corpus counts, and per clause the grouped signed
  variants and refused asks with deal counts, citations and precedent ids.
  `playbook project --opf-version 0.3` keeps the 0.3 shape for one release.
  `validate`, `digest`, `view`, `report`, `render-prompt`,
  `resolve-citation`, `publish` and `export_profile` all read 0.4 (publish
  and export re-derive the digest after rewriting text, and publish
  coarsens `signed_at`). New conformance vectors under
  `spec/conformance/0.4/`; the 0.3 set is unchanged.
  `examples/nda/playbook.opf.json` is regenerated as 0.4.

- **Judged deviation/risk verdicts leave the consumer path (issue #220).**
  The consumer (a capable review model) does the judging; the playbook
  supplies precedent (owner decision 2026-09-13). With no deviation judge
  configured, now the default, L4 runs a deterministic standard check
  instead: each observation carries a `standard` fact (its text, with
  whitespace, case, punctuation and known party names normalized away,
  exactly equals the template clause for its
  taxonomy_id; a deal's clause split across nodes is compared as one merged
  text). There is deliberately no similarity tolerance: an order-blind
  token score absorbed reversed obligations ("Neither party may assign" to
  "Either party may assign"), deleted carve-outs and negation flips as our
  standard and `deviation` is derived from it: `none`
  when standard, `substantive` otherwise, `basis: "deterministic"`, with the
  neutral/none `risk_delta` placeholder OPF 0.3 still requires. Nothing is
  ever `needs_review` and nothing is queued, so identical signed text gets
  the identical answer whatever opening draft it was reached from. `project`
  reads no stance out of it: `historical_stance` is `no_signal`,
  `acceptable_if` and `fallbacks` are empty, and `stance_detail` is
  `{held: deals that signed our standard, of: every deal with the clause,
  basis: "all"}` (refused asks in `rejected` are kept). Judged deviation
  verdicts are an opt-in advisory layer for posture/floor work:
  `playbook judge --with-deviation-judge` / `playbook mine
  --with-deviation-judge`; by default the plan and the drain loop report
  `deviation: 0 pending`, and `judge-apply` notes that stored deviation
  verdicts only replay under the flag. Scope, classification and provenance
  judges are unchanged. The deviation-cache version is bumped to 9.
  `examples/nda/canned-verdicts.jsonl` drops its deviation verdicts and
  `examples/nda/playbook.opf.json` was regenerated. No schema file changed.

- **The deal is the unit of precedent (issue #216).** L4 now emits exactly
  one signed (or unsigned) observation per (deal, taxonomy_id), built from
  the signed version's own tree: its nodes for that clause joined in
  document order and cited to the first node. A clause split across several
  nodes is one precedent, not several. Text removed before signing is never
  `outcome: "signed"`. A clause with no signed slot whose own normalized
  text still occurs verbatim (fill-in blanks aside) in one clause-sized,
  contiguous stretch of signed nodes, for example a relocation the aligner
  left unpaired, is dropped and counted under the new
  `corpus.stats.dropped_observations` (reason `survives_in_terminal`).
  Otherwise it was removed, and the ORIGIN of its text decides what that
  means, never the deal's paper side (owner decision 2026-09-13): text
  narrowed or replaced before signing is removed even when its words recur
  in the signed copy; our standard (template) language struck — tested
  against every template node carrying the clause's taxonomy_id, not only
  the first — is our concession — the new
  engine-internal outcome `conceded_before_signing`, which never reaches
  `observed_positions`, `summary.rejected`, the digest's `unacceptable`
  list, render_prompt's refused asks or Floor candidates, and counts its
  deal as conceded in `stance_detail` and makes the position `negotiable`
  (only in a deal with a detected executed copy: in an unsigned deal it is
  dropped and counted, reason `removed_standard_no_signed_copy`, so a deal
  never shown to be executed is never a concession, issue #83);
  non-standard language struck is their refused ask,
  `proposed_then_reversed`, cited to the draft it came from (in an unsigned
  deal too, like any reversal); and a removal
  with no standard to compare against is dropped and counted (reason
  `removed_origin_undetermined`). Every detected reversal is its own
  `proposed_then_reversed` observation carrying its proposed text; a
  first-draft path number never claims it. `precedent_count`,
  `confidence.n_our_paper`/`n_counterparty_paper`, `stance_detail`
  held/of, and the digest's `n` all count distinct deals; the digest's
  `preferred_variations` count only deals that signed the text. Digest v2 `n`
  changed in place under an owner-authorized exception; the conformance
  vectors were regenerated and the change is recorded in
  `spec/CHANGELOG.md`. The deviation-cache version is bumped to 8, so a warm
  run rebuilds its observations. `examples/nda/playbook.opf.json` was
  regenerated. No schema file changed.

- **Citations span the whole clause; signature blocks leave clause text;
  summaries end on a sentence boundary** (issue #217). Every ingester
  (RTF/DOCX/PDF) now makes a clause node's `char_span` cover the whole
  clause — heading line through the end of its own body text, children
  excluded — instead of the heading line alone, so an OPF citation's
  `char_span` resolves to the clause language as OPF-SPEC §4 describes; the
  heading line moves to a new optional `ClauseNode.heading_span` (additive
  clause-tree schema field, see `spec/CHANGELOG.md`). A deterministic
  detector (`signed_detector.strip_signature_block`) cuts the execution
  trailer — "IN WITNESS WHEREOF", party captions, `By:`/`Name:`/`Title:`
  lines, signatory names — out of the clause it was absorbed into, after
  signed-copy detection, the our-party alias scan and provenance detection
  have read the unstripped tree; where it sat is recorded as
  `signature_block_span` on `corpus_manifest.json`'s `version_ingest` rows
  (engine-internal — the frozen OPF 0.3 `version_ingest` schema does not
  carry it, so the published playbook never does). `text_summary` — and with
  it `acceptable_if.if` and the digest's verbatim variant text — is now the
  first ≤ 300 characters ending on a sentence boundary (word boundary when
  the window holds no usable sentence end) instead of a mid-word 200-char
  cut. The per-doc stage cache is invalidated once
  (`_VERSION_INGEST_REASON_VERSION` 3, `_NORMALIZED_TREES_CACHE_VERSION` 2).
  `examples/nda/playbook.opf.json` regenerated: its counterparts clause no
  longer carries signature-block text (10 → 6 observations — the extra four
  were signature-block edits between drafts), and six canned verdicts that
  judged only signature-block differences were replaced by one for the
  remaining genuine counterparts rewording. No `opf_version` or
  `digest_version` change.

- **Canary corpus + CI gate** (`examples/canary/`,
  `tests/test_canary_corpus.py`, `make smoke-canary`): a four-document
  synthetic DOCX corpus — two negotiations, both with a version pair, two of
  them tracked-changes redlines — plus a hermetic, keyless CI job that
  asserts (a) the extractor environment a run resolves to matches a committed
  expectation, (b) a warm-cache replay performs **zero** re-extraction and
  quarantines **zero** documents with the L1–L4 stage cache deleted, so the
  extraction and segmentation caches alone must carry it, and (c)
  observation, round-move, and playbook-clause counts match
  `examples/canary/expected.json`. Written after the 2026-08-22 production
  re-derivation in which `docling` silently vanished from the host venv:
  extraction fell back to `legacy`, the extraction cache key changed
  (`extractor_env`, issue #77), the canonical text changed with it, the
  segmentation cache missed, and 43 of 44 documents quarantined as
  `AgentSegmentationPending` with observations falling from ~2,400 to 66 —
  reported by the engine as a segmentation problem two layers above the
  actual fault, and caught by nothing in CI.
  `tests/test_canary_corpus.py::test_canary_reproduces_the_incident` replays
  that exact cascade and asserts the new extractor check names the real
  layer first. Runs in ~4s and installs no system packages (DOCX only, no
  `pandoc`, no `docling`, no `ANTHROPIC_API_KEY`). No engine behavior change.
- **Extraction-cache format changes are now scoped instead of discarding the
  whole cache.** A change to `extract_blocks`'s output used to be expressed by
  bumping a `format_version` inside the cache KEY, which invalidated every
  entry for every file — a full corpus re-extraction (1h45m–5h17m on a
  44-document / 161-version corpus, against ~0 for a warm cache). Two such bumps landed within one month (three hours apart on the same day,
  so a corpus older than either paid one full re-extraction, not two), for
  changes that each affected only a subset of entries. A format bump is now a rung on a ladder
  (`playbook_engine/cache_format.py`) that declares what it did to stored
  entries: a `migrate` callback that rewrites them into the new shape, an
  `affects` predicate that names only the entries the change actually broke,
  or an explicit `discard_all=True` for a change that genuinely invalidates
  everything. `ExtractionCache` probes older-version keys on a miss and walks
  any hit up that ladder, so an entry survives unless a rung says otherwise.
  The two historical bumps are retro-fitted as the first two rungs: issue #81
  (structured `ExtractorLabel`) is a migration, and issue #84 (normalize-and-
  retry for redline DOCX) is a predicate matching only DOCX entries that
  recorded a docling→legacy fallback. Migration is conservative by
  construction — a predicate that cannot decide, or a label that cannot be
  reconstructed exactly, invalidates the entry rather than guessing it
  current. No cache file format change: stale entries are re-filed under the
  current key on first lookup, and `ExtractionCache(..., migrate=False)`
  restores the old cold-read behavior.
- **Judge verdicts are now versioned by rubric, so a criteria change
  invalidates the verdicts it should — and only those.** The verdict store is
  keyed by clause *content*, so previously a change to the judging criteria
  (the taxonomy under `spec/taxonomy/`, the answer vocabularies, the judge
  prompts in the `playbook-from-corpus` skill) replayed every banked verdict
  unchanged and unreported: a re-derivation seeded ~1,444 stored verdicts and
  re-queued only 246, with no way to tell whether the ~1,200 replays still
  held. Every verdict now carries the rubric it was produced under
  (`"<manual>+<derived>"`; see `playbook_engine/rubric.py`) — a
  hand-maintained half for the prose rubric, and a derived half that tracks
  the taxonomy for `classify` and the agreement-type definition for `scope`
  automatically. A hit stamped with a rubric that has since moved is
  re-queued instead of replayed, and `playbook judge` / `judge --plan-only`
  report the counts.
- **New `playbook judge-migrate`** — the upgrade path for an existing store.
  Reports how many stored verdicts are current / legacy (unstamped) / stale,
  and adopts the legacy ones by stamping them with the current rubric,
  preserving the banked human judgment rather than discarding it. Known-stale
  verdicts are re-stamped only under an explicit `--accept-stale` (scopeable
  with `--kind`). Re-stamping appends, leaving the prior record as an audit
  trail. Existing stores keep loading unchanged until migrated.
- **New `playbook judge --accept-stale` / `--strict-rubric`** — replay
  known-stale verdicts as-is for one run, or conversely treat unstamped
  pre-versioning verdicts as stale and re-queue them.
- `judge/pending.jsonl` records now carry the `rubric_version` in force when
  the item was queued, so `judge-apply` stamps each incoming verdict with the
  rubric the question was actually asked under (no `--config` needed).
Environment-drift prevention. Three real incidents on the same machine — a
vanished `docling`, a three-day-stale Docker image, and a symlink-staged corpus
that read as empty inside the container — all had the same shape: the
environment changed, nothing announced it, and the run completed looking like a
success. These changes make the wrong environment hard to be in, rather than
adding warnings after the fact.

- **`playbook stage` writes real file copies by default** (was: absolute
  symlinks). The documented Docker-first workflow bind-mounts the corpus
  read-only, where host symlinks dangle — and a dangling symlink is invisible
  to `Path.is_file()`, so a fully staged 161-version corpus reported "no
  .docx/.pdf/.rtf files found in any document directory" for every folder.
  `--copy` was documented as the fix but was not the default, so the documented
  primary path and actual practice had diverged. **`--symlink` is the opt-out**
  and prints plainly what it costs; `--copy` is still accepted and is now
  a no-op. Library callers: `staging.stage()` and
  `intake_plan.execute_staging_plan()` now default `copy_files=True`.
- **Broken symlinks in a corpus are named as such.** `lint-corpus` gains
  `CORPUS_DANGLING_SYMLINKS` (error) and `CORPUS_SYMLINKS_ESCAPE_ROOT`
  (warning), and suppresses the misleading `NO_SUPPORTED_FILES` /
  `DOC_NO_SUPPORTED_FILES` errors when broken symlinks are the actual cause.
  The message names the read-only container mount and the fix.
- **The preflight is now a precondition, not a suggestion.** `playbook mine`,
  `playbook segment`, and `playbook judge` run the `lint-corpus` checks before
  doing any work and refuse to start on errors, so an ad-hoc invocation can no
  longer skip them (#172). `--skip-preflight` opts out.
- **`playbook doctor`** — a new corpus-free, config-free command reporting the
  engine version, the container image stamp, and every external tool the
  pipeline can shell out to, with what each absent one silently costs. Backed
  by a new `playbook_engine.environment` module that *declares* that set in one
  place instead of leaving it implicit in `shutil.which` calls. `--strict`
  exits non-zero on any missing tool, for setup scripts and CI.
- **The Docker image is stamped and checked.** The build records the engine
  version and git commit as OCI labels and at
  `/etc/playbook-engine-image.json`, and refuses to build if the declared
  version disagrees with what pip installed. `make docker-run` now depends on a
  new `make docker-check`, which refuses to start a container whose engine
  version differs from the source checkout (an unlabelled image fails the same
  way) and warns on a commit mismatch. `ALLOW_STALE_IMAGE=1` opts out.
- **The scaffolded `playbook.config.yaml`** now carries a commented
  `extraction:` block explaining that the default `auto` degrades silently when
  `docling` is absent, and that declaring `extractor: docling` turns that into a
  refusal to start.
- **A run now records the environment that produced its output directory,
  and the next run checks itself against it** (issue #121). `mine`/`judge`/
  `segment` write `<out>/run_manifest.json` — engine version and git build, the
  resolved extractor environment, the extraction/stage cache format
  versions, the segmentation model/prompt/schema identity, and an opaque
  config+taxonomy hash — and preflight the next run against it before any
  work starts. Previously nothing read any provenance back on a later run:
  when `docling` vanished from a host venv, `extraction.extractor: auto`
  silently resolved to `legacy`, every version missed the
  `extractor_env`-keyed extraction cache (#77) and then the
  canonical-text-keyed segmentation cache, and 43 of 44 documents landed
  in `AgentSegmentationPending` quarantine with observations down from
  ~2,400 to 66 — reported two layers below the real fault.
  A matching environment prints **nothing**. A mismatch that would silently
  redo or invalidate work (extractor environment changed, extraction cache
  format bumped, engine downgraded, clause splitter changed) stops the run
  before it starts and explains in plain English what would be redone, how
  to fix it, and emits a copy-pasteable block of environment facts — no
  paths, party names, or contract text — safe to paste into a public issue.
  Pass `--accept-environment-change` to proceed anyway. Advisory differences
  (a config edit, an engine upgrade) print one short `note:` line and
  continue. Existing output directories have no manifest and are treated as
  a first run: silent, then stamped.

### Normative rule changes

A conformant validator MUST reject every `opf_version` other than "0.6"
(issues #247, #238, #233): 0.1, 0.2, 0.3, 0.4 and 0.5 documents are no longer
accepted.

For `opf_version` "0.6" a conformant validator MUST also reject a document
that carries a top-level `curation` section or an
`identity.section_digests.curation` entry (issue #233): OPF 0.6 has neither.

For `opf_version` "0.6" a conformant validator MUST also reject (issue #233,
OPF-SPEC §3.5.5): a precedent with `signed` false whose `opened_with` or
`opening_text` is not null; a precedent whose `opened_with` is `"absent"` or
null but whose `opening_text` is set; and a precedent whose `opening_text`
has the same section 3.5.4 grouping key as its `signed_text`, or whose
`moved` is not true.

For `opf_version` "0.6" a conformant validator MUST reject: a precedent id
that is duplicated or differs from its recomputation; more than one
precedent per (document_id, taxonomy_id); a precedent whose taxonomy_id
names no clause or whose document_id is not in `corpus.documents`; a
precedent whose `signed` disagrees with its document's `signed_version`;
`standard: true` with no `signed_text`; clause `n_*` counts that differ
from what `precedent` implies; and a digest that differs from
`build_digest(document)` (OPF-SPEC §3.5.4, §3.12.1).

For `opf_version` "0.6" a conformant validator MUST also reject (issue #247,
OPF-SPEC §3.8): an in-scope `corpus.documents[]` entry that lacks either
`signed_on` or `signed_on_basis`; a `signed_on` that is not a real `YYYY-MM-DD` or `YYYY-MM`
date in 1980-2099; a `signed_on_basis` that is present when `signed_on` is null,
or absent (or not one of `document_text`, `signature_block`, `filename`,
`file_metadata`) when `signed_on` is set; a `signed_on` on a document whose
`signed_version` is null (a deal with no detected executed copy has no date);
and a precedent whose `signed_on` differs from its document's `signed_on`
(the optional `signed_at` and its `YYYY-Qn` quarter form no longer exist).

## [1.0.1] - 2026-08-22

- **Round-move attribution now recovers real author attribution on the
  default extraction path** (issue #118, building on #112): tracked-change
  positions are bridged between docling's and the legacy DOCX adapter's
  text-coordinate spaces via order-preserving text-unit alignment, instead
  of relying on character offsets that only matched when both sides
  happened to already share a coordinate system. Measured against the
  production corpus: attribution precision improved from 61.6% to 91.3%
  and wrong-clause attributions dropped ~80%, where previously `moved_by`
  read `"unknown"` corpus-wide for any docling-extracted redlined document
  — i.e. nearly all of them, since docling is the default extractor.
- **`party_side_for_author` no longer defaults an unmatched author to
  `"counterparty"`** (issue #119): previously, once any
  `provenance.our_party_aliases` were configured, an author matching none
  of them was silently assumed to be the counterparty rather than reported
  as `"unknown"` — guessing a side the engine had no positive evidence for.
  A new `provenance.our_authors` config field (personal names, initials,
  and/or emails — distinct from the entity-name `our_party_aliases`) lets
  a corpus positively identify its own people; an author matching neither
  list now correctly reads `"unknown"`. **This changes output for any
  corpus with `our_party_aliases` already configured** — re-derive to pick
  up corrected attribution.
- **Signed-copy detection**: a trailer-matched signature section with no
  filled `By:`/`/s/` evidence and no heading corroboration now resolves to
  a confident, deterministic `unsigned_trailer_reference` basis instead of
  the ambiguous `empty_signature_section` bucket (issue #117), removing an
  LLM-arbitration escalation that `d9ffde7`'s absorbed-trailer fix had
  introduced for roughly a third of one measured corpus. Heading-matched
  empty sections are unchanged and still escalate to arbitration.
- `README.md` now links the real, corpus-derived, party-anonymous
  published playbook example (issue #99).

## [1.0.0] - 2026-08-22

Engine 1.0.0 / OPF 1.0 — first non-beta release. The format is no longer
"breaking changes possible until 1.0"; see the spec's §11 stability policy.

### Normative rule changes

- **§11 Stability policy** (docs/OPF-SPEC.md §11, normative, effective at
  1.0): within the 1.x series a release MAY add a new OPTIONAL field or a
  new `x_*` vendor extension; it MUST NOT add a new REQUIRED field, remove
  or retype an existing field, or change what an existing field means or
  how its contents are selected — any of those requires a 2.0 release.
- **§11 Normative-rule-change policy** (docs/OPF-SPEC.md §11, normative,
  effective at 1.0): any new or changed MUST — whether or not it touches
  the schema — MUST get an entry under this heading, in the release it
  ships under. This entry is the first one recorded under the policy it
  announces.
- **§3.13 Identifier uniqueness** (docs/OPF-SPEC.md §3.13, normative,
  effective 2026-07-29, pre-existing): `evidence.clauses[].id`,
  `evidence.clause_library[].concept_id`, `floor.invariants[].id`, and
  `corpus.documents[].document_id` MUST be unique among siblings, in every
  OPF version. This rule shipped (issue #70) as a blocking validator rule
  with no schema change and no version bump — the motivating case for the
  policy above — and had no `CHANGELOG.md` record until this entry.

### Removed

- Removed `playbook_engine/eval_harness.py`, `playbook_engine/review.py`,
  `playbook_engine/review_orchestration.py`, and `docs/ORCHESTRATION.md`
  (issue #110) — 1,368 lines of CLI-unreachable code: `eval_harness.py` had
  zero package importers (its own docstring scoped the live-eval run out of
  its purpose), and `review_orchestration.py` / `review.py` were reachable
  only from their own dedicated tests, never from `playbook_engine/cli.py`.
  `review.py`'s `write_review()`/`review.json` artifact was also read by two
  cross-cutting privacy tests (`tests/test_born_safe_holistic.py`,
  `tests/test_pipeline_llm_seg.py`) as a redundant secondary check —
  `review.json` is derived entirely from `scope.json` / `trail/*.json` /
  `observations.jsonl` / `corpus_manifest.json` / `coherence_flags.json`,
  each of which those tests already assert directly (`coherence_flags.json`
  is likewise swept directly by `tests/test_born_safe_holistic.py`), so the
  coverage is unchanged with those checks removed. `inspection_report.py`'s independent, CLI-reachable
  `_version_ingest_review_flags` / `_load_review_flags` (an optional,
  back-compat `review.json` sidecar reader) are untouched. The removed code
  is recoverable at commit `7737a1e` (the last commit where these files were
  present) for anyone reviving the eval-harness or checkpoint-orchestration
  work tracked by issues #151/#152 (pre-migration tracker numbers; not
  issues in this repo).
- `posture.rubric` removed — prose Posture + Floor + Evidence are the
  interface.

### Breaking

- **Breaking**: Removed the `playbook compile` and `playbook view document`
  CLI commands (issue #109) — both were redundant spellings of existing
  pipelines (`compile`'s options were exactly `mine`'s plus `--stop-after`,
  and `view document` was a self-declared deprecated alias). Use
  `playbook mine` followed by `playbook project` in place of `compile`, and
  `playbook view bundle` in place of `view document`.
- **Breaking**: `playbook_engine.publisher`'s party-scan vocabulary is now
  agreement-type-neutral by default (issue #107) — the education-specific
  role words (`educational`, `academic`, `affiliated`, `affiliate`) and
  stopwords (`school`, `student`, `students`, `university`, `college`) that
  used to be baked into `publish_playbook`'s defaults are no longer assumed.
  This changes two independent things for an education-flavored corpus:
  - Step-5.5's institution gate (not suppressed by `--accept-residue-risk`;
    individual matches can be exempted only via `--config`'s
    `scan_role_words_extra`) now HARD-BLOCKS publish, raising
    `PublishError`, on phrases it used to treat
    as a benign role/qualifier and let through, e.g. "the affiliated
    university" or "each educational university representative" (a bare
    "University" alone was never matched by this gate, before or after).
  - The advisory proper-noun sweep (pre-migration tracker #211; not an
    issue in this repo) (`residue_report.json`, does not block) surfaces
    more generic institution nouns like "school" or "student" that it used
    to treat as stopwords and silently drop.
  - `playbook publish` now has a `--config <path>` option: pass the
    corpus's own engine config (one carrying `scan_role_words_extra` /
    `scan_stopwords_extra` — see `config.py`'s module docstring, and the
    shipped `examples/affiliation-config/playbook.config.yaml`) to merge
    those words back into both the gate and the sweep and restore prior
    scan behavior. Without `--config`, publish uses the neutral defaults
    only, regardless of what the corpus was mined with.

### Added

- Negotiation dynamics in Evidence (§3.5.3): `proposed_by`, `observed_at`,
  `counterparty_ref`, `summary.stance_detail`, per-clause
  `negotiation_trail`.
- Resolvable citations (§4.1): `corpus.documents[].version_files` content
  addresses, `corpus.snapshot.manifest_hash`, `playbook resolve-citation`.
- Reserved `x_*` vendor-extension namespace (§10.1).
- Reference consumer: `playbook render-prompt` composes
  Evidence+Posture+Floor into a review-ready system prompt.
- Conformance vectors for canonicalization + digest (§10.2): `spec/conformance/`
  (`manifest.json` + plain-JSON `vectors/*.json`), the standalone,
  non-Python-dependency normative reference a downstream port of
  `canonicalize.py`/`digest.py` must reproduce to be conformant, checked
  against by `tests/test_conformance_vectors.py` (issue #115).
- `provenance.our_authors` config list (issue #119): the people-namespace
  counterpart to `provenance.our_party_aliases` — personal names,
  initials, and/or email addresses, matched against DOCX tracked-change
  (`w:ins`/`w:del`) author metadata separately from the entity/org names
  `our_party_aliases` holds. Optional; defaults to `[]`.

### Fixed

- **Correctness**: `observation_builder.party_side_for_author` no longer
  guesses `"counterparty"` for a tracked-change author that fails to match
  any configured `our_party_aliases` (issue #119). Previously, once ANY
  `our_party_aliases` were configured, an author matching none of them
  fell through to `"counterparty"` — the exact guess the function's own
  "never guess" docstring said never happens, and (verified against a real
  production corpus) a systematic one-directional bias, since a DOCX
  tracked-change `author` is a person's name/initials, a namespace
  `our_party_aliases` (entity/org names) was never going to match by
  containment. An author matching neither `our_party_aliases` nor the new
  `our_authors` is now `"unknown"`, symmetric with the already-correct
  no-aliases-configured case. **Behavior change**: for any corpus with
  `our_party_aliases` configured today, previously-`"counterparty"`
  `proposed_by`/`moved_by` values for authors not in `our_authors` become
  `"unknown"` on the next mine.
- **Correctness**: round-move/clause tracked-changes attribution
  (`moved_by`/`proposed_by`) now works on the default DOCX extraction path
  (issue #118). `TrackedChange.char_span` is always an offset into
  `docx_ingester`'s own paragraph-join text, but under
  `extraction.extractor: auto` (the default), the diffed `ClauseTree` for a
  DOCX usually comes from docling instead — a different coordinate space —
  so span-overlap candidate selection (`tracked_changes_overlay.
  enrich_clause_diff`, issue #112) was comparing numerically coincidental
  offsets on that path, reliable only on the legacy-adapter path. A new
  coordinate-space bridge (`extraction.bridge_tracked_change_spans`)
  aligns `docx_ingester`'s own text-unit stream against docling's block
  stream (order-preserving, so a repeated boilerplate clause aligns to its
  own position rather than the first occurrence) and translates each
  tracked change's span into the tree's actual coordinate space before
  matching runs; a version whose bridge can't be confirmed has its spans
  cleared rather than left as an untrustworthy raw value. A round-level
  fallback tier (`tracked_changes_overlay.round_level_fallback_attribution`)
  attributes an otherwise-unmatched clause change to a version's tracked-
  changes author when that version's side channel carries exactly one
  distinct author string — refusing outright whenever two or more distinct
  authors are present, never guessing between them. Also fixes
  `tracked_changes_overlay._jaccard` returning a false "perfect" `1.0` for
  two empty (all-stopword) token sets instead of `0.0`. **Behavior
  change**: a mine over a DOCX corpus using the default docling extractor
  now recovers real `moved_by`/`proposed_by` attribution where it
  previously read `"unknown"` corpus-wide; ships together with issue #119
  above so the recovered attribution resolves to `"us"`/`"counterparty"`/
  `"unknown"` correctly rather than converting honest unknowns into
  confidently wrong `"counterparty"` guesses.

## [0.2.0]

OPF v0.2 — the three-section model. Summary of the spec's Appendix B:

- Three-section document: **Evidence / Posture / Floor**, with the
  determinism boundary (§5) — Evidence advisory, Posture soft, Floor hard.
- `historical_stance` (descriptive) replaces `rollup.position`
  (prescriptive).
- `composes` — pinned external clause-intelligence modules, recorded for
  lineage (§3.4).
- Producer/author/consumer responsibilities (§6); Posture interview (§7);
  lineage boundary with the consumer (§8).
- `identity` — canonical serialization, `content_hash`, per-section
  digests, producer-assigned `id`/`version`/`supersedes` (§3.10).
- `curation` — embedded attorney-pinned positions surviving recompile with
  deterministic conflict-flagging (§3.11).

## [0.1.0]

- Initial draft: risk-delta model, provenance rule, dual structure (clause
  positions + clause library), citation requirement, taxonomy curation
  model.
