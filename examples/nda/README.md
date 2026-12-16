# NDA example

A wholly synthetic second agreement type (Mutual Non-Disclosure Agreement) --
fictional parties (AlphaCorp Holdings, Beta Industries, Delta Ventures,
Epsilon Systems, Gamma Holdings, Theta Logistics, Zeta Diagnostics),
fictional clause text, no real corpus and no confidential source material
(config.yaml's header declares this, and the repo's legal owner confirmed it
before these files were tracked -- see issue #111).

It exists to prove the engine is agreement-type-general on more than the one
type (Educational Affiliation) that has ever actually run -- and, since issue
#9, ships as a **fully worked, genuinely judged playbook** (populated
Posture and Floor, not just a compiling corpus):

```
config.yaml              -- the real config: template mode, agent segmentation
config.smoke.yaml        -- deterministic-segmentation override, see below
standard-form.rtf        -- AlphaCorp's canonical NDA template
corpus/                  -- six fictional negotiations (four on our paper, two
                             on counterparty paper)
canned-verdicts.jsonl    -- pre-computed judge verdicts (classification,
                             provenance, scope, and the 27 `vs_standard`
                             part-by-part equivalence judgments, the one `deal_date`
                             question, and the 5 `absence_check` spot-checks of
                             the verified absences) for every item the
                             deterministic pipeline can't resolve on its own
                             (deviation is never judged by default -- it is
                             the deterministic standard check)
posture-answers.json     -- the six-question GC-interview answers used to
                             author posture.system_prompt
playbook.opf.json        -- the derived, worked playbook: populated
                             evidence + posture + floor. THE reference
                             artifact -- see "The worked playbook" below.
precedent.jsonl          -- the sidecar `playbook project` writes beside
                             playbook.opf.json: one evidence.precedent record
                             per line, sorted by id; its sha256 is recorded
                             under the playbook's root `x_sidecars`, and
                             test_committed_nda_sidecar_belongs_to_its_playbook
                             keeps the two in sync
```

## The worked playbook

`playbook.opf.json` is committed as an **OPF 0.6** document (`opf_version`
"0.6", issues #223, #233 and #247): the verdict-free per-deal precedent record with a
`digest_version` "5" digest. 29 clauses across all six deals, 155
`evidence.precedent` records, one per (deal, clause): what each deal signed, whether
that is our standard language (`standard` — an exact match after
normalization, never a judged verdict), what the clause opened with
(`opened_with`, plus the first-draft `opening_text` whenever it differs from
what was signed), whether the clause moved, and the asks refused before
signing. It demonstrates a real refused ask from a
proposed-then-reversed round-trip (a `residuals` clause inserted in v2 of the
three-version `zeta-diagnostics` deal and struck again before signing -- the
reversal detector needs >=3 versions on a deal to observe this; its
`opened_with` is `absent`); and no
stance, risk or deviation verdict anywhere (the consumer model does the
judging; each clause's `n_signed_standard` of `n_deals` is the fact it reads).
It also carries a populated `posture.system_prompt` from a six-question GC
interview, and three signed `floor.invariants`: two auto-promoted from the
interview's "sacred clauses" answer (exclusions from Confidential
Information; survival of confidentiality obligations) and one hand-authored
conditional hard line via `playbook floor sign` (limitation of liability, if
present, must not reach a confidentiality breach -- responding to the
$50,000 liability cap that appears in three of the six deals, introduced by
the counterparty in two of them). OPF 0.6 is the only format the engine
emits (issues #238, #233).
`corpus.stats.dropped_observations` counts removed rows that yield no
concession or refused ask. Since #233 that is no longer "no precedent": a
removed clause's text still reaches precedent as the clause's opening (below).
A clause edited in an early round and then carried unchanged into the
signed copy is one `modified` clause (issue #232). The global move phase
chains the identical later copies into one row first, and that row is then
extended backwards, one draft at a time, under the bucket path's bind rule.
Before #232 the earlier copies were left with nothing to bind to, and the
deal showed a same-deal removed/added pair. Six clauses in this corpus are
now one row each. Five were edited in the first round: governing law in
`beta-industries` (Delaware to New York); confidentiality of discussions
and breach notice in `gamma-holdings`; the `epsilon-systems` first draft's
compelled-disclosure clause, which lacked the notice proviso the later
drafts add; and the `zeta-diagnostics` first draft's
exclusions paragraph (Jaccard 0.79 to the second draft's copy). The sixth
is `beta-industries`' survival period: three years, then five, then three
again. The removed/added pair had turned the opening text into a fabricated
concession (`beta-industries` governing law, `gamma-holdings`), a
fabricated refused ask (`epsilon-systems`), or a dropped observation
(`removed_origin_undetermined` in `zeta-diagnostics`, `survives_in_terminal`
in `beta-industries`). The four precedents that changed now have `rounds` 1
and carry the first draft as `opening_text` (issue #233, below).
Below the 0.70 Jaccard threshold the aligner binds two drafts only as a
localized edit: Jaccard of at least 0.5 and exactly one contiguous edit span.
`beta-industries`' second draft struck the independent-development exclusion
and the burden sentence from the exclusions clause (Jaccard 0.68, three
separate edit spans). That draft is therefore its own row, and its whole text
is the refused ask the signed copy reversed. The old aligner reduced it to
the one-letter fragment "c". In `theta-logistics` and `zeta-diagnostics` the
compelled-disclosure clause gained an appended notice proviso (Jaccard 0.48).
It splits into removed + added, and the removed text is counted as
`survives_in_terminal`.

**How each distinct text compares with our standard (issues #240, #243).** Every
non-standard text the record carries (32 distinct signed texts, 4 distinct
non-standard openings, 2 distinct refused asks: 37 in all) has a `vs_standard`
judgment made once against the standard form, part by part, and shared by
every deal that carries the same words. Each of this form's clauses is one
template passage, so each standard is one part; the judgment says how the
text compares with it and what it adds, and the label is derived from that:
11 equivalent (for example the six parties clauses that only fill in the
party names and keep the exchange mutual), 5 more protective, 19 less
protective (including a governing law or venue other than our chosen
Delaware, and the counterparty's refused residuals ask), and 2 mixed (a notice
deadline of five business days instead of "promptly", less protective, that
must now be in writing, an addition that is more protective; and a
counterparty form that narrows disclosure to employees but drops the
recipient's responsibility for them). The canned verdicts are `basis: "agent"` with `check: null`:
this fully offline example runs no independent check, which is what a
real run adds with `playbook judge --check equivalence`. An exact match with
the standard (`standard: true`) is never labelled, and `vs_standard` is
`null` on it.

**What the digest says about it (issues #234, #247).** The `digest` is digest 5:
besides each clause's standard and deal counts it says how often we held our
standard when we opened with it, whether a signed variant was a concession or
the counterparty's own words signed unchanged, which non-standard openings
did not survive as proposed, and which clause types the corpus has no
evidence for. Governing law shows it: it opened with our standard in 4 deals
and kept it in 2; the New York variant (2 deals) was reached from our
Delaware standard in both (`n_from_standard` 2), while the California variant
(`theta-logistics`, `zeta-diagnostics`) was the counterparty's own opening,
signed unchanged (`n_unchanged` 2, `n_from_standard` 0). Limitation of
liability lists the $50,000-cap opening as one entry across its three deals
(`n_struck` 1, for `theta-logistics`), compelled disclosure lists
`epsilon-systems`' first draft (`n_to_standard` 1) and the counterparty forms'
notice-free opening, and `uncovered_clause_types` is empty: every taxonomy
entry has precedent. The texts judged equivalent to our standard collapse into
one entry per clause (the six parties clauses become one). Digest 5 adds the signing months: every clause, signed
variant and refused ask carries `first_signed` / `last_signed` (see below).
The digest is about 13,000 tokens (chars/4 of its canonical form), well
under the 40,000-token budget.

**When each deal was signed (issue #247).** `corpus.documents[].signed_on`
and `signed_on_basis` record the date read off each executed copy. Four of
the six signed copies date their signature block (`signed_on_basis`
`signature_block`; the latest signatory date is the date, so `beta-industries`
is 2022-03-16 though its first signature is dated 2022-03-14). `zeta-diagnostics`
dates its signatures `03/04/2023`, which reads two ways (March 4th or April
3rd), so no deterministic reader takes it; the one `deal_date` question that
leaves goes to the judge, whose canned answer is `null` (the passage does not
say which), and the date stays `null`. `theta-logistics` states no date at all
(`null`; RTF carries no file metadata, and its file name has none). Nothing is
guessed. The digest's corpus span is 2022-03 to 2022-11.

**The hard-rule manifest and the critic dossiers (issue #228).** Beside the
digest the playbook carries `manifest`, `dossiers` and `provenance_index`
(OPF-SPEC section 3.12.3), all derived from the document. The manifest has one
rule per signed Floor invariant, three here. The two interview-promoted
invariants name no clause, so they are `judged` rules with a null `clause_id`
and `fallback_language`; the hand-signed liability line names
`limitation_of_liability`, which has no standard text, so its fallback is null
too. None states `x_required_presence`, `x_condition` or `x_permissible_proof`,
so none demands presence and all are judged (`playbook floor sign` takes
`--requires-presence`, `--condition` and `--proof` for a rule the signer wants
machine-checkable, and such a rule must name its clause with `--clause`). `dossiers` holds one dossier per clause: 29, the largest 864
tokens and the median about 280, none over its 1,000-token budget, so none
drops an excerpt and no text is cut. Governing
law shows the excerpt order: first the concession on record (`beta-industries`
opened with our Delaware standard and signed the New York variant), then the
next signed variant (`theta-logistics`' California language, signed as the
counterparty proposed it).

**What every clause opened with (issue #233).** Every precedent says what
its clause opened with, as a fact, whatever the origin of the first draft's
text. Of the 128 records, `opened_with` is `standard` for 91, `non_standard`
for 34 and `absent` for 3 (the `zeta-diagnostics` residuals clause above, and
the compelled-disclosure clause in `theta-logistics` and `zeta-diagnostics`,
whose first-draft copy is not bound to the clause type, so only the later
copy is). 14 records carry an `opening_text`, because the first
draft differs from what was signed: seven opened with our standard and were
edited before signing (`beta-industries` governing law, venue and standard of
care; `delta-ventures` governing law and venue; `gamma-holdings` discussions
and breach notice); seven opened non-standard. Of those, `epsilon-systems`
compelled disclosure ended at our standard (the opening lacked the notice
proviso), the $50,000 liability caps of `epsilon-systems` and
`zeta-diagnostics` were changed, and `theta-logistics`' cap was struck outright:
it has `signed_text` null, an `opening_text`, and **no** `refused_asks`
entry, because without a template clause for limitation of liability the
engine cannot say whose language the cap was. It is the third deal behind the
"3 of 6" in the Floor rationale, and `n_deals` for the clause goes from 2 to
3. The other three are exclusions in `theta-logistics` and `zeta-diagnostics`
(the signed copy added an independent-development exception) and the survival
period in `theta-logistics` (five years, signed at three); all three are
clauses of the counterparty's own form (below). Every other record has an
`opened_with` and a null `opening_text`.

**What the counterparty-paper deals contribute.** `theta-logistics` and
`zeta-diagnostics` use their own headings ("Exceptions", "Protection",
"Required Disclosure", "Venue", ...), which resemble no taxonomy label closely
enough for the heading fast path. A headed clause with body text is never
dropped for that: it goes to the classification judge with no hint, and the
canned verdicts classify every such clause in both deals (definition,
exclusions, use, care, disclosure to personnel, compelled disclosure,
survival, return, no license, equitable relief, no commitment, venue, entire
agreement, and the opening recital). Our own form's "Trade Secrets", "No
Residual Rights" and "Data Protection" headings and beta's two "Non-Solicitation"
drafts reach the judge the same way, so trade-secret carve-out, data protection
and non-solicitation are evidenced clause types here rather than
`uncovered_clause_types`, and the counterparty's refused residuals ask is
measured against our no-residuals clause. `playbook mine` prints the coverage
by basis: in this judged derivation every clause is classified.

Without a judge (the bare stub-judge run below), these clauses fall to L3's
keyless content-similarity fallback (`content_similarity`, issue #235, see
`clause_classifier`): it compares each clause with our standard form's own text
per clause type and assigns it only when the best match scores at least 0.25
AND at least twice the runner-up, at a confidence below 0.70, never a verified
verdict. Seven clauses in each counterparty deal clear that bar (exclusions,
standard of care, compelled disclosure, survival, injunctive relief, venue and
entire agreement); the weak cases and the near-ties stay unclassified.

**It is reproducible from the committed inputs above, with no
`ANTHROPIC_API_KEY`:**

```sh
OUT=/tmp/nda-derive
mkdir -p "$OUT"
playbook lint-corpus examples/nda/corpus --config examples/nda/config.smoke.yaml
playbook judge-apply "$OUT" --verdicts examples/nda/canned-verdicts.jsonl
playbook mine        examples/nda/corpus --config examples/nda/config.smoke.yaml --out "$OUT"
playbook project      "$OUT" --config examples/nda/config.smoke.yaml
playbook posture interview "$OUT" --answers-file examples/nda/posture-answers.json --signed-by "Legal Owner"
playbook floor sign   "$OUT" \
  --statement "Limitation of liability, if present, must not apply to a breach of the confidentiality obligations in this Agreement." \
  --id limitation-of-liability-confidentiality-carveout \
  --rationale "A \$50,000 liability cap appeared in 3 of 6 deals (epsilon-systems, theta-logistics, zeta-diagnostics) -- introduced by the counterparty in theta-logistics and zeta-diagnostics (both counterparty-paper) and carried into our own epsilon-systems draft; our taxonomy flags limitation-of-liability as normally absent from a mutual NDA because capping breach-of-confidence damages guts the agreement's only real remedy." \
  --clause limitation_of_liability \
  --signed-by "Legal Owner" \
  --config examples/nda/config.smoke.yaml
playbook validate     "$OUT/playbook.opf.json"
```

`tests/test_nda_derive_reproducible.py` replays this sequence in CI -- plus
one step this block omits, an intermediate `playbook judge` call that
asserts the canned verdicts drained the judge queue to `(0 pending items)`
before `project` runs -- and diffs the result against the committed
`playbook.opf.json` (modulo the wall-clock `generated_at` timestamps) -- if
the two ever drift, that test fails until `playbook.opf.json` is
regenerated from a fresh run of these commands.
`tests/test_examples_validate.py` additionally checks the
committed file validates, carries no real branding, and actually
demonstrates populated Posture/Floor rather than the empty-section state a
freshly-mined, not-yet-interviewed playbook would have.

## Two other ways to run the pipeline

The judged reproduction above is the reference path. Two variants exist
alongside it:

With `config.yaml` (agent segmentation, matches `docs/PLAN-FIRST.md`'s
judged path) via the packaged skill or `playbook segment` /
`playbook segment-apply` / `playbook mine` / `playbook judge` /
`playbook project` -- see the main [README](../../README.md) and
[docs/QUICK-COMPILE.md](../../docs/QUICK-COMPILE.md). (`playbook.opf.json`
above was produced with deterministic segmentation, not this path -- see
"Why `config.smoke.yaml` exists" below for why that's the right choice for a
committed, CI-reproducible fixture.)

For a quick, fully headless, no-LLM run with no verdict store at all (stub
judges, deterministic segmentation, structurally valid but semantically
blank -- see the banner at the top of `docs/QUICK-COMPILE.md`), use
`config.smoke.yaml` with no `judge-apply` step:

```sh
playbook lint-corpus examples/nda/corpus --config examples/nda/config.smoke.yaml
playbook mine        examples/nda/corpus --config examples/nda/config.smoke.yaml --out /tmp/nda-out
playbook project      /tmp/nda-out        --config examples/nda/config.smoke.yaml
playbook validate     /tmp/nda-out/playbook.opf.json
```

### Why `config.smoke.yaml` exists

`config.yaml` sets `segmentation.agent: true` -- a store-backed agent loop
(the same one `playbook segment`/`segment-apply` drive) that queues
unsegmented documents for a human/LLM pass and cannot complete headlessly.
`config.smoke.yaml` is otherwise identical but omits `segmentation:`
entirely, so segmentation falls back to its deterministic default (no LLM,
no `ANTHROPIC_API_KEY` read) -- which is also exactly why it's the config
used to derive the committed `playbook.opf.json` above: a CI-reproducible
fixture can't depend on a headless-incompatible agent loop, and template
mode's deterministic classifier already resolves the great majority of
clauses on its own (`canned-verdicts.jsonl` covers only what's left:
classification/provenance/scope items the deterministic pass can't call on
its own -- deviation needs no verdicts at all: it is the deterministic
standard check described above).

The bare stub-judge run above is what `tests/test_nda_smoke.py`
(`@pytest.mark.smoke`, also runnable via `make smoke-nda`) exercises:
`lint-corpus` -> `mine` -> `project` -> `validate`, hermetic, asserting a
non-zero `template standards: N clause(s) classified` count and an
evidence-only playbook (empty `posture`/`floor` -- the smoke run never
fabricates negotiation intent or hard lines, and never loads
`canned-verdicts.jsonl`). `tests/test_nda_derive_reproducible.py` is the
companion test for the genuinely-judged path: it loads
`canned-verdicts.jsonl`, runs the Posture interview and `floor sign`, and
diffs the result against the committed `playbook.opf.json`.

## Verified absence (issue #251)

`evidence.absence` records, for every signed deal and clause type with no signed
text, whether the clause is verified absent from the signed copy (no passage of it
resembles the clause) or possibly present (`digest.clauses[]`
`n_signed_without_verified` / `n_signed_without_possible`). Of the 22 such pairs
here, 11 are verified absent (non-solicitation from all six signed copies,
limitation of liability from three of our-paper deals and export control from the
two counterparty-paper deals) and 11 possibly present: clauses our form carries
that a counterparty-paper deal does not (confidentiality of the discussions, breach
notice, data protection, residuals, trade secrets), where the counterparty's form
has a neighbouring clause the guard will not rule out, plus one limitation of
liability. A missed classification is never read as an absence. The canned
verdicts answer the 11 `absence_check` items (all sampled absences, since there
are 40 or fewer) with `absent: true`.
