# playbook-engine

**Your negotiation history is an asset. This compiles it.**

Every legal team already knows what it will accept — the knowledge just
lives in the one place nobody can query: years of redlines, tracked
changes, and signed PDFs. `playbook-engine` reads a folder of negotiated
agreements (the signed copy plus the drafts exchanged along the way) and
compiles a machine-readable **negotiation playbook**: for each clause,
your standard position, the variants you've accepted, what you've conceded
under pressure, what you've refused — and *how each negotiation actually
moved, round by round* — with **every statement cited to the exact
document, version, and span that proves it**.

The output is the **[Open Playbook Format (OPF)](docs/OPF-SPEC.md)** — an
open, versioned, JSON-Schema-validated standard. Any tool that reads OPF
can use your playbook; you are never locked into this engine, or any
other engine.

```text
corpus of agreements  ──►  playbook-engine  ──►  playbook.opf.json
(DOCX / PDF / RTF,         (deterministic         every claim cited,
 signed + drafts)           + LLM judgment)        schema-validated
```

## Try it in a few minutes — no API key

The quickstart runs the full pipeline over a committed synthetic corpus
with canned judgments, from fresh clone to a validating playbook
(Python 3.11+):

```sh
git clone https://github.com/contract-opf/playbook-engine.git
cd playbook-engine
python3 -m venv .venv
source .venv/bin/activate
make install
playbook lint-corpus examples/judge-fixture/corpus --config examples/judge-fixture/config.yaml
mkdir -p out/quickstart-demo
playbook judge-apply out/quickstart-demo --verdicts examples/judge-fixture/canned-verdicts.jsonl
playbook mine examples/judge-fixture/corpus --config examples/judge-fixture/config.yaml --out out/quickstart-demo
playbook project out/quickstart-demo --config examples/judge-fixture/config.yaml
playbook posture interview out/quickstart-demo --answers-file examples/judge-fixture/posture-answers.json --signed-by "Your Name"
playbook validate out/quickstart-demo/playbook.opf.json
playbook view bundle out/quickstart-demo
```

The payoff is that last command: it writes `out/quickstart-demo/index.html`,
the one human-readable artifact — a single tabbed page (Start here, Playbook,
Evidence, an optional Review, Posture & Floor) carrying the hard lines and
posture the interview step above authored, the install steps for
[Contract Toaster](#use-your-playbook), and its
canonical OPF JSON and digest embedded verbatim. Open it in a browser; reviewing
or editing anything in it is optional, and edits save to `overrides.json`
(`playbook apply-overrides` folds them in). The consuming review application
reads `playbook.opf.json` itself.
[examples/README.md](examples/README.md) walks through every step's
expected output, plus the Docker variant.

A second worked agreement type — proving the engine isn't hardcoded to one
contract type — lives at [`examples/nda/`](examples/nda/): a synthetic
six-deal Mutual NDA corpus compiled into a full playbook with populated
Posture and Floor at [`examples/nda/playbook.opf.json`](examples/nda/playbook.opf.json),
reproducible with no `ANTHROPIC_API_KEY` from the committed corpus + canned
judge verdicts (see [examples/nda/README.md](examples/nda/README.md#the-worked-playbook)
for the exact commands). A faster, bare-bones structural check of the same
corpus is available via `make smoke-nda`.

## Derive a playbook from your own agreements

The easiest path is [Claude Code](https://claude.com/claude-code) with the
packaged [`playbook-from-corpus`](.claude/skills/playbook-from-corpus/SKILL.md)
skill, which ships in this repository (clone it; `pip install` alone does not
include the skill). From the clone:

```sh
claude "$(cat docs/prompts/create-playbook.md)"
```

**What goes in.** Four things, asked as a few multiple-choice questions:

1. **A folder of negotiated agreements** of one type: per deal, the signed
   copy plus the drafts and redlines exchanged along the way (DOCX, PDF,
   RTF). See [docs/CORPUS-LAYOUT.md](docs/CORPUS-LAYOUT.md), including what
   to do if your files are not organized per deal.
2. **Your standard form**, if you have one (optional; without one the
   standard is built from your negotiated history).
3. **The agreement type** (a display name such as "Mutual NDA").
4. **Which party is "us"**: the skill reads the recitals and offers the
   names it found.

Claude then drives the pipeline largely unattended, acting as the judge
for the calls that need judgment. Known counterparty names become
`Counterparty-N` aliases as files are read in. On a Claude plan, many
teams need no API billing at all ([docs/PLAN-FIRST.md](docs/PLAN-FIRST.md)).

**What comes out**, in a gitignored output folder:

- `playbook.opf.json`: the playbook, schema-validated, every statement cited;
- `index.html`: one tabbed page that opens in your browser, with the
  playbook, the evidence, the Posture and Floor, and an optional review of
  the model's calls (edits save to `overrides.json`; reviewing is optional);
- `precedent.jsonl`: one precedent record per line, for search or a vector
  store;
- the install steps for [Contract Toaster](#use-your-playbook).

The full adopter's path, with the manual commands behind each step, is
**[docs/ADOPTING.md](docs/ADOPTING.md)**. Not sure how much authoring to
do? Its [control ladder](docs/ADOPTING.md#how-much-control-do-you-want)
lays out the rungs from zero effort to signed hard lines, each with an
honest cost.

Want to see this run at real scale, not a six-deal fixture? A genuine,
corpus-derived playbook — 44 real negotiated agreements (161 document
versions), 31 clause types, 883 cited precedent records and 150 refused
counterparty asks, compiled by engine 2.0.0 — is published
counterparty-anonymous (the publishing party named deliberately; every
counterparty pseudonymized as `Counterparty-N`; dates coarsened to
months) at [contract-opf/playbooks](https://github.com/contract-opf/playbooks),
rendered at <https://contract-opf.github.io/playbooks/>. It is
evidence-only (no Posture or Floor): it shows what the derivation produces
from a real corpus, not the full control ladder.

## What a playbook knows

An OPF playbook (specification 2.0; documents carry `opf_version` "0.6",
the one shape the engine reads and writes) is **one document with three
sections**, each with a different runtime binding — this is the design
that makes it safe to point a stochastic model at high-stakes legal work:

| Section | What it carries | Binding at review time |
|---|---|---|
| **Evidence** | What the corpus shows, one verdict-free precedent record per (deal, clause): what each deal signed, whether that is our standard language, whether the clause moved, and the asks refused before signing — all cited | **Advisory** — the model reasons over it |
| **Posture** | Negotiation intent as prose, drafted from a short interview: risk appetite, what's sacred, what's flexible | **Soft** — shapes judgment, never a gate |
| **Floor** | The hard lines, as judge-checkable invariants ("never accept uncapped liability") | **Hard** — a violation forces the outcome; the model cannot override it |

The knowledge is *descriptive, not prescriptive*: the format tells a
reviewer what your history shows and what you intend — it never freezes a
per-clause script. That's deliberate. Modern models reason well from
evidence; what they need is your evidence, your intent, and your
non-negotiables, cleanly separated.

Some things adopters tend to care about, built in from the start:

- **Citations resolve.** Every cited document version carries a sha256
  content address (`corpus.documents[].version_files`); `playbook
  resolve-citation` verifies a citation against your own corpus copy
  byte-for-byte. A playbook's `corpus.snapshot.manifest_hash` names the
  exact corpus state it was compiled from.
- **Negotiation dynamics, not just outcomes.** For each deal and clause:
  how many rounds the clause changed in and whether it moved at all, the
  text it opened with, and the counterparty asks refused before signing —
  so a reviewer can tell deal-breakers from trading chips.
- **Confidentiality is architectural, not aspirational.** Known
  counterparty names are pseudonymized at ingest (*born-safe*), but
  `known_entities` matching is best-effort (whole-word, contiguous-sequence)
  — a misconfigured or incomplete list can still leave real names in a
  stored artifact, so this is not a guarantee of pseudonymization on its
  own: run the skill's mandatory residue check before sharing a compiled
  playbook, and treat anything leaving the org as needing its own review —
  the engine has no command that anonymizes a playbook for public release.
  A few raw-source
  working files under `$OUT` (the judge queues — content a human reviews
  and answers *before* the pseudonymization pass ever runs) are not
  pseudonymized and must be handled as sensitive — see
  [ADOPTING.md](docs/ADOPTING.md) and [SECURITY.md](SECURITY.md).
- **Extensible without forking.** The schema reserves an `x_*` vendor
  namespace at the sanctioned levels; extensions travel with the document
  and participate in its content hash.
- **Content-addressed identity.** Canonical serialization, whole-document
  `content_hash`, per-section digests — lineage is reconstructible, and the
  Posture and Floor a person authored survive recompiles verbatim.

## How the compiler works

**Deterministic where possible, LLM only for judgment.** Extraction,
segmentation, version ordering, diffing, and assembly are reproducible
code paths; the LLM is reserved for semantic calls (what kind of clause is
this, which side drafted it). Runs are cheap,
repeatable, and cache-aware — recompiling after adding one deal re-judges
only what changed.

```text
L1  ingest + segment      DOCX/PDF/RTF → normalized clause trees (+ tracked-changes side-channel)
L2  order versions        edit-distance chain anchored on the detected signed copy
L3  classify              clause → taxonomy entry (deterministic fast path, judge on the ambiguous band)
L4  diff + attribute      per-round diffs, reversals, who-proposed-what → cited observations
L5  compile + assemble    clause types + template our_standard, per-deal precedent,
                          distinct-deal counts → OPF 0.6 playbook.opf.json + digest 5
```

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) covers each layer;
[docs/PLAN-FIRST.md](docs/PLAN-FIRST.md) explains which stages need an
`ANTHROPIC_API_KEY` and which run on a Claude plan through the
[skill path above](#derive-a-playbook-from-your-own-agreements).

Don't have a taxonomy? Ship with the type-neutral
[`builtin:cuad-base`](spec/taxonomy/cuad-base.yaml) (the genuine CUAD v1
41 categories, CC-BY-4.0-attributed), the general-commercial supplement,
or induce one from your own corpus with `playbook induce-taxonomy`.

## Use your playbook

A playbook is meant to be read by a review tool, not only by people.

- **[Contract Toaster](https://github.com/contract-opf/contract-toaster)**
  is the open-source (Apache-2.0) AI contract reviewer built alongside this
  engine. It reads any OPF 0.6 playbook, whatever the agreement type, and
  reviews an incoming agreement against it: the Evidence informs the
  model, the Posture steers it, and a Floor violation forces the outcome.
  The result is either an accept or a tracked-changes redline with a
  footnoted reason for each change. There is no public hosted instance; you
  run it yourself (its README has a Docker Compose quickstart). To install
  a playbook, sign in as an administrator, open the **Playbooks** tab,
  upload `playbook.opf.json` (not `index.html`), and choose **Approve &
  activate**. `playbook install-steps --file <path>` prints the exact steps
  for your file.
- **Any other tool** can consume `playbook.opf.json` directly: it is
  stable, schema-validated JSON with content-addressed citations. The
  [bundle boundary](docs/OPF-BUNDLE-BOUNDARY.md) says what a review engine
  owns and what the playbook owns.
- **Query the precedent** without loading the whole document:
  `playbook precedent playbook.opf.json --clause governing_law`, or the
  `precedent.jsonl` sidecar ([ADOPTING.md](docs/ADOPTING.md#querying-precedent)).
- **Recompile after each new deal.** A playbook is not a trained model;
  updating it is re-running the compiler. Caches keep it cheap, and the
  Posture and Floor you wrote carry over verbatim.

## Share the format, keep your positions

OPF is open so that teams can learn from each other: tools, review
prompts, taxonomies and lessons about what works with AI in negotiation
carry over to every playbook in the format. None of that requires anyone
to publish their playbook.

- **Private by default.** Your playbook is generated in your own
  environment from your own files, and nothing is published unless you
  choose to. Treat a compiled playbook as confidential: beyond counterparty
  names, it shows *your* strategy (what you concede, what you refuse, your
  hard lines).
- **Pseudonymization is best-effort.** Configured counterparty names become
  `Counterparty-N` aliases at ingest, but a name you did not configure can
  survive. The engine has no command that anonymizes a playbook for public
  release; the skill's residue check is a first pass, and anything that
  leaves your organization needs its own review ([SECURITY.md](SECURITY.md)).
- **Sharing is opt-in.** One real, de-identified playbook is published as
  an example at [contract-opf/playbooks](https://github.com/contract-opf/playbooks),
  with its [publication policy](https://github.com/contract-opf/playbooks/blob/main/PLAYBOOK-POLICY.md). If you want to share one, or to compare
  notes on the format, open an issue or a
  [spec question](.github/ISSUE_TEMPLATE/spec-question.yml).
- **Where this could go.** Shared playbooks for common agreement types
  could let a small team start from the community's experience instead of
  from zero, and a review tool that holds both parties' playbooks for the
  same agreement could find where a deal can close faster. Neither exists
  today; the open format is the prerequisite for both.

## Installation

Three ways to get the `playbook` command:

```sh
# From PyPI (Python 3.11+; local extraction stack, no OCR)
pip install playbook-engine
playbook doctor

# Prebuilt Docker image (docling + OCR); tags carry the leading "v"
docker pull ghcr.io/contract-opf/playbook-engine:v2.1.0
docker run --rm -i -v "$CORPUS":/work/corpus:ro -v "$OUT":/work/out \
  -e ANTHROPIC_API_KEY ghcr.io/contract-opf/playbook-engine:v2.1.0 lint-corpus /work/corpus

# From a clone (needed for the Claude Code skill, the examples and development)
git clone https://github.com/contract-opf/playbook-engine.git && cd playbook-engine
```

The PyPI package is the engine and its CLI only; the `playbook-from-corpus`
skill, the worked examples and the `make` targets below come with a clone.
From a clone there are two supported runtimes — pick Docker unless you're
developing:

| Path | Extraction stack | When |
|---|---|---|
| **Docker** (recommended) | `docling` structure-preserving conversion + OCR for scans | Any real corpus |
| **Local venv** | Legacy per-format adapters (`pdfplumber`, `python-docx`, `pandoc`) — no OCR | Development, tests, born-digital corpora |

```sh
# Docker — build and run through make, so the image is stamped with the engine
# version it contains and checked against this checkout before each run
make docker-build
make docker-run CORPUS="$CORPUS" OUT="$OUT" ARGS="lint-corpus /work/corpus"

# Local venv (Python 3.11+; needs pandoc for the RTF path)
brew install pandoc   # macOS — Debian/Ubuntu: apt-get install -y pandoc
python3 -m venv .venv && source .venv/bin/activate && make install
playbook lint-corpus ./corpus --config ./corpus/playbook.config.yaml
```

`.venv/` is disposable and machine-local — it hard-codes absolute paths, so it
never survives a move between machines. Rebuild it any time with the two
commands above; `make all` verifies the result.

`make docker-build` / `make docker-run` wrap the Docker path; the
extraction stack is a property of how you installed, not a flag. They expand to
the plain forms below — but the `make` targets are what stamp the image and
compare it to your checkout, so a raw `docker build` / `docker run` gives up
the staleness check:

```sh
docker build -t playbook-engine .        # unstamped — make docker-run will reject it
docker run --rm -i -v "$CORPUS":/work/corpus:ro -v "$OUT":/work/out \
  -e ANTHROPIC_API_KEY playbook-engine lint-corpus /work/corpus
```

### Confirming the environment

`playbook doctor` reports what the machine actually provides — engine version,
whether you are inside the project's image and which commit it was built from,
and every external tool the pipeline can shell out to, with what each missing
one costs you. It needs no corpus and no config, so it can be the first thing
you run:

```sh
playbook doctor          # or: make docker-run ARGS="doctor"
playbook doctor --strict # non-zero if anything is missing — for setup scripts and CI
```

Two guards run without being asked:

- **`make docker-run` refuses a stale image.** It compares the image's stamped
  engine version against the source checkout and stops if they differ, because
  a stale image otherwise produces a derivation missing exactly the fixes the
  run was performed to apply — and it looks like a success. Rebuild with
  `make docker-build`, or set `ALLOW_STALE_IMAGE=1` to run the old image on
  purpose.
- **`playbook mine`, `playbook segment`, and `playbook judge` run the
  `lint-corpus` checks first** and refuse to start if any fail, so an ad-hoc
  invocation cannot skip the preflight. `--skip-preflight` opts out.

## Repository layout

| Path | What's there |
|---|---|
| [`docs/OPF-SPEC.md`](docs/OPF-SPEC.md) | The Open Playbook Format specification, 2.0 (the keystone) |
| [`docs/ADOPTING.md`](docs/ADOPTING.md) | The adopter's path: quickstart → your corpus → posture and floor → using the playbook |
| [`docs/prompts/create-playbook.md`](docs/prompts/create-playbook.md) | The launch prompt for the Claude Code skill path (`claude "$(cat …)"`) |
| [`docs/PLAN-FIRST.md`](docs/PLAN-FIRST.md) | Running on a Claude plan vs an API key, stage by stage |
| [`docs/CORPUS-LAYOUT.md`](docs/CORPUS-LAYOUT.md) | How to organize your input directory (and what to do if you can't) |
| [`docs/QUICK-COMPILE.md`](docs/QUICK-COMPILE.md) | The no-LLM stub smoke run (`playbook mine` → `playbook project`) |
| [`docs/REAL-CORPUS-DERIVATION.md`](docs/REAL-CORPUS-DERIVATION.md) | Plan/execute discipline for a real (confidential) corpus run |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | The compiler pipeline, layer by layer |
| [`docs/OPF-BUNDLE-BOUNDARY.md`](docs/OPF-BUNDLE-BOUNDARY.md) | What OPF owns vs what a downstream review engine owns |
| [`docs/OPF-SPEC-v0.1.md`](docs/OPF-SPEC-v0.1.md) | The superseded v0.1 spec, retained for history |
| [`spec/`](spec/) | The JSON Schema — `playbook.schema-0.6.json`, the one format the engine reads and writes — and shipped taxonomies |
| [`examples/`](examples/) | The reference playbook (a Mutual NDA) at [`examples/nda/`](examples/nda/), validator fixtures, and the quickstart corpus |

## Status

**Engine 2.1.0; OPF specification 2.0 (stable); documents carry
`opf_version` "0.6" with a `digest_version` "5" digest.** The two version
numbers are separate on purpose: the specification and the engine share a
major version, while `opf_version` names the exact document shape, which is
frozen once published (spec §11). Consumers key on `opf_version` and
`digest_version`, never on the engine's version.

The engine reads and writes exactly one shape, 0.6: a verdict-free
precedent record per deal and clause, with what each clause opened with,
when each deal was signed, verified absences, and our former standard
forms. Earlier shapes (0.1–0.5) are retired and rejected as unsupported;
git history and [contract-opf/opf](https://github.com/contract-opf/opf)
keep them. The full pipeline is exercised end to end in CI (about 3,300
tests, all offline). Real-world derivation runs on a private
educational-affiliation corpus (its de-identified evidence is the
[public example](https://contract-opf.github.io/playbooks/)); a synthetic
showcase corpus ships at [`examples/nda/`](examples/nda/). Release notes are
in [CHANGELOG.md](CHANGELOG.md).

## Contributing

Start with [CONTRIBUTING.md](CONTRIBUTING.md) (dev setup is `make install`,
the bar is `make all`). Spec changes carry a higher bar than code changes —
the format is an interface others build on. Security and confidential-
material reporting: [SECURITY.md](SECURITY.md).

## License

Code: Apache-2.0. The OPF specification text: CC-BY-4.0, so the standard
can be freely adopted and adapted. Taxonomy data derives from
[CUAD](https://www.atticusprojectai.org/cuad) (The Atticus Project),
CC-BY-4.0. [NOTICE](NOTICE) lists which files each licence covers and the
required attributions.
