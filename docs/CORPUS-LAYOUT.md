# Corpus layout — how to organize your files

The engine reads a **corpus directory**: one folder per agreement, with every version of that agreement inside it. You do not need to label which version is which, or which one was signed — the engine infers order and detects the signed copy. You just need to put all versions of one agreement in one folder.

The layout below is a **fast path**, not a requirement — **any arrangement is supported**. If your export looks different (loose files with no per-agreement folders, an email-export tree, ad-hoc naming), you don't need to restructure anything by hand: run `playbook stage --plan-only` and the `playbook-from-corpus` skill will assemble the story from the file contents and ask you only what it cannot infer (see the skill's "Assemble the corpus story" stage).

## Minimum layout

```
corpus/
├── university-of-example/
│   ├── draft-we-sent.docx
│   ├── their-redline.docx
│   ├── our-counter.docx
│   └── fully-executed.pdf
├── another-school/
│   ├── v1.docx
│   └── signed.pdf
└── ...
```

Rules:
- **One folder per agreement.** All versions of the same negotiation go together. Different agreements go in different folders.
- **Any common format works** — `.docx`, `.pdf`, `.rtf`. Mixed formats in one folder are fine (drafts as Word, signed copy as PDF is typical).
- **Filenames don't matter.** Name them anything. The engine does not trust filenames to decide order, status, or scope. (`playbook stage` reads dates and version numbers in names only to *seed* the order; see [Order seeded by `playbook stage`](#order-seeded-by-playbook-stage).)
- **Include the signed copy if you have one.** It is the strongest signal (what actually became binding). A folder with no signed copy still works; it's treated as an in-progress trail.
- **Throw in everything, even off-topic documents — via the judge workflow.** Every document always gets a scope decision logged to `scope.json` with a rationale; a document is never silently dropped. But substantive out-of-scope detection (e.g. flagging a stray data-sharing agreement as not this agreement type) requires a real scope judge: run `playbook judge` (queues an unreviewed document's scope for a verdict rather than assuming one) and `playbook judge-apply` before `playbook mine`/`project` — see `playbook judge --help`. Without that workflow, `mine`'s built-in scope check (without a verdict store) is a stub that accepts every non-trivial document as in-scope at confidence 0.5 rather than excluding anything — pre-clean off-topic documents yourself if you're not running the judge workflow.

## Optional: hints

If you happen to know metadata, you can drop a `hints.yaml` in a document folder. Everything in it is optional, but the three fields behave differently:

```yaml
signed_version: fully-executed.pdf   # if you know which is signed
order: [draft-we-sent.docx, their-redline.docx, our-counter.docx, fully-executed.pdf]
provenance: our_paper                # or counterparty_paper
```

- `signed_version` and `provenance` are **hard overrides** — if set, they replace whatever the engine detected outright (confidence 1.0, `basis: hint`), even if the engine's own heuristic was confident and disagreed.
- `order` only **seeds** the version-ordering inference — it is used to help resolve ties, but never overrides strong content evidence when the two conflict.

An unrecognized filename in `signed_version` or `order` (one that doesn't match a discovered version) produces a warning and is ignored rather than silently accepted.

### Order seeded by `playbook stage`

For a folder-per-agreement export (`<agreement>/<files>`, or a CLM export with a `Versions/` subfolder), `playbook stage` writes each agreement's `hints.yaml` for you. The files are numbered `01__`, `02__`, ... in the `order` it seeds, which it works out from what the file system offers:

1. **The signed copy goes last.** A file whose name says it is signed or executed (as a whole word, and not "unsigned", "draft", "to be signed" and the like) is always placed after every other file and named as `signed_version`. A CLM export's top-level `EXECUTED_*.pdf` is placed after everything in `Versions/`.
2. **A date in the file name**, with a year: `3-14-24`, `10.16.26`, `2026-10-16`, `20261016`, `14 March 2024`, `Mar 14, 2024`. Numeric dates are read month first unless that is impossible (`14-3-24` is 14 March). A month and day with no year (`4-20`) is ignored as too ambiguous. If a name has several dates, the latest counts.
3. **A version number in the file name**: `v2`, `R3`, `rev 4`, `version 5`, `draft-2`, `round 3`. If a name has several, the last counts.
4. **The file's modification time**, to the whole second.
5. **The name itself**, sorted naturally (`draft-2` before `draft-10`).

Names in one folder rarely all carry the same signal, so two files are compared on the first of 2–5 that both of them have and that differs between them, and each file is ranked by how many others it comes before. The result is the same whichever order the directory lists the files in.

This is only a seed: the content-based ordering still decides, and a manifest export (`manifest.jsonl`) uses the CLM's own version numbers instead. Copying an export with a tool that resets modification times (plain `cp` without `-p`, some zip tools) loses signal 4, so prefer the CLM's own download, or check the staged `order` before mining.

## Config: defining the agreement type

One config file per playbook tells the engine what type it's compiling and where your template is (if you have one):

```yaml
agreement_type:
  id: educational-affiliation
  name: "Educational Affiliation Agreement"
baseline:
  template: ./template/internship-template.rtf   # your standard paper, or null
  prior_templates:                               # optional — every OLDER version of that form
    - path: ./template/internship-2019.rtf       #   relative to this file; must exist
      label: "2019 form"                         #   required, unique
      in_use_from: 2019                          #   optional: ISO date, YYYY-MM, or a year
      in_use_until: 2021-06                      #   optional; may not precede in_use_from
taxonomy: ./spec/taxonomy/affiliation-agreement.yaml
provenance:
  our_party_aliases: ["FixtureCorp", "FixtureCorp Holdings, LLC"]
perspective:                       # optional — whose "us" this playbook is
  party: "FixtureCorp"                    # reviewed as; an open-standard OPF
  counterparty_type: "Educational Institution"   # instance must say who "us" is
```

**Older versions of your form.** Setup asks for every older version of your standard form you can find, with rough in-use dates, because it lets the playbook recognise your own former wording in past deals. Listing none is fine (the engine then reconstructs them from the corpus), and `lint-corpus` only warns, never fails, when a corpus of 10 or more deals has none listed. `playbook stage --prior-template FILE` (repeatable, or files named `prior-template*` at the corpus root) copies each one beside the current template and writes the `prior_templates` entries; add the dates by hand. `mine` segments and classifies each one exactly like the current template, so a deal whose first draft is a former form's clause is recorded as opened on OUR wording (`opened_with: prior_standard`, with the form's label), never as a counterparty change, and `project` gives each clause a standard history in the digest (in-use dates, how the old clause compares with today's, how many deals opened on it and kept it). For a corpus staged through a plan, pass `--prior-template` on the `--from-plan` run (`--plan-only` refuses it); `prior-template*` files at the root are left out of the plan's deals.

If you don't have a canonical template, set `baseline.template: null` — the engine will build an *emergent* playbook from your signed deals (weaker, but still useful).

If you omit `perspective` entirely, `party` defaults from `provenance.our_party_aliases[0]`; `counterparty_type` has no default (never fabricated). Both fields must be set for the playbook to actually carry a `perspective` block.

## What you get back

A single `playbook.opf.json` (plus human-readable intermediates in `out/`). It validates against the [Open Playbook Format](OPF-SPEC.md) and can be read by any OPF-aware review engine.
