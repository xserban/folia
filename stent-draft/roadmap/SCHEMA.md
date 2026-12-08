# Roadmap schema (prototype v0.2)

The files in this folder are the source of truth. `schema.yaml` is the machine-readable summary, `tools/rmlib.py` enforces every rule below, and `tools/validate.py --selftest` checks that the two agree. All files are YAML in a plain subset (block mappings and lists, quoted strings, `|` blocks for multi-line text), so that the built-in reader and PyYAML read them the same way.

## Files

| File | Holds |
|---|---|
| `tracks.yaml` | the tracks: kinds of work that run side by side (`id`, `title`, `summary`) |
| `phases.yaml` | the phases in order, each with a time box and a gate |
| `actors.yaml` | who may appear in owner, history, protocol, run records, and gate decisions |
| `cards/C-NNN.yaml` | one card or group per file; the file name equals the id |
| `runs/R-NNN.yaml` | one run record per file; append-only |
| `roadmap.yaml` | tool settings: where the lectures and dossiers are, whether evidence links are resolved or checked for form only (`evidence_check`), board options (title, output, `robots`), and the public export folder (`public`) |

## Tracks

Seven tracks, adapted from the work packages of the internal roadmap: `sources` (corpus checks and tracing), `data`, `geometry` (stent geometry and deployment), `baselines` (environment, verification gates, reproductions, and cheap baselines), `models` (learned models on stented geometry), `evaluation`, and `coupling` (multi-level models and end-to-end uncertainty). `sources` was added to the six first proposed because literature tracing is a separate kind of unattended work in the PI's decisions.

## Phases and gates

```yaml
- id: P1
  title: Public-data baselines
  timebox: {months: 1 to 10, start: null, end: null}
  gate:
    text: "What must be true to leave the phase."
    status: open            # open | passed
    decided_by: null        # a human actor, set when passed
    decided_on: null        # YYYY-MM-DD
    requires: [C-009, C-011, C-013, C-014]   # optional subset; empty means every card of the phase that is not dropped
    history: []             # append-only gate decisions: date, actor, from_status, to_status, note
```

A gate is passed only by a human (`tools/log.py gate P1 --actor human:pi --note "..."`), and only when every required card is done. Phases are P0 set-up and source checks, P1 public-data baselines, P2 stented-geometry models, and P3 multi-level models. All gates are open.

`requires` lets a gate name only a subset of its phase's cards, so that a slow card does not hold the phase. It lists card ids, and a group id stands for every card of that group. Empty or absent means every card of the phase that is not dropped (the default, used by every live gate today). A listed card that is dropped is not counted (warning `W-GATE-REQUIRES`). An id that does not exist is an error (`E-GATE`). The validator, `log.py gate`, and the board all use the same list, and `check_pr.py` reports a change to it as a decision for the human reviewer. The worked example's `examples/phases.yaml` names the group `C-900` for gate P0, and the broken fixture names an unknown id for gate P1.

## Cards

| Field | Required | Meaning |
|---|---|---|
| `id` | yes | `C-NNN`, three digits |
| `title` | yes | short, plain |
| `summary` | yes | one or two sentences, safe to show anywhere (the only text shown for a private card) |
| `parent` | no | the group this card belongs to |
| `track`, `phase` | on cards | must exist in `tracks.yaml` and `phases.yaml` |
| `status` | on cards | `proposed`, `ready`, `running`, `needs-review`, `done`, `blocked`, `dropped` |
| `autonomy` | on cards | `unattended` (an agent may start it) or `check-in` (a human starts it) |
| `owner` | on cards | `human:<role>`, `agent:<role>`, or `unassigned` |
| `depends_on` | no | card or group ids; a group stands for all its cards |
| `question` | on cards | one sentence |
| `protocol` | before running | `success`, `tolerance`, `fixed_on`, `fixed_by`: what counts as success, fixed before the run |
| `evidence` | no | links (below) |
| `outputs` | no | paths of reports or run records, relative to the project |
| `private_data` | no | reserved for later use, no card uses it now: `true` reduces the card on the board to id, title, status, summary, and placement |
| `notes` | no | free text |
| `history` | on cards | append-only entries: `date`, `actor`, `from_status`, `to_status`, `note`; `protocol_sha` when it sets running; `accepts` (run ids) when it sets done |
| `example` | fixtures only | marks a worked-example or broken fixture; not allowed in `cards/` |

A history entry with the same `from_status` and `to_status` is a note (for example, "protocol fixed").

### Groups

A card with children (cards whose `parent` names it) is a group, the equivalent of a work package or epic. `group: true` declares one before its first child exists. Groups have `id`, `title`, `summary`, and optionally `parent`, `depends_on`, `track`, `phase`, and `private_data`. They must not carry `status`, `autonomy`, `protocol`, or `history`: their status and progress are derived from their cards.

- progress: done cards over cards that are not dropped (all levels below the group)
- status: `done` if every live card is done; `running` if any is running, in review, or done; else `blocked` if any is blocked; else `ready` if any is ready; else `proposed` (`dropped` if all are dropped)
- nesting: one level (group, subgroup, card)
- a card inherits the `depends_on` of its groups

## Run records

```yaml
id: R-001
card: C-010
date: 2027-02-03
actor: agent:reproducer
environment: {description: ..., container: image@sha256:..., hardware: ...}
code: {ref: repository and commit, hash: ...}
data: {ref: dataset id (not an absolute path), hash: ...}
protocol_sha: 1a2b3c4d5e6f       # copied by log.py from the card, must match it
protocol: {success: ..., tolerance: ...}
outcome: reproduced              # reproduced | not-reproduced | inconclusive | failed
numbers:
  - {name: ..., value: ..., unit: ..., published: ..., source: <evidence link>, within_tolerance: true}
report: path of the report
failures: []                     # required, even if empty
negative_results: []             # required, even if empty
supports: [s3#05-metrics/<claim key>]
notes: ...
```

Run records are never edited. A correction is a new record whose notes say what it corrects.

## Evidence links

| Form | Example | Checked against |
|---|---|---|
| lecture claim | `s3#05-metrics/breaches the clinical decision threshold` | a claim span in `lectures/s3-*/sections/05-metrics.md` whose `src` or `k` contains the key (or `note.md` if there are no sections) |
| dossier paragraph | `2410.11920v2#S3.SS4.p1` | the marker `[S3.SS4.p1]` in `texts/2410.11920v2.md` under the dossier roots of `project.yaml` (own and borrowed) |
| project document | `doc:internal/ROADMAP-coronary-stent.md#11` | the file exists and has a heading that starts with or contains the anchor |
| run record | `run:R-001` | the record exists |

An unresolved link is a warning, not an error, so that a card can be moved to a project without the lectures. A link in none of these forms is an error. With `evidence_check: form` in `roadmap.yaml` (the public copy, which holds no lectures or dossiers), links of the live cards are checked for their form only and nothing is reported as unresolved. Fixtures under `--root` are still resolved, so the broken fixture warns as expected.

## Rules (validate.py)

Errors (exit status 1):

- `E-ID`, `E-DUP`: ids unique and well formed, file name equals id
- `E-TRACK`, `E-PHASE`, `E-FIELD`, `E-STATUS`, `E-AUTONOMY`, `E-ACTOR`: fields present and from their lists
- `E-DEP-MISSING`, `E-PARENT-MISSING`, `E-CYCLE`, `E-NEST`: dependencies and parents resolve, no cycle over `depends_on` and `parent` together, nesting one level
- `E-GROUP-STATUS`: a group carries no hand-typed status, autonomy, protocol, or history
- `E-HISTORY`, `E-HISTORY-CHAIN`, `E-HISTORY-DATE`: the history is a dated chain that ends at the card's status
- `E-TRANSITION`: proposed, ready, running, needs-review, done; back from ready to proposed and from needs-review to running; any status to blocked or dropped; from blocked to the status before the block; from dropped to proposed by a human
- `E-CHECKIN`: on check-in cards, proposed to ready and ready to running are set by a human
- `E-PROTOCOL`, `E-PROTOCOL-CHANGED`: running needs a protocol fixed on or before that day and its hash in the entry; the protocol may not change after
- `E-DEP-NOT-DONE`: running, needs-review, and done need every dependency (own and inherited) done
- `E-AGENT-DONE`, `E-DONE-ACCEPT`, `E-DONE-RUN`: done is set by a human, names the run records it accepts, and at least one run record with an outcome exists
- `E-APPROVED-BY`: `approved_by`, wherever it appears, names a human
- `E-PRIVATE-PATH`: no path in the title or summary of a private card, no data path in its run records, and no private detail on the built board (`--board`)
- `E-RUN-FIELD`, `E-RUN-OUTCOME`, `E-RUN-CARD`, `E-RUN-PROTOCOL`, `E-RUN-ORDER`: run records complete, outcome from the list, protocol hash equal to the card's, dated on or after the card was set running
- `E-GATE`, `E-GATE-AGENT`, `E-GATE-UNMET`: gates well formed (including `requires`, a list of existing card ids), passed by a human, with every required card done
- `E-EVIDENCE-FORMAT`: an evidence link in none of the forms above
- `E-EXAMPLE`: no fixture in `cards/` or `runs/`

Warnings (exit status 0): `W-EVIDENCE` (link not resolvable here), `W-OUTPUT` (output path missing), `W-KEY` (unknown field), `W-PHASE-GATE` (a card runs while an earlier gate is open), `W-DATA-PATH` (absolute data path), `W-STALE` (with `--stale N`), `W-GATE-REQUIRES` (a gate requires a dropped card), `W-LECTURE-REF` (a lecture cites a roadmap record that does not exist).
