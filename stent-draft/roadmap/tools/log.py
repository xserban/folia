#!/usr/bin/env python3
"""Append to the roadmap safely: status changes, protocol fixing, notes, run records, and gate decisions.

    python -I tools/log.py status   C-006 --to running --actor agent:reproducer --note "..."
    python -I tools/log.py status   C-006 --to done --actor human:pi --accepts R-001 --note "..."
    python -I tools/log.py protocol C-006 --success "..." --tolerance "..." --actor agent:reproducer
    python -I tools/log.py note     C-006 --actor human:pi --note "..."
    python -I tools/log.py run      --card C-006 --actor agent:reproducer --outcome reproduced --draft draft.yaml
    python -I tools/log.py gate     P0 --actor human:pi --note "..."
    (all take --root examples to work on a fixture, and --date YYYY-MM-DD)

Every command only appends: a history entry, a new run file (never overwritten), or a gate decision. Before writing it
refuses what the rules forbid (an agent setting done or passing a gate, an illegal transition, running without a fixed
protocol, changing a protocol after the run started). After writing it validates the root with the same rules as
validate.py and restores the previous file if the change introduced an error. Deterministic; no network.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rmlib  # noqa: E402

CARD_HEADER = "Roadmap card. Edit by hand or with tools/new_card.py and tools/log.py; history is append-only."
RUN_HEADER = "Run record. Append-only: never edit a run record; corrections are a new record that says what it corrects."
PHASE_HEADER = """Phases: time-boxed stages, each closed by a gate (columns of the map view).
A gate is passed only by a human, with tools/log.py gate <phase> --actor human:<role>. Dates are left empty until
the PI sets the calendar; months count from the start of the programme (roadmap section 5).
gate.requires is optional: when empty, the gate requires every card of the phase that is not dropped."""


def root_of(arg):
    if not arg:
        return rmlib.ROADMAP
    p = Path(arg)
    return (p if p.is_absolute() or p.exists() else rmlib.ROADMAP / p).resolve()


def errors(root):
    rm = rmlib.Roadmap(root)
    rmlib.check(rm, resolve_links=False)
    return {str(i) for i in rm.issues if i.level == "E"}


def refuse(msg):
    print(f"refused: {msg}", file=sys.stderr)
    sys.exit(1)


def commit(root, path: Path, new_text: str, before: set, create=False):
    """Write new_text to path, validate, and restore the old content if new errors appear."""
    old = None if create else path.read_text(encoding="utf-8")
    if create:
        with open(path, "x", encoding="utf-8") as fh:
            fh.write(new_text)
    else:
        tmp = path.with_suffix(".yaml.tmp")
        tmp.write_text(new_text, encoding="utf-8")
        tmp.replace(path)
    new = sorted(errors(root) - before)
    if new:
        if create:
            path.unlink()
        else:
            path.write_text(old, encoding="utf-8")
        refuse("the change would introduce errors, nothing written:\n  " + "\n  ".join(new))
    print(f"wrote {path.relative_to(rmlib.ROADMAP.parent)}")


def load_card(rm, cid):
    if cid not in rm.cards:
        refuse(f"no card {cid}")
    if rm.is_group(cid):
        refuse(f"{cid} is a group: its status is derived from its children")
    return dict(rm.cards[cid])


def save_card(root, rm, cid, card, before):
    commit(root, rm.card_files[cid], rmlib.dumps(rmlib.ordered(card, rmlib.CARD_KEYS), CARD_HEADER), before)


def cmd_status(a, root, rm, before):
    card = load_card(rm, a.card)
    fr, to = card.get("status"), a.to
    kind = rm.actor_kind(a.actor)
    if a.actor not in rm.actors:
        refuse(f"actor '{a.actor}' is not in actors.yaml")
    if to == "done" and kind != "human":
        refuse(f"only a human can set done; '{a.actor}' is an agent. Set needs-review and ask the PI.")
    if fr == to:
        refuse(f"{a.card} is already {to}; use 'note' to add a remark")
    entry = {"date": a.date, "actor": a.actor, "from_status": fr, "to_status": to, "note": a.note}
    if to == "running":
        if not rmlib.protocol_fixed(card.get("protocol")):
            refuse("running requires a fixed protocol; run 'log.py protocol' first")
        entry["protocol_sha"] = rmlib.protocol_sha(card["protocol"])
    if to == "done":
        acc = [x.strip() for x in (a.accepts or "").split(",") if x.strip()]
        if not acc:
            refuse("done needs --accepts R-NNN: the run records the human has reviewed and accepts")
        entry["accepts"] = acc
    card["history"] = list(card.get("history") or []) + [entry]
    card["status"] = to
    save_card(root, rm, a.card, card, before)


def cmd_protocol(a, root, rm, before):
    card = load_card(rm, a.card)
    if card.get("status") in ("running", "needs-review", "done"):
        refuse(f"{a.card} is {card.get('status')}: the protocol is frozen once a run has started. "
               "To change it, drop the card and open a new one, or have a human reopen it "
               "(dropped -> proposed), fix the new protocol, and run again; the new running entry records the new hash.")
    if a.actor not in rm.actors:
        refuse(f"actor '{a.actor}' is not in actors.yaml")
    proto = {"success": a.success, "tolerance": a.tolerance, "fixed_on": a.date, "fixed_by": a.actor}
    sha = rmlib.protocol_sha(proto)
    card["protocol"] = proto
    st = card.get("status")
    card["history"] = list(card.get("history") or []) + [
        {"date": a.date, "actor": a.actor, "from_status": st, "to_status": st,
         "note": f"Protocol fixed (sha {sha}). " + (a.note or "")}]
    save_card(root, rm, a.card, card, before)


def cmd_note(a, root, rm, before):
    card = load_card(rm, a.card)
    if a.actor not in rm.actors:
        refuse(f"actor '{a.actor}' is not in actors.yaml")
    st = card.get("status")
    card["history"] = list(card.get("history") or []) + [
        {"date": a.date, "actor": a.actor, "from_status": st, "to_status": st, "note": a.note}]
    save_card(root, rm, a.card, card, before)


def cmd_run(a, root, rm, before):
    card = load_card(rm, a.card)
    if a.actor not in rm.actors:
        refuse(f"actor '{a.actor}' is not in actors.yaml")
    if card.get("status") != "running":
        refuse(f"{a.card} is {card.get('status')}; run records are logged while the card is running")
    draft = rmlib.load(Path(a.draft)) or {}
    if not isinstance(draft, dict):
        refuse("the draft must be a YAML mapping")
    for k in ("id", "card", "date", "actor", "outcome", "protocol_sha"):
        draft.pop(k, None)
    rid = getattr(a, "id", None) or rmlib.next_id(list(rm.runs), "R")
    if not rmlib.RUN_ID.match(rid) or rid in rm.runs:
        refuse(f"run id {rid} is malformed or already used")
    run = {"id": rid, "card": a.card, "date": a.date, "actor": a.actor,
           "protocol_sha": rmlib.protocol_sha(card.get("protocol")),
           "protocol": {k: card["protocol"].get(k) for k in ("success", "tolerance")},
           "outcome": a.outcome}
    run.update(draft)
    run.setdefault("failures", [])
    run.setdefault("negative_results", [])
    if card.get("example"):
        run["example"] = True
    path = root / "runs" / f"{rid}.yaml"
    commit(root, path, rmlib.dumps(rmlib.ordered(run, rmlib.RUN_KEYS), RUN_HEADER), before, create=True)


def cmd_gate(a, root, rm, before):
    if rm.actor_kind(a.actor) != "human" or a.actor not in rm.actors:
        refuse(f"only a listed human can pass a gate; '{a.actor}' cannot")
    if rm.phases_file.parent != root:
        refuse(f"{root.name} has no phases.yaml of its own; gates are passed in the live roadmap only")
    data = rmlib.load(rm.phases_file)
    ph = next((p for p in data["phases"] if p.get("id") == a.phase), None)
    if ph is None:
        refuse(f"no phase {a.phase}")
    g = ph.setdefault("gate", {})
    if g.get("status") == "passed":
        refuse(f"gate {a.phase} is already passed")
    missing = [x for x in rm.gate_requires(ph) if rm.status(x) != "done"]
    if missing:
        refuse(f"gate {a.phase} still needs: {', '.join(missing)}")
    g["history"] = list(g.get("history") or []) + [
        {"date": a.date, "actor": a.actor, "from_status": "open", "to_status": "passed", "note": a.note}]
    g.update({"status": "passed", "decided_by": a.actor, "decided_on": a.date})
    commit(root, rm.phases_file, rmlib.dumps(data, PHASE_HEADER), before)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root")
    common.add_argument("--actor", required=True)
    common.add_argument("--date", default=rmlib.today())
    s = sub.add_parser("status", parents=[common])
    s.add_argument("card")
    s.add_argument("--to", required=True, choices=rmlib.STATUSES)
    s.add_argument("--note", required=True)
    s.add_argument("--accepts", help="comma-separated run ids (required for done)")
    p = sub.add_parser("protocol", parents=[common])
    p.add_argument("card")
    p.add_argument("--success", required=True)
    p.add_argument("--tolerance", required=True)
    p.add_argument("--note", default="")
    n = sub.add_parser("note", parents=[common])
    n.add_argument("card")
    n.add_argument("--note", required=True)
    r = sub.add_parser("run", parents=[common])
    r.add_argument("--card", required=True)
    r.add_argument("--outcome", required=True, choices=rmlib.OUTCOMES)
    r.add_argument("--id", help="explicit run id (fixtures use R-9NN)")
    r.add_argument("--draft", required=True, help="YAML with environment, code, data, numbers, report, failures, ...")
    g = sub.add_parser("gate", parents=[common])
    g.add_argument("phase")
    g.add_argument("--note", required=True)
    a = ap.parse_args()
    root = root_of(a.root)
    rm = rmlib.Roadmap(root)
    before = errors(root)
    {"status": cmd_status, "protocol": cmd_protocol, "note": cmd_note, "run": cmd_run, "gate": cmd_gate}[a.cmd](
        a, root, rm, before)
    return 0


if __name__ == "__main__":
    sys.exit(main())
