#!/usr/bin/env python3
"""Scaffold a new card (or group) with the next free id.

    python -I tools/new_card.py --title "..." --summary "..." --track data --phase P1 \
        --question "..." --actor human:pi [--autonomy check-in] [--owner agent:reproducer] \
        [--depends C-007,C-013] [--parent C-003] [--private] [--root examples]
    python -I tools/new_card.py --group --title "..." --summary "..." --actor human:pi [--parent C-003]

The card starts as proposed with one history entry (created). A group gets no status, autonomy, protocol or history:
those are derived from its children. The new file is validated with the same rules as validate.py; if it introduces
an error, it is removed again and the errors are printed. Deterministic; no network.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rmlib  # noqa: E402

HEADER = "Roadmap card. Edit by hand or with tools/new_card.py and tools/log.py; history is append-only."


def root_of(arg):
    if not arg:
        return rmlib.ROADMAP
    p = Path(arg)
    return (p if p.is_absolute() or p.exists() else rmlib.ROADMAP / p).resolve()


def errors_of(root):
    rm = rmlib.Roadmap(root)
    rmlib.check(rm, resolve_links=False)
    return {str(i) for i in rm.issues if i.level == "E"}, rm


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root")
    ap.add_argument("--title", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--actor", required=True, help="who creates the card: human:<role> or agent:<role>")
    ap.add_argument("--group", action="store_true", help="create a group (work-package level) instead of a card")
    ap.add_argument("--track")
    ap.add_argument("--phase")
    ap.add_argument("--question")
    ap.add_argument("--autonomy", choices=rmlib.AUTONOMY, default="check-in",
                    help="default check-in; unattended only for the kinds of work the PI has cleared")
    ap.add_argument("--owner", default="unassigned")
    ap.add_argument("--depends", default="", help="comma-separated card ids")
    ap.add_argument("--parent")
    ap.add_argument("--evidence", action="append", default=[], help="evidence link; repeat for several")
    ap.add_argument("--private", action="store_true", help="private_data: true (board shows title, status, summary only)")
    ap.add_argument("--example", action="store_true", help="mark as an example fixture (examples/ only)")
    ap.add_argument("--id", help="explicit id (fixtures use C-9NN so they never collide with live cards)")
    ap.add_argument("--date", default=rmlib.today())
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    root = root_of(a.root)
    before, rm = errors_of(root)
    if a.actor not in rm.actors:
        sys.exit(f"refused: actor '{a.actor}' is not in actors.yaml")
    deps = [d.strip() for d in a.depends.split(",") if d.strip()]
    for d in deps + ([a.parent] if a.parent else []):
        if d not in rm.cards:
            sys.exit(f"refused: {d} does not exist")
    cid = a.id or rmlib.next_id(list(rm.cards), "C")
    if not rmlib.CARD_ID.match(cid) or cid in rm.cards:
        sys.exit(f"refused: id {cid} is malformed or already used")
    card = {"id": cid, "title": a.title, "summary": a.summary}
    if a.parent:
        card["parent"] = a.parent
    if a.track:
        card["track"] = a.track
    if a.phase:
        card["phase"] = a.phase
    if not a.group:
        missing = [k for k in ("track", "phase", "question") if not getattr(a, k)]
        if missing:
            sys.exit("refused: a card needs --" + ", --".join(missing))
        card.update({"status": "proposed", "autonomy": a.autonomy, "owner": a.owner, "depends_on": deps,
                     "question": a.question,
                     "protocol": {"success": "", "tolerance": "", "fixed_on": None, "fixed_by": None},
                     "evidence": list(a.evidence), "outputs": []})
    else:
        card.update({"group": True, "depends_on": deps})
    if a.private:
        card["private_data"] = True
    if a.example:
        card["example"] = True
    if not a.group:
        card["history"] = [{"date": a.date, "actor": a.actor, "from_status": None, "to_status": "proposed",
                            "note": "Card created with tools/new_card.py."}]
    text = rmlib.dumps(rmlib.ordered(card, rmlib.CARD_KEYS), HEADER)
    if a.dry_run:
        print(text)
        return 0
    path = root / "cards" / f"{cid}.yaml"
    with open(path, "x", encoding="utf-8") as fh:        # never overwrite
        fh.write(text)
    after, _ = errors_of(root)
    new = sorted(after - before)
    if new:
        path.unlink()
        print("refused: the new card would introduce errors:\n  " + "\n  ".join(new), file=sys.stderr)
        return 1
    print(f"created {path.relative_to(rmlib.ROADMAP.parent)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
