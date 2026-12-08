#!/usr/bin/env python3
"""Compare two versions of a roadmap folder (for a pull request): append-only, and human-only decisions.

    python -I tools/check_pr.py --base path/to/base/roadmap --head path/to/head/roadmap

Checks, for every card, run record, and phase present in the base:
- history is append-only: the base entries are unchanged at the start of the head history
- run records are never edited or removed
- every new history entry that sets done, and every gate that becomes passed, has a human actor
- a change to a gate's requires list is reported as a decision for the human reviewer
It lists the human decisions the change contains, so the reviewer knows what they approve. Whether the person who
approves the pull request is that human is a repository setting (CODEOWNERS with required review), not a file check.
Exit status 1 on a violation. Standard library only; no network.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rmlib  # noqa: E402


def load_dir(d: Path, sub: str):
    out = {}
    for f in sorted((d / sub).glob("*.yaml")):
        try:
            v = rmlib.load(f)
        except Exception:
            continue
        if isinstance(v, dict) and v.get("id"):
            out[v["id"]] = v
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--head", required=True)
    a = ap.parse_args()
    base, head = Path(a.base), Path(a.head)
    bad, decisions = [], []
    kind = lambda x: rmlib.Roadmap.actor_kind(None, x)   # noqa: E731
    bc, hc = load_dir(base, "cards"), load_dir(head, "cards")
    for cid, h in hc.items():
        old = (bc.get(cid) or {}).get("history") or []
        new = h.get("history") or []
        if new[:len(old)] != old:
            bad.append(f"{cid}: history entries were edited or removed (history is append-only)")
        for e in new[len(old):]:
            if isinstance(e, dict) and e.get("to_status") == "done" and e.get("from_status") != "done":
                if kind(e.get("actor")) != "human":
                    bad.append(f"{cid}: new entry sets done with actor '{e.get('actor')}' (must be human)")
                decisions.append(f"{cid} set done by {e.get('actor')} accepting {', '.join(e.get('accepts') or [])}")
    for cid in bc:
        if cid not in hc:
            bad.append(f"{cid}: card removed (drop it with a history entry instead)")
    br, hr = load_dir(base, "runs"), load_dir(head, "runs")
    for rid, r in br.items():
        if rid not in hr:
            bad.append(f"{rid}: run record removed")
        elif hr[rid] != r:
            bad.append(f"{rid}: run record edited (write a new record that says what it corrects)")
    bp = {p.get("id"): p for p in (rmlib.load(base / "phases.yaml") or {}).get("phases") or []} if (base / "phases.yaml").exists() else {}
    hp = {p.get("id"): p for p in (rmlib.load(head / "phases.yaml") or {}).get("phases") or []} if (head / "phases.yaml").exists() else {}
    for pid, p in hp.items():
        og = (bp.get(pid) or {}).get("gate") or {}
        ng = p.get("gate") or {}
        oh, nh = og.get("history") or [], ng.get("history") or []
        if nh[:len(oh)] != oh:
            bad.append(f"{pid}: gate history edited or removed")
        if list(ng.get("requires") or []) != list(og.get("requires") or []):
            decisions.append(f"gate {pid} requires changed to {', '.join(ng.get('requires') or []) or 'every card of the phase'}")
        if ng.get("status") == "passed" and og.get("status") != "passed":
            if kind(ng.get("decided_by")) != "human":
                bad.append(f"{pid}: gate passed by '{ng.get('decided_by')}' (must be human)")
            decisions.append(f"gate {pid} passed by {ng.get('decided_by')}")
    for d in decisions:
        print(f"human decision in this change: {d}")
    for b in bad:
        print(f"ERROR {b}")
    print(f"check_pr: {len(bad)} errors, {len(decisions)} human decisions")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
