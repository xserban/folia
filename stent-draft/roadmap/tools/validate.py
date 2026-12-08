#!/usr/bin/env python3
"""Validate the roadmap: cards, groups, run records, phases, tracks, and actors.

    python -I tools/validate.py                       the live roadmap (cards/, runs/)
    python -I tools/validate.py --root examples       the worked example (passes)
    python -I tools/validate.py --root examples/broken  the broken fixture (fails; compare with expected.txt)
    python -I tools/validate.py --stale 21 --today 2026-12-08   also warn about cards with no recent history entry
    python -I tools/validate.py --board board/index.html        also check the built board for leaks of private cards
    python -I tools/validate.py --selftest            compare the built-in YAML reader with PyYAML and schema.yaml

Exit status: 0 with no errors (warnings allowed), 1 with errors, 2 on a usage problem. Run from any folder.
Deterministic; no network.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # -I does not add the script's folder
import rmlib  # noqa: E402


def leak_check(rm: rmlib.Roadmap, board: Path):
    html = board.read_text(encoding="utf-8")
    for cid, s in rmlib.private_details([rm]):
        if s in html:
            rm.err("E-PRIVATE-PATH", cid, f"the board shows private detail '{s[:60]}'")


def selftest(root: Path):
    bad = 0
    if rmlib._pyyaml is None:
        print("selftest: PyYAML not importable here; only the built-in reader is in use (nothing to compare)")
    files = sorted(list(rmlib.ROADMAP.glob("*.yaml")) + list(root.rglob("cards/*.yaml")) + list(root.rglob("runs/*.yaml"))
                   + list(rmlib.ROADMAP.glob("examples/**/*.yaml")))
    for f in dict.fromkeys(files):
        a = rmlib.load(f, "builtin")
        if rmlib._pyyaml is not None:
            b = rmlib.load(f, "pyyaml")
            if a != b:
                bad += 1
                print(f"selftest: readers disagree on {f}")
        again = rmlib.loads(rmlib.dumps(a), "builtin")
        if again != a:
            bad += 1
            print(f"selftest: write-then-read changes {f}")
    sch = rmlib.load(rmlib.ROADMAP / "schema.yaml")
    for key, val in (("statuses", rmlib.STATUSES), ("autonomy", rmlib.AUTONOMY), ("outcomes", rmlib.OUTCOMES)):
        if (sch.get("enums") or {}).get(key) != val:
            bad += 1
            print(f"selftest: schema.yaml enums.{key} differs from the tools")
    print(f"selftest: {len(set(files))} files, {bad} problems ({'PyYAML ' + rmlib._pyyaml.__version__ if rmlib._pyyaml else 'built-in reader only'})")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", help="folder holding cards/ and runs/ (default: the roadmap folder)")
    ap.add_argument("--stale", type=int, help="warn about open cards with no history entry for this many days")
    ap.add_argument("--today", help="date to measure staleness from (YYYY-MM-DD; default today)")
    ap.add_argument("--board", help="built board to check for leaks of private_data cards")
    ap.add_argument("--engine", choices=["auto", "builtin", "pyyaml"], default="auto")
    ap.add_argument("--no-links", action="store_true", help="skip resolving evidence links")
    ap.add_argument("--quiet", action="store_true", help="print issues only, no summary")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    root = Path(a.root).resolve() if a.root else rmlib.ROADMAP
    if a.root and not Path(a.root).is_absolute() and not Path(a.root).exists():
        root = (rmlib.ROADMAP / a.root).resolve()
    if not (root / "cards").is_dir():
        print(f"usage: no cards/ folder in {root}", file=sys.stderr)
        return 2
    if a.selftest:
        return 1 if selftest(root) else 0
    if a.engine == "pyyaml" and rmlib._pyyaml is None:
        print("usage: PyYAML is not importable with this interpreter", file=sys.stderr)
        return 2
    rm = rmlib.Roadmap(root, engine=a.engine)
    rmlib.check(rm, stale_days=a.stale, today=a.today, resolve_links=not a.no_links)
    if a.board:
        leak_check(rm, Path(a.board).resolve())
    errs = [i for i in rm.issues if i.level == "E"]
    warns = [i for i in rm.issues if i.level == "W"]
    for i in sorted(rm.issues, key=lambda i: (i.level, i.where, i.code)):
        print(i)
    if not a.quiet:
        leaves, groups = rm.leaf_ids(), rm.group_ids()
        rel = root.relative_to(rmlib.ROADMAP.parent) if root.is_relative_to(rmlib.ROADMAP.parent) else root
        print(f"\n{rel}: {len(leaves)} cards, {len(groups)} groups, {len(rm.runs)} run records")
        by = Counter((rm.cards[k].get("phase"), rm.cards[k].get("track")) for k in leaves)
        for p in [p.get("id") for p in rm.phases]:
            row = ", ".join(f"{t} {n}" for (pp, t), n in sorted(by.items()) if pp == p)
            if row:
                print(f"  {p}: {row}")
        st = Counter(rm.cards[k].get("status") for k in leaves)
        print("  status: " + ", ".join(f"{s} {st[s]}" for s in rmlib.STATUSES if st[s]))
        for g in groups:
            s = rm.group_state(g)
            print(f"  group {g} {rm.cards[g].get('title')}: {s['status']} (derived), {s['done']} of {s['total']} done")
        print(f"result: {len(errs)} errors, {len(warns)} warnings")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
