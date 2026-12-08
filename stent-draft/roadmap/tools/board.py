#!/usr/bin/env python3
"""Build the static board: one self-contained HTML file (no external assets, works from file://).

    python -I tools/board.py                     writes board/index.html (path from roadmap.yaml)
    python -I tools/board.py --no-examples       leave the worked example out
    python -I tools/board.py --out some/file.html

Views (tabs): Roadmap (groups by phase with gates between phases; a tracks-by-phases map as a toggle), Work (Kanban of
leaf cards in motion), Graph (dependency graph with the longest chain and the blocked cards), Gates (checklists), and
Table (sort, search, 'Needs review'). Cards with private_data: true are reduced to id, title, status, summary, and
placement before the data is written; the built file is then searched for their details as a check.
Deterministic apart from the 'generated' date; no network.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rmlib  # noqa: E402

PUBLIC_PRIVATE = ("id", "title", "summary", "status", "track", "phase", "parent", "depends_on", "group", "private",
                  "example", "eff_deps", "blocked_by", "dependents", "children", "progress", "leaves")


def build_data(roots, out_dir: Path, title: str, note: str = ""):
    cards, runs, issues = [], {}, {"errors": 0, "warnings": 0, "list": []}
    phases_out, tracks_out, actors = None, None, {}
    for root, label in roots:
        rm = rmlib.Roadmap(root)
        rmlib.check(rm)
        for i in rm.issues:
            issues["errors" if i.level == "E" else "warnings"] += 1
            issues["list"].append(f"[{label}] {i}")
        res = rmlib.Resolver(rm)
        if phases_out is None:
            tracks_out = [{k: t.get(k) for k in ("id", "title", "summary")} for t in rm.tracks]
            phases_out = []
            for p in rm.phases:
                g = dict(p.get("gate") or {})
                req = rm.gate_requires(p)
                phases_out.append({"id": p.get("id"), "title": p.get("title"), "timebox": p.get("timebox") or {},
                                   "gate": {"text": g.get("text"), "status": g.get("status"),
                                            "decided_by": g.get("decided_by"), "decided_on": g.get("decided_on"),
                                            "requires": req, "explicit": bool(g.get("requires")),
                                            "history": g.get("history") or []}})
            actors = {k: {"kind": v.get("kind"), "title": v.get("title")} for k, v in rm.actors.items()}
        dependents = {}
        for k in rm.leaf_ids():
            for d in rm.effective_deps(k):
                dependents.setdefault(d, []).append(k)
        for cid in sorted(rm.cards):
            c = rm.cards[cid]
            grp = rm.is_group(cid)
            item = {"id": cid, "title": c.get("title"), "summary": c.get("summary"), "group": grp,
                    "parent": c.get("parent"), "track": c.get("track"), "phase": c.get("phase"),
                    "depends_on": list(c.get("depends_on") or []), "private": bool(c.get("private_data")),
                    "example": bool(c.get("example")), "children": rm.children(cid)}
            if grp:
                gs = rm.group_state(cid)
                item.update({"status": gs["status"], "progress": {"done": gs["done"], "total": gs["total"]},
                             "leaves": gs["leaves"], "owner_mix": {}})
                for leaf in gs["leaves"]:
                    k = rm.actor_kind(rm.cards[leaf].get("owner")) or "unassigned"
                    item["owner_mix"][k] = item["owner_mix"].get(k, 0) + 1
                ext = []
                for leaf in gs["leaves"]:
                    for d in rm.effective_deps(leaf):
                        if d not in gs["leaves"] and d not in ext:
                            ext.append(d)
                item["eff_deps"] = ext
                item["blocked_by"] = [d for d in ext if rm.status(d) != "done"]
            else:
                item.update({"status": c.get("status"), "autonomy": c.get("autonomy"), "owner": c.get("owner"),
                             "eff_deps": rm.effective_deps(cid), "blocked_by": rm.blocked_by(cid),
                             "dependents": sorted(dependents.get(cid, [])), "question": c.get("question"),
                             "protocol": c.get("protocol") or {}, "protocol_sha": rmlib.protocol_sha(c.get("protocol")),
                             "notes": c.get("notes"), "outputs": list(c.get("outputs") or []),
                             "history": list(c.get("history") or []), "runs": rm.runs_for(cid), "evidence": []})
                for link in c.get("evidence") or []:
                    k, ok, detail, target = res.resolve(link)
                    href = None
                    if ok and target is not None:
                        tgt = Path(target)
                        if k == "lecture":
                            dist = tgt.parent.parent / "dist" / "index.html" if tgt.parent.name == "sections" else None
                            tgt = dist if dist and dist.exists() else tgt
                        href = os.path.relpath(tgt, out_dir)
                    item["evidence"].append({"link": str(link), "kind": k, "ok": ok, "detail": detail, "href": href})
            if item["private"]:
                item = {k: v for k, v in item.items() if k in PUBLIC_PRIVATE}
            else:
                for r in rm.runs_for(cid):
                    run = dict(rm.runs[r])
                    run["supports"] = [{"link": s, "ok": res.resolve(s)[1]} for s in run.get("supports") or []]
                    runs[r] = run
            cards.append(item)
    return {"title": title, "generated": rmlib.today(), "note": note, "tracks": tracks_out, "phases": phases_out, "actors": actors,
            "cards": cards, "runs": runs, "issues": issues,
            "statuses": rmlib.STATUSES}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out")
    ap.add_argument("--no-examples", action="store_true")
    a = ap.parse_args()
    cfg = rmlib.load(rmlib.ROADMAP / "roadmap.yaml") or {}
    bcfg = cfg.get("board") or {}
    out = Path(a.out).resolve() if a.out else rmlib.ROADMAP / bcfg.get("output", "board/index.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    roots = [(rmlib.ROADMAP, "roadmap")]
    if bcfg.get("include_examples", True) and not a.no_examples and (rmlib.ROADMAP / "examples" / "cards").exists():
        roots.append((rmlib.ROADMAP / "examples", "examples"))
    title = bcfg.get("title", "Roadmap")
    data = build_data(roots, out.parent, title, str(bcfg.get("note") or ""))
    blob = json.dumps(data, ensure_ascii=False, sort_keys=True).replace("</", "<\\/")
    robots = str(bcfg.get("robots") or "").strip()      # e.g. "noindex,nofollow" for a public but unlisted board
    meta = f'<meta name="robots" content="{html.escape(robots)}">\n' if robots else ""
    page = TEMPLATE.replace("__TITLE__", html.escape(title)).replace("__ROBOTS__", meta).replace("__DATA__", blob)
    out.write_text(page, encoding="utf-8")
    # leak check: no detail of a private card may appear in the page
    rms = [rmlib.Roadmap(root) for root, _ in roots]
    leaks = [f"{cid}: {s[:50]}" for cid, s in rmlib.private_details(rms) if s in page]
    if leaks:
        out.unlink()
        print("refused: the board would show private detail:\n  " + "\n  ".join(leaks), file=sys.stderr)
        return 1
    n = len([c for c in data["cards"] if not c["group"]])
    print(f"wrote {out.relative_to(rmlib.ROADMAP.parent)} ({n} cards, {len(data['cards']) - n} groups, "
          f"{len(data['runs'])} run records; validation {data['issues']['errors']} errors, "
          f"{data['issues']['warnings']} warnings)")
    return 0


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en-GB">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
__ROBOTS__<title>__TITLE__</title>
<style>
:root{--bg:#fbfaf7;--fg:#1d1d1f;--muted:#5f6368;--line:#d9d6cf;--card:#fff;--accent:#5b3fa8;
--proposed:#8a8f98;--ready:#2f6db5;--running:#b7791f;--needs-review:#7b3fb8;--done:#2e7d4f;--blocked:#c0392b;--dropped:#a0a0a0}
*{box-sizing:border-box}
body{margin:0;font:15px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;background:var(--bg);color:var(--fg)}
header{padding:12px 16px 0;border-bottom:1px solid var(--line);background:#fff;position:sticky;top:0;z-index:5}
h1{font-size:18px;margin:0 0 2px}
.sub{color:var(--muted);font-size:13px;margin:0 0 8px}
.issues{font-size:13px;margin:0 0 8px}
.issues.bad{color:var(--blocked)}
nav.tabs{display:flex;gap:4px;flex-wrap:wrap}
nav.tabs button{border:1px solid var(--line);border-bottom:none;background:#f1efe9;padding:6px 12px;border-radius:6px 6px 0 0;cursor:pointer;font:inherit}
nav.tabs button[aria-selected=true]{background:var(--bg);font-weight:600;border-color:var(--fg)}
.filters{display:flex;flex-wrap:wrap;gap:8px;padding:10px 16px;border-bottom:1px solid var(--line);align-items:center;font-size:13px}
.filters label{display:flex;gap:4px;align-items:center}
.filters select,.filters input[type=search]{font:inherit;padding:3px 4px;max-width:12em}
.pill{display:inline-block;border-radius:999px;padding:1px 8px;font-size:12px;border:1px solid var(--line);background:#fff;white-space:nowrap}
.pill.filter{background:#efe9fb;border-color:var(--accent)}
.pill button{border:none;background:none;cursor:pointer;font:inherit;padding:0 0 0 4px}
main{padding:12px 16px 80px}
button.link{background:none;border:none;color:var(--accent);text-decoration:underline;cursor:pointer;font:inherit;padding:0}
.st{display:inline-block;font-size:12px;border-radius:4px;padding:0 6px;color:#fff;white-space:nowrap}
.st.proposed{background:var(--proposed)}.st.ready{background:var(--ready)}.st.running{background:var(--running)}
.st.needs-review{background:var(--needs-review)}.st.done{background:var(--done)}.st.blocked{background:var(--blocked)}
.st.dropped{background:var(--dropped);text-decoration:line-through}
.actor{display:inline-block;font-size:12px;border-radius:4px;padding:0 6px;white-space:nowrap}
.actor.human{background:#1d1d1f;color:#fff}
.actor.agent{border:1px dashed #1d1d1f;background:#fff}
.actor.unassigned{border:1px dotted var(--muted);color:var(--muted)}
.tag{font-size:12px;color:var(--muted)}
.badge{display:inline-block;font-size:11px;font-weight:700;letter-spacing:.03em;padding:0 5px;border-radius:3px}
.badge.example{background:#fff3c4;border:1px solid #c9a400}
.badge.private{background:#fde2e1;border:1px solid var(--blocked)}
.chip{display:inline-flex;gap:6px;align-items:center;border:1px solid var(--line);border-left:5px solid var(--proposed);
background:var(--card);border-radius:6px;padding:5px 8px;margin:3px 0;cursor:pointer;text-align:left;font:inherit;width:100%}
.chip.s-ready{border-left-color:var(--ready)}.chip.s-running{border-left-color:var(--running)}
.chip.s-needs-review{border-left-color:var(--needs-review)}.chip.s-done{border-left-color:var(--done)}
.chip.s-blocked{border-left-color:var(--blocked)}.chip.s-dropped{border-left-color:var(--dropped);opacity:.7}
.chip{flex-wrap:wrap}.chip .t{flex:1 1 9em;min-width:0}
.map .chip{font-size:13px;padding:4px 6px;gap:4px}
.chip.sel{outline:3px solid var(--accent)}
.chip.up{outline:2px solid var(--ready);background:#eaf2fb}
.chip.down{outline:2px dashed var(--running);background:#fdf5e6}
.chip.dim{opacity:.35}
.waits{color:var(--blocked);font-size:12px}
.prog{height:8px;background:#e7e4dc;border-radius:4px;overflow:hidden;min-width:80px;flex:1}
.prog>i{display:block;height:100%;background:var(--done)}
.phase{margin:0 0 6px}
.phase>h2{font-size:16px;margin:16px 0 6px}
.phase>h2 .tag{font-weight:400}
.groups{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:10px}
.gblock{border:2px solid #b9b4a8;border-radius:8px;background:#fff;padding:8px 10px}
.gblock.hl{border-color:var(--accent);box-shadow:0 0 0 3px #e3dbf7}
.gblock .sub-g{border:1.5px dashed #b9b4a8;border-radius:6px;padding:6px 8px;margin:6px 0}
.ghead{display:flex;gap:6px;align-items:center;flex-wrap:wrap}
.ghead .name{font-weight:600;text-align:left}
.fh button,.nowrap{white-space:nowrap}
.gmeta{font-size:12px;color:var(--muted);margin:4px 0}
.gmeta .bad{color:var(--blocked)}
.gate{margin:14px 0;padding:8px 12px;border:2px solid var(--fg);border-radius:6px;background:repeating-linear-gradient(135deg,#fff,#fff 10px,#f5f3ee 10px,#f5f3ee 20px);
display:flex;flex-wrap:wrap;gap:8px;align-items:center;font-size:14px}
.gate.passed{border-color:var(--done)}
.toggle{display:inline-flex;border:1px solid var(--line);border-radius:6px;overflow:hidden;margin:0 0 8px}
.toggle button{border:none;background:#fff;padding:4px 10px;cursor:pointer;font:inherit}
.toggle button[aria-pressed=true]{background:var(--fg);color:#fff}
.map{display:grid;gap:4px;align-items:start}
.map .h{font-weight:600;font-size:13px;padding:4px}
.map .cell{background:#f4f2ec;border-radius:6px;padding:4px;min-height:40px}
.map .cell .clabel{display:none}
.map .frag{border:1.5px solid #b9b4a8;border-radius:6px;padding:3px 5px;margin:3px 0;background:#fffdf8}
.map .frag>.fh{font-size:12px;display:flex;gap:6px;align-items:center}
.kanban{display:grid;grid-template-columns:repeat(var(--cols),minmax(200px,1fr));gap:10px;align-items:start}
.col{background:#f1efe9;border-radius:8px;padding:6px}
.col h3{font-size:14px;margin:4px 4px 8px;display:flex;justify-content:space-between}
.col.prominent{background:#efe7fb;border:2px solid var(--needs-review)}
.col.prominent h3{color:var(--needs-review)}
.kcard{background:#fff;border:1px solid var(--line);border-radius:6px;padding:6px 8px;margin:0 0 6px;cursor:pointer}
.kcard:focus,.chip:focus,.gnode:focus{outline:3px solid var(--accent)}
.kcard .meta{font-size:12px;color:var(--muted);display:flex;flex-wrap:wrap;gap:4px;margin-top:4px}
.graphwrap{overflow-x:auto;border:1px solid var(--line);background:#fff;border-radius:6px}
.gnode{cursor:pointer}
.gnode rect{fill:#fff;stroke:#8a8f98;stroke-width:1.2}
.gnode.crit rect{stroke:var(--accent);stroke-width:3}
.gnode.blk rect{stroke-dasharray:5 3}
.gnode.dim{opacity:.3}
.edge{fill:none;stroke:#9aa0a6;stroke-width:1.2}
.edge.crit{stroke:var(--accent);stroke-width:2.6}
.legend{font-size:13px;color:var(--muted);margin:6px 0}
.gates{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:12px}
.gatecard{background:#fff;border:1px solid var(--line);border-radius:8px;padding:10px 12px}
.gatecard h3{margin:0 0 4px;font-size:15px}
.gatecard ul{list-style:none;padding:0;margin:6px 0}
.gatecard li{margin:2px 0}
table{border-collapse:collapse;width:100%;background:#fff}
th,td{border-bottom:1px solid var(--line);padding:5px 6px;text-align:left;vertical-align:top;font-size:14px}
th button{background:none;border:none;font:inherit;font-weight:600;cursor:pointer;padding:0}
tr.row{cursor:pointer}tr.row:hover{background:#f6f3fb}
.quick{display:flex;gap:6px;flex-wrap:wrap;margin:0 0 8px;align-items:center}
.quick button{border:1px solid var(--line);background:#fff;border-radius:999px;padding:3px 10px;cursor:pointer;font:inherit;font-size:13px}
.quick button[aria-pressed=true]{background:var(--needs-review);color:#fff;border-color:var(--needs-review)}
aside#detail{position:fixed;top:0;right:0;width:min(460px,100%);height:100%;background:#fff;border-left:2px solid var(--fg);
overflow-y:auto;padding:12px 14px 40px;z-index:20;box-shadow:-6px 0 18px rgba(0,0,0,.12)}
aside#detail[hidden]{display:none}
aside h2{font-size:17px;margin:4px 0 6px}
aside h3{font-size:14px;margin:14px 0 4px;border-bottom:1px solid var(--line)}
aside .close{float:right;font:inherit;border:1px solid var(--line);background:#fff;border-radius:4px;cursor:pointer;padding:2px 8px}
aside dl{margin:0;display:grid;grid-template-columns:7em 1fr;gap:2px 8px;font-size:14px}
aside dt{color:var(--muted)}
aside dd{margin:0}
aside ul{margin:4px 0;padding-left:18px}
aside .hist{font-size:13px}
aside .hist td{font-size:13px}
.ev-bad{color:var(--blocked)}
.redacted{background:#fde2e1;padding:6px 8px;border-radius:6px;font-size:13px}
.nowrap{white-space:nowrap}
@media (max-width:760px){
 .map{display:block}.map .h{display:none}.map .cell{margin:0 0 6px}.map .cell .clabel{display:block;font-size:12px;font-weight:600;color:var(--muted)}
 .map .cell:empty,.map .cell.empty{display:none}
 .kanban{grid-template-columns:1fr}
 th.opt,td.opt{display:none}
 .groups{grid-template-columns:1fr}
 header{position:static}
}
</style>
</head>
<body>
<header>
 <h1 id="title"></h1>
 <p class="sub" id="sub"></p>
 <p class="issues" id="issues"></p>
 <nav class="tabs" role="tablist" id="tabs"></nav>
</header>
<div class="filters" id="filters"></div>
<main id="main" tabindex="-1"></main>
<aside id="detail" hidden aria-label="Card detail"></aside>
<script>
window.addEventListener("error", function(e){
  var m = (e && e.message) ? e.message : "script error";
  document.documentElement.setAttribute("data-js-error", m);
  var b = document.getElementById("issues"); if(b){ b.className = "issues bad"; b.textContent = "Script error in the board: " + m; }
});
</script>
<script id="data" type="application/json">__DATA__</script>
<script>
(function(){
"use strict";
var D = JSON.parse(document.getElementById("data").textContent);
var byId = {}; D.cards.forEach(function(c){ byId[c.id] = c; });
var VIEWS = [["roadmap","Roadmap"],["work","Work"],["graph","Dependency graph"],["gates","Phase gates"],["table","Table"]];
var LABEL = {"proposed":"Proposed","ready":"Ready","running":"Running","needs-review":"Needs review","done":"Done","blocked":"Blocked","dropped":"Dropped"};
var S = {view:"roadmap", mode:"groups", track:"", phase:"", group:"", owner:"", autonomy:"", examples:true, all:false,
         card:"", sort:"id", dir:1, q:"", quick:"", hl:""};

function esc(s){ return String(s == null ? "" : s).replace(/[&<>"']/g, function(ch){
  return {"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[ch]; }); }
function el(id){ return document.getElementById(id); }
function st(s){ return '<span class="st '+esc(s)+'">'+esc(LABEL[s]||s||"?")+'</span>'; }
function kindOf(a){ if(!a || a==="unassigned") return "unassigned"; var k=String(a).split(":")[0]; return (k==="human"||k==="agent")?k:"unassigned"; }
function actor(a){ var k=kindOf(a); if(k==="unassigned") return '<span class="actor unassigned">Unassigned</span>';
  var role=String(a).split(":").slice(1).join(":"); return '<span class="actor '+k+'">'+(k==="human"?"Human":"Agent")+' · '+esc(role)+'</span>'; }
function badges(c){ return (c.example?' <span class="badge example">EXAMPLE</span>':'')+(c.private?' <span class="badge private">PRIVATE DATA</span>':''); }
function topGroup(c){ var p=c.parent, last=null; while(p && byId[p]){ last=p; p=byId[p].parent; } return last; }
function groupsOf(c){ var out=[], p=c.parent; while(p && byId[p]){ out.push(p); p=byId[p].parent; } return out; }
function leaves(){ return D.cards.filter(function(c){ return !c.group; }); }
function visible(c){
  if(!S.examples && c.example) return false;
  if(c.group) return true;
  if(S.track && c.track!==S.track) return false;
  if(S.phase && c.phase!==S.phase) return false;
  if(S.group && groupsOf(c).indexOf(S.group)<0) return false;
  if(S.owner && kindOf(c.owner)!==S.owner && !(c.private && S.owner==="unassigned")) return false;
  if(S.autonomy && c.autonomy!==S.autonomy) return false;
  return true;
}
function prog(p){ var pc = p && p.total ? Math.round(100*p.done/p.total) : 0;
  return '<span class="prog" role="img" aria-label="'+(p?p.done:0)+' of '+(p?p.total:0)+' done"><i style="width:'+pc+'%"></i></span> <span class="tag nowrap">'+(p?p.done:0)+' of '+(p?p.total:0)+' done</span>'; }
function waits(c){ if(!c.blocked_by || !c.blocked_by.length || c.status==="done" || c.status==="dropped") return "";
  return '<div class="waits">Waits on '+c.blocked_by.map(function(d){ return esc(d)+' ('+esc(LABEL[byId[d]?byId[d].status:""]||"?")+')'; }).join(", ")+'</div>'; }
function chip(c, extra){ return '<button class="chip s-'+esc(c.status)+(extra||"")+'" data-card="'+esc(c.id)+'"><span class="tag">'+esc(c.id)+'</span><span class="t">'+esc(c.title)+badges(c)+'</span>'+st(c.status)+'</button>'; }

// ---------- state in the URL ----------
function readHash(){
  var h = location.hash.replace(/^#/,""); if(!h) return;
  h.split("&").forEach(function(kv){ var p=kv.split("="); var k=decodeURIComponent(p[0]), v=decodeURIComponent(p[1]||"");
    if(k in S){ S[k] = (k==="examples"||k==="all") ? v==="1" : (k==="dir" ? +v||1 : v); } });
  if(VIEWS.map(function(v){return v[0];}).indexOf(S.view)<0) S.view="roadmap";
}
function writeHash(){
  var parts=[]; ["view","mode","track","phase","group","owner","autonomy","card","q","quick"].forEach(function(k){ if(S[k]) parts.push(k+"="+encodeURIComponent(S[k])); });
  if(!S.examples) parts.push("examples=0"); if(S.all) parts.push("all=1");
  var h = parts.length ? "#"+parts.join("&") : " ";
  try { history.replaceState(null, "", h===" " ? location.pathname : h); } catch(e) { /* file:// in some browsers */ }
}

// ---------- header, tabs, filters ----------
function header(){
  el("title").textContent = D.title;
  var n = leaves().length, g = D.cards.length - n;
  el("sub").textContent = n+" cards in "+g+" groups, "+Object.keys(D.runs).length+" run records. Built "+D.generated+" from the YAML files beside this page."+(D.note?" "+D.note:"");
  var is = D.issues; var p = el("issues");
  p.className = "issues"+(is.errors?" bad":"");
  p.innerHTML = is.errors ? "Validation: "+is.errors+" errors and "+is.warnings+" warnings. Run tools/validate.py for details." : "Validation: no errors"+(is.warnings? ", "+is.warnings+" warnings":"")+".";
  el("tabs").innerHTML = VIEWS.map(function(v){ return '<button role="tab" data-view="'+v[0]+'" aria-selected="'+(S.view===v[0])+'">'+v[1]+'</button>'; }).join("");
}
function opts(list, cur, all){ return '<option value="">'+all+'</option>'+list.map(function(o){ return '<option value="'+esc(o[0])+'"'+(o[0]===cur?' selected':'')+'>'+esc(o[1])+'</option>'; }).join(""); }
function filters(){
  var groups = D.cards.filter(function(c){ return c.group && (S.examples || !c.example); }).map(function(c){ return [c.id, c.id+" "+c.title]; });
  var h = '<label>Track <select data-f="track">'+opts(D.tracks.map(function(t){return [t.id,t.title];}), S.track, "all")+'</select></label>'+
    '<label>Phase <select data-f="phase">'+opts(D.phases.map(function(p){return [p.id,p.id+" "+p.title];}), S.phase, "all")+'</select></label>'+
    '<label>Group <select data-f="group">'+opts(groups, S.group, "all")+'</select></label>'+
    '<label>Owner <select data-f="owner">'+opts([["human","Human"],["agent","Agent"],["unassigned","Unassigned"]], S.owner, "any")+'</select></label>'+
    '<label>Autonomy <select data-f="autonomy">'+opts([["unattended","Unattended"],["check-in","Check-in"]], S.autonomy, "any")+'</select></label>'+
    (D.cards.some(function(c){ return c.example; }) ? '<label><input type="checkbox" data-f="examples"'+(S.examples?' checked':'')+'> Show the worked example</label>' : '')+
    ' <button class="link" data-act="reset">Clear filters</button>';
  if(S.group && byId[S.group]) h += ' <span class="pill filter">Group: '+esc(S.group)+' '+esc(byId[S.group].title)+'<button data-act="cleargroup" aria-label="Clear group filter">✕</button></span>';
  el("filters").innerHTML = h;
}

// ---------- Roadmap: groups by phase, gates between phases ----------
function ownerMix(g){ var m=g.owner_mix||{}; var parts=[];
  if(m.human) parts.push('<span class="actor human">Human</span> '+m.human);
  if(m.agent) parts.push('<span class="actor agent">Agent</span> '+m.agent);
  if(m.unassigned) parts.push('<span class="actor unassigned">Unassigned</span> '+m.unassigned);
  return parts.join(" "); }
function depsLine(g){
  var dep = (g.eff_deps||[]).filter(function(d){ return byId[d]; });
  var out = '';
  if(dep.length) out += '<div class="gmeta">Depends on: '+dep.map(function(d){ return '<button class="link" data-card="'+esc(d)+'">'+esc(d)+'</button> '+st(byId[d].status); }).join(", ")+'</div>';
  var bl = (g.blocked_by||[]);
  if(bl.length) out += '<div class="gmeta"><span class="bad">Blocked by (not done): '+bl.map(esc).join(", ")+'</span></div>';
  return out;
}
function groupBlock(g, phase, sub){
  var kids = g.children.map(function(k){ return byId[k]; }).filter(function(c){ return c && (S.examples || !c.example); });
  var inner = '';
  kids.forEach(function(c){
    if(c.group){ var b = groupBlock(c, phase, true); if(b) inner += b; }
    else if(c.phase===phase && visible(c)) inner += chip(c);
  });
  if(!inner) return "";
  var head = '<div class="ghead"><button class="link name" data-work="'+esc(g.id)+'" title="Open Work filtered to this group">'+esc(g.id)+' '+esc(g.title)+'</button>'+badges(g)+' '+st(g.status)+'</div>'+
    '<div class="ghead">'+prog(g.progress)+'</div>'+
    '<div class="gmeta">'+esc(g.summary)+'</div>'+depsLine(g)+'<div class="gmeta">Owners: '+ownerMix(g)+'</div>';
  return '<div class="'+(sub?"sub-g":"gblock")+(S.hl===g.id?" hl":"")+'" id="g-'+esc(g.id)+'-'+esc(phase)+'">'+head+inner+'</div>';
}
function gateStrip(p){
  var g = p.gate, miss = g.requires.filter(function(x){ return byId[x] && byId[x].status!=="done"; });
  return '<div class="gate'+(g.status==="passed"?" passed":"")+'"><strong>Gate '+esc(p.id)+'</strong> '+
    (g.status==="passed" ? '<span class="st done">Passed</span> by '+actor(g.decided_by)+' on '+esc(g.decided_on) : '<span class="st proposed">Open</span>')+
    ' <span>'+(g.requires.length-miss.length)+' of '+g.requires.length+' required cards done.</span> <span class="tag">Passed by a human only.</span> <button class="link" data-view="gates">Checklist</button></div>';
}
function viewRoadmap(){
  var h = '<div class="toggle" role="group" aria-label="Roadmap layout"><button data-mode="groups" aria-pressed="'+(S.mode==="groups")+'">Groups by phase</button><button data-mode="map" aria-pressed="'+(S.mode==="map")+'">Tracks by phase</button></div>';
  if(S.mode==="map") return h + viewMap();
  D.phases.forEach(function(p){
    if(S.phase && p.id!==S.phase){ return; }
    var tops = D.cards.filter(function(c){ return c.group && !c.parent && (S.examples || !c.example) && (!S.group || c.id===S.group || groupsOf(byId[S.group]||{}).indexOf(c.id)>=0); });
    var blocks = tops.map(function(g){ return groupBlock(g, p.id, false); }).filter(Boolean);
    var loose = leaves().filter(function(c){ return !c.parent && c.phase===p.id && visible(c); });
    if(loose.length) blocks.push('<div class="gblock"><div class="ghead"><span class="name">Not in a group</span></div>'+loose.map(function(c){return chip(c);}).join("")+'</div>');
    var tb = p.timebox||{};
    h += '<section class="phase"><h2>'+esc(p.id)+' '+esc(p.title)+' <span class="tag">'+(tb.months?'months '+esc(tb.months):'')+'</span></h2>'+
      (blocks.length ? '<div class="groups">'+blocks.join("")+'</div>' : '<p class="tag">No cards match the filters in this phase.</p>')+
      gateStrip(p)+'</section>';
  });
  return h;
}
function relations(id){
  var c = byId[id]; if(!c || c.group) return {up:[],down:[]};
  var up=[], down=[], stack=(c.eff_deps||[]).slice();
  while(stack.length){ var x=stack.pop(); if(up.indexOf(x)<0){ up.push(x); (byId[x]&&byId[x].eff_deps||[]).forEach(function(y){stack.push(y);}); } }
  stack=(c.dependents||[]).slice();
  while(stack.length){ var z=stack.pop(); if(down.indexOf(z)<0){ down.push(z); (byId[z]&&byId[z].dependents||[]).forEach(function(y){stack.push(y);}); } }
  return {up:up, down:down};
}
function viewMap(){
  var rel = relations(S.card), sel = S.card && byId[S.card] && !byId[S.card].group;
  var phases = D.phases.filter(function(p){ return !S.phase || p.id===S.phase; });
  var tracks = D.tracks.filter(function(t){ return !S.track || t.id===S.track; });
  var h = '<p class="legend">Click a card: what it depends on is outlined in blue, what depends on it in dashed amber. Outlined boxes are groups, with the progress of the whole group.</p>';
  h += '<div class="map" style="grid-template-columns:minmax(90px,140px) repeat('+phases.length+',minmax(160px,1fr))"><div class="h"></div>';
  phases.forEach(function(p){ h += '<div class="h">'+esc(p.id)+' '+esc(p.title)+'</div>'; });
  tracks.forEach(function(t){
    h += '<div class="h">'+esc(t.title)+'</div>';
    phases.forEach(function(p){
      var cs = leaves().filter(function(c){ return c.track===t.id && c.phase===p.id && visible(c); });
      var frags = {}, order=[];
      cs.forEach(function(c){ var g = c.parent || ""; if(!(g in frags)){ frags[g]=[]; order.push(g);} frags[g].push(c); });
      var inner = order.map(function(g){
        var list = frags[g].map(function(c){
          var cls = !sel ? "" : (c.id===S.card ? " sel" : rel.up.indexOf(c.id)>=0 ? " up" : rel.down.indexOf(c.id)>=0 ? " down" : " dim");
          return chip(c, cls); }).join("");
        if(!g) return list;
        var G = byId[g];
        return '<div class="frag"><div class="fh"><button class="link" data-work="'+esc(g)+'">'+esc(g)+'</button> '+esc(G.title)+'</div><div class="fh">'+prog(G.progress)+'</div>'+list+'</div>';
      }).join("");
      h += '<div class="cell'+(inner?"":" empty")+'"><span class="clabel">'+esc(t.title)+' · '+esc(p.id)+'</span>'+inner+'</div>';
    });
  });
  return h + '</div>';
}

// ---------- Work: Kanban ----------
function viewWork(){
  var cols = S.all ? ["proposed","ready","running","needs-review","blocked","done","dropped"] : ["ready","running","needs-review","blocked"];
  var h = '<div class="quick"><label><input type="checkbox" data-f="all"'+(S.all?' checked':'')+'> Show all (proposed, done, dropped)</label></div>';
  h += '<div class="kanban" style="--cols:'+cols.length+'">';
  cols.forEach(function(s){
    var cs = leaves().filter(function(c){ return c.status===s && visible(c); });
    h += '<section class="col'+(s==="needs-review"?" prominent":"")+'" aria-label="'+esc(LABEL[s])+'"><h3><span>'+esc(LABEL[s])+(s==="needs-review"?" · human review":"")+'</span><span>'+cs.length+'</span></h3>';
    cs.forEach(function(c){
      var g = c.parent && byId[c.parent];
      h += '<div class="kcard" tabindex="0" role="button" data-card="'+esc(c.id)+'"><div><span class="tag">'+esc(c.id)+'</span> '+esc(c.title)+badges(c)+'</div>'+
        '<div class="meta">'+(g?'<span>'+esc(g.id)+' '+esc(g.title)+'</span>':'')+'<span>· '+esc(c.phase)+'</span><span>· '+esc(c.track)+'</span></div>'+
        '<div class="meta">'+(c.private?'':actor(c.owner))+(c.autonomy?' <span class="pill">'+esc(c.autonomy)+'</span>':'')+'</div>'+waits(c)+'</div>';
    });
    if(!cs.length) h += '<p class="tag" style="margin:4px">None.</p>';
    h += '</section>';
  });
  return h + '</div>';
}

// ---------- Graph ----------
function viewGraph(){
  var ns = leaves().filter(function(c){ return (S.examples || !c.example) && c.status!=="dropped"; });
  var ids = ns.map(function(c){ return c.id; }), layer = {}, chain = {}, prev = {};
  function L(id, seen){ if(id in layer) return layer[id]; seen = seen||{}; if(seen[id]) return 0; seen[id]=1;
    var c = byId[id], m = -1; (c.eff_deps||[]).forEach(function(d){ if(ids.indexOf(d)>=0){ m = Math.max(m, L(d, seen)); } });
    layer[id] = m+1; return layer[id]; }
  ids.forEach(function(id){ L(id); });
  // longest chain (critical path) by number of cards
  ids.slice().sort(function(a,b){ return layer[a]-layer[b]; }).forEach(function(id){
    var best = 0, bp = null; (byId[id].eff_deps||[]).forEach(function(d){ if(ids.indexOf(d)>=0 && chain[d] > best){ best = chain[d]; bp = d; } });
    chain[id] = best+1; prev[id] = bp; });
  var end = null; ids.forEach(function(id){ if(end===null || chain[id] > chain[end]) end = id; });
  var crit = []; while(end){ crit.unshift(end); end = prev[end]; }
  var layers = []; ids.forEach(function(id){ (layers[layer[id]] = layers[layer[id]] || []).push(id); });
  var pos = {}, W = 190, H = 46, GX = 60, GY = 14;
  layers.forEach(function(l, i){
    if(i>0) l.sort(function(a,b){ function bc(x){ var ds=(byId[x].eff_deps||[]).filter(function(d){return d in pos;}); return ds.length ? ds.reduce(function(s,d){return s+pos[d].y;},0)/ds.length : 0; } return bc(a)-bc(b); });
    else l.sort();
    l.forEach(function(id, j){ pos[id] = {x: 10 + i*(W+GX), y: 10 + j*(H+GY)}; });
  });
  var width = 20 + layers.length*(W+GX), height = 20 + Math.max.apply(null, layers.map(function(l){return l.length;}).concat([1]))*(H+GY);
  var edges = '', nodes = '';
  ids.forEach(function(id){ (byId[id].eff_deps||[]).forEach(function(d){ if(!(d in pos)) return;
    var a = pos[d], b = pos[id], x1 = a.x+W, y1 = a.y+H/2, x2 = b.x, y2 = b.y+H/2, mx = (x1+x2)/2;
    var ci = crit.indexOf(id), isC = ci>0 && crit[ci-1]===d;
    edges += '<path class="edge'+(isC?" crit":"")+'" marker-end="url(#ar'+(isC?"c":"")+')" d="M'+x1+','+y1+' C'+mx+','+y1+' '+mx+','+y2+' '+(x2-2)+','+y2+'"/>'; }); });
  ids.forEach(function(id){ var c = byId[id], p = pos[id];
    var blk = c.blocked_by && c.blocked_by.length && c.status!=="done";
    var t = c.title.length > 26 ? c.title.slice(0,25)+"…" : c.title;
    var col = getComputedStyle(document.documentElement).getPropertyValue("--"+c.status) || "#888";
    nodes += '<g class="gnode'+(crit.indexOf(id)>=0?" crit":"")+(blk?" blk":"")+(visible(c)?"":" dim")+'" data-card="'+esc(id)+'" tabindex="0" role="button" aria-label="'+esc(id+" "+c.title+", "+(LABEL[c.status]||""))+'">'+
      '<title>'+esc(id+" "+c.title+(blk?" — waits on "+c.blocked_by.join(", "):""))+'</title>'+
      '<rect x="'+p.x+'" y="'+p.y+'" width="'+W+'" height="'+H+'" rx="6"/>'+
      '<rect x="'+p.x+'" y="'+p.y+'" width="6" height="'+H+'" rx="2" style="fill:'+esc(col.trim())+';stroke:none"/>'+
      '<text x="'+(p.x+12)+'" y="'+(p.y+18)+'" font-size="12" font-weight="600">'+esc(id)+' · '+esc(LABEL[c.status]||c.status)+(c.example?" · EXAMPLE":"")+'</text>'+
      '<text x="'+(p.x+12)+'" y="'+(p.y+35)+'" font-size="12">'+esc(t)+'</text></g>'; });
  var svg = '<svg xmlns="http://www.w3.org/2000/svg" width="'+width+'" height="'+height+'" role="img" aria-label="Dependency graph"><defs>'+
    '<marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#9aa0a6"/></marker>'+
    '<marker id="arc" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#5b3fa8"/></marker></defs>'+edges+nodes+'</svg>';
  var blocked = ids.filter(function(id){ var c=byId[id]; return c.blocked_by && c.blocked_by.length && c.status!=="done"; });
  var h = '<p class="legend">Cards left to right in dependency order (a group named as a dependency stands for all its cards). Thick purple: the longest chain, '+crit.length+' cards ('+crit.map(esc).join(" → ")+'). Dashed outline: waits on a card that is not done. Faded: outside the current filters. Dropped cards are left out.</p>';
  h += '<div class="graphwrap">'+svg+'</div><h3>Waiting cards and the reason</h3><ul>';
  blocked.forEach(function(id){ var c = byId[id]; h += '<li><button class="link" data-card="'+esc(id)+'">'+esc(id)+'</button> '+esc(c.title)+' '+st(c.status)+' waits on '+
    c.blocked_by.map(function(d){ return '<button class="link" data-card="'+esc(d)+'">'+esc(d)+'</button> ('+esc(LABEL[byId[d].status]||"")+')'; }).join(", ")+'</li>'; });
  if(!blocked.length) h += '<li>None.</li>';
  return h + '</ul>';
}

// ---------- Gates ----------
function viewGates(){
  var h = '<p class="legend">Each phase closes with a gate. The list shows the cards the gate needs; a gate is passed only by a human, with <code>tools/log.py gate &lt;phase&gt; --actor human:&lt;role&gt;</code>, and the tool refuses while a required card is not done.</p><div class="gates">';
  D.phases.forEach(function(p){
    var g = p.gate, req = g.requires.filter(function(x){ return byId[x] && (S.examples || !byId[x].example); });
    var miss = req.filter(function(x){ return byId[x].status!=="done"; });
    h += '<section class="gatecard"><h3>'+esc(p.id)+' '+esc(p.title)+'</h3><div class="tag">'+(p.timebox&&p.timebox.months?'Months '+esc(p.timebox.months):'')+'</div>'+
      '<p>'+esc(g.text)+'</p><p>Gate: '+(g.status==="passed" ? '<span class="st done">Passed</span> by '+actor(g.decided_by)+' on '+esc(g.decided_on) : '<span class="st proposed">Open</span>')+'</p>'+
      '<p><strong>Missing: '+miss.length+' of '+req.length+'</strong>'+(g.explicit?'':' <span class="tag">(every card of the phase)</span>')+'</p><ul>';
    req.forEach(function(x){ var c = byId[x]; h += '<li>'+(c.status==="done"?"☑":"☐")+' <button class="link" data-card="'+esc(x)+'">'+esc(x)+'</button> '+esc(c.title)+badges(c)+' '+st(c.status)+'</li>'; });
    h += '</ul>';
    if(g.explicit){
      var other = leaves().filter(function(c){ return c.phase===p.id && req.indexOf(c.id)<0 && c.status!=="dropped" && (S.examples || !c.example); });
      if(other.length) h += '<p class="tag">Not required by this gate ('+other.length+'): '+other.map(function(c){ return '<button class="link" data-card="'+esc(c.id)+'">'+esc(c.id)+'</button>'; }).join(", ")+'</p>';
    }
    h += '</section>';
  });
  return h + '</div>';
}

// ---------- Table ----------
function viewTable(){
  var rows = leaves().filter(visible).filter(function(c){
    if(S.quick==="review" && c.status!=="needs-review") return false;
    if(S.quick==="waiting" && !(c.blocked_by && c.blocked_by.length && c.status!=="done" && c.status!=="dropped") && c.status!=="blocked") return false;
    if(S.quick==="running" && c.status!=="running") return false;
    if(S.q){ var q = S.q.toLowerCase(); var hay = [c.id,c.title,c.summary,c.question,c.track,c.phase,c.owner,c.parent&&byId[c.parent]?byId[c.parent].title:""].join(" ").toLowerCase(); if(hay.indexOf(q)<0) return false; }
    return true; });
  function last(c){ var hh = c.history||[]; return hh.length ? hh[hh.length-1].date : ""; }
  var key = S.sort, dir = S.dir;
  var val = {id:function(c){return c.id;}, title:function(c){return c.title;}, group:function(c){return c.parent||"";}, track:function(c){return c.track;},
    phase:function(c){return c.phase;}, status:function(c){return D.statuses.indexOf(c.status);}, autonomy:function(c){return c.autonomy||"";},
    owner:function(c){return c.owner||"";}, updated:last};
  rows.sort(function(a,b){ var x = val[key](a), y = val[key](b); return (x<y?-1:x>y?1:0)*dir || (a.id<b.id?-1:1); });
  var nr = leaves().filter(function(c){ return c.status==="needs-review" && (S.examples || !c.example); }).length;
  var h = '<div class="quick"><label>Search <input type="search" id="q" value="'+esc(S.q)+'" placeholder="id, title, text"></label>'+
    '<button data-quick="" aria-pressed="'+(!S.quick)+'">All</button><button data-quick="review" aria-pressed="'+(S.quick==="review")+'">Needs my review ('+nr+')</button>'+
    '<button data-quick="waiting" aria-pressed="'+(S.quick==="waiting")+'">Waiting or blocked</button><button data-quick="running" aria-pressed="'+(S.quick==="running")+'">Running</button></div>';
  var cols = [["id","ID",""],["title","Title",""],["group","Group","opt"],["track","Track","opt"],["phase","Phase",""],["status","Status",""],["autonomy","Autonomy","opt"],["owner","Owner","opt"],["updated","Last entry","opt"]];
  h += '<table><thead><tr>'+cols.map(function(c){ return '<th class="'+c[2]+'" aria-sort="'+(key===c[0]?(dir>0?"ascending":"descending"):"none")+'"><button data-sort="'+c[0]+'">'+c[1]+(key===c[0]?(dir>0?" ▲":" ▼"):"")+'</button></th>'; }).join("")+'</tr></thead><tbody>';
  rows.forEach(function(c){ h += '<tr class="row" data-card="'+esc(c.id)+'" tabindex="0"><td>'+esc(c.id)+'</td><td>'+esc(c.title)+badges(c)+'</td><td class="opt">'+esc(c.parent||"")+'</td><td class="opt">'+esc(c.track)+'</td><td>'+esc(c.phase)+'</td><td>'+st(c.status)+'</td><td class="opt">'+esc(c.autonomy||"")+'</td><td class="opt">'+(c.private?"":actor(c.owner))+'</td><td class="opt">'+esc(last(c))+'</td></tr>'; });
  if(!rows.length) h += '<tr><td colspan="9">No cards match.</td></tr>';
  return h + '</tbody></table>';
}

// ---------- Detail panel ----------
function detail(){
  var a = el("detail"), c = byId[S.card];
  if(!c){ a.hidden = true; a.innerHTML = ""; return; }
  var h = '<button class="close" data-act="close" aria-label="Close detail">Close ✕</button><div class="tag">'+esc(c.id)+(c.group?' · group':'')+'</div><h2>'+esc(c.title)+badges(c)+'</h2>';
  h += '<p>'+st(c.status)+(c.group?' <span class="tag">(derived from its cards)</span>':'')+'</p><p>'+esc(c.summary)+'</p>';
  var gs = groupsOf(c);
  h += '<dl>';
  if(c.phase){ var P = D.phases.filter(function(p){return p.id===c.phase;})[0]; h += '<dt>Phase</dt><dd>'+esc(c.phase)+(P?' '+esc(P.title):'')+'</dd>'; }
  if(c.track){ var T = D.tracks.filter(function(t){return t.id===c.track;})[0]; h += '<dt>Track</dt><dd>'+esc(T?T.title:c.track)+'</dd>'; }
  if(gs.length) h += '<dt>Group</dt><dd>'+gs.slice().reverse().map(function(g){ return esc(g)+' '+esc(byId[g].title)+' <button class="link" data-rm="'+esc(g)+'">show in Roadmap</button> · <button class="link" data-work="'+esc(g)+'">its work</button>'; }).join('<br>')+'</dd>';
  if(!c.group && !c.private){ h += '<dt>Owner</dt><dd>'+actor(c.owner)+'</dd><dt>Autonomy</dt><dd>'+esc(c.autonomy)+(c.autonomy==="check-in"?' (a human starts it and accepts it)':' (an agent may start it; a human accepts it)')+'</dd>'; }
  h += '</dl>';
  if(c.group){
    h += '<h3>Progress</h3><p>'+prog(c.progress)+'</p><p>Owners: '+ownerMix(c)+'</p>';
    h += '<h3>Cards</h3>'+c.children.map(function(k){ return byId[k] ? chip(byId[k]) : ''; }).join("");
    h += depsLine(c)+'<p><button class="link" data-work="'+esc(c.id)+'">Open this group in Work</button></p>';
    a.innerHTML = h; a.hidden = false; return;
  }
  h += '<h3>Depends on</h3>';
  if(c.eff_deps && c.eff_deps.length){ h += '<ul>'+c.eff_deps.map(function(d){ var x = byId[d]; var bad = x && x.status!=="done";
      return '<li'+(bad?' class="ev-bad"':'')+'><button class="link" data-card="'+esc(d)+'">'+esc(d)+'</button> '+esc(x?x.title:"")+' '+(x?st(x.status):"")+(bad?' — not done, blocks this card':'')+'</li>'; }).join("")+'</ul>'; }
  else h += '<p class="tag">Nothing.</p>';
  h += '<h3>Needed by</h3>'+((c.dependents&&c.dependents.length) ? '<ul>'+c.dependents.map(function(d){ return '<li><button class="link" data-card="'+esc(d)+'">'+esc(d)+'</button> '+esc(byId[d]?byId[d].title:"")+'</li>'; }).join("")+'</ul>' : '<p class="tag">Nothing.</p>');
  if(c.private){
    h += '<h3>Details</h3><p class="redacted">This card uses private data. The board shows only its title, status, summary, and place in the plan. Details stay in the approved environment.</p>';
    a.innerHTML = h; a.hidden = false; return;
  }
  h += '<h3>Question</h3><p>'+esc(c.question)+'</p>';
  var pr = c.protocol || {};
  h += '<h3>Protocol</h3>'+(pr.success ? '<dl><dt>Success</dt><dd>'+esc(pr.success)+'</dd><dt>Tolerance</dt><dd>'+esc(pr.tolerance||"not set")+'</dd><dt>Fixed</dt><dd>'+(pr.fixed_on ? esc(pr.fixed_on)+' by '+actor(pr.fixed_by)+' <span class="tag">sha '+esc(c.protocol_sha)+'</span>' : '<span class="ev-bad">not fixed yet: the card cannot run</span>')+'</dd></dl>' : '<p class="ev-bad">No protocol yet: the card cannot run.</p>');
  if(c.notes) h += '<h3>Notes</h3><p>'+esc(c.notes)+'</p>';
  h += '<h3>Evidence</h3>'+((c.evidence&&c.evidence.length) ? '<ul>'+c.evidence.map(function(e){
      var kind = {lecture:"lecture claim",dossier:"dossier paragraph",doc:"project document",run:"run record"}[e.kind] || "link";
      var txt = '<code>'+esc(e.link)+'</code>';
      return '<li><span class="tag">'+kind+':</span> '+(e.href ? '<a href="'+esc(e.href)+'">'+txt+'</a>' : txt)+(e.ok===null?' <span class="tag">(source not in this copy)</span>':e.ok?'':' <span class="ev-bad">not resolved: '+esc(e.detail)+'</span>')+'</li>'; }).join("")+'</ul>' : '<p class="tag">None yet.</p>');
  if(c.outputs && c.outputs.length) h += '<h3>Outputs</h3><ul>'+c.outputs.map(function(o){ return '<li><code>'+esc(o)+'</code></li>'; }).join("")+'</ul>';
  h += '<h3>Run records</h3>';
  if(c.runs && c.runs.length){ c.runs.forEach(function(r){ var R = D.runs[r]; if(!R) return;
      h += '<div class="gblock"><strong>'+esc(r)+'</strong> '+esc(R.date)+' '+actor(R.actor)+' <span class="pill">'+esc(R.outcome)+'</span>'+(R.example?' <span class="badge example">EXAMPLE</span>':'');
      h += '<dl><dt>Environment</dt><dd>'+esc(R.environment&&R.environment.description||JSON.stringify(R.environment))+'</dd><dt>Code</dt><dd>'+esc(R.code&&R.code.ref)+' <span class="tag">'+esc(R.code&&R.code.hash)+'</span></dd><dt>Data</dt><dd>'+esc(R.data&&R.data.ref)+' <span class="tag">'+esc(R.data&&R.data.hash)+'</span></dd><dt>Protocol</dt><dd><span class="tag">sha '+esc(R.protocol_sha)+(R.protocol_sha===c.protocol_sha?' (matches the card)':' (differs from the card)')+'</span></dd><dt>Report</dt><dd><code>'+esc(R.report)+'</code></dd></dl>';
      if(R.numbers && R.numbers.length) h += '<table><thead><tr><th>Quantity</th><th>Value</th><th>Published</th><th>Within</th></tr></thead><tbody>'+R.numbers.map(function(n){ return '<tr><td>'+esc(n.name)+'</td><td>'+esc(n.value)+' '+esc(n.unit||"")+'</td><td>'+esc(n.published==null?"—":n.published)+'</td><td>'+(n.within_tolerance===true?"yes":n.within_tolerance===false?"no":"—")+'</td></tr>'; }).join("")+'</tbody></table>';
      h += '<p><strong>Failures</strong></p>'+((R.failures&&R.failures.length)?'<ul>'+R.failures.map(function(f){return '<li>'+esc(f)+'</li>';}).join("")+'</ul>':'<p class="tag">None recorded.</p>');
      h += '<p><strong>Negative results</strong></p>'+((R.negative_results&&R.negative_results.length)?'<ul>'+R.negative_results.map(function(f){return '<li>'+esc(f)+'</li>';}).join("")+'</ul>':'<p class="tag">None recorded.</p>');
      if(R.supports && R.supports.length) h += '<p><strong>Supports</strong></p><ul>'+R.supports.map(function(s){ return '<li><code>'+esc(s.link)+'</code>'+(s.ok===null?'':s.ok?'':' <span class="ev-bad">not resolved</span>')+'</li>'; }).join("")+'</ul>';
      h += '</div>'; }); }
  else h += '<p class="tag">None yet.</p>';
  h += '<h3>History</h3><table class="hist"><thead><tr><th>Date</th><th>Who</th><th>Change</th></tr></thead><tbody>'+(c.history||[]).map(function(e){
    var ch = e.from_status===e.to_status ? '<span class="tag">note</span>' : (e.from_status ? st(e.from_status)+' → ' : 'created → ')+st(e.to_status);
    return '<tr><td class="nowrap">'+esc(e.date)+'</td><td>'+actor(e.actor)+'</td><td>'+ch+'<div>'+esc(e.note)+'</div>'+(e.accepts?'<div class="tag">accepts '+e.accepts.map(esc).join(", ")+'</div>':'')+(e.protocol_sha?'<div class="tag">protocol sha '+esc(e.protocol_sha)+'</div>':'')+'</td></tr>'; }).join("")+'</tbody></table>';
  a.innerHTML = h; a.hidden = false;
}

// ---------- render and events ----------
function render(){
  header(); filters();
  var m = el("main");
  m.innerHTML = {roadmap:viewRoadmap, work:viewWork, graph:viewGraph, gates:viewGates, table:viewTable}[S.view]();
  detail(); writeHash();
  document.documentElement.setAttribute("data-rendered", S.view + (S.mode==="map" && S.view==="roadmap" ? "-map" : ""));
  document.documentElement.setAttribute("data-width", String(document.documentElement.scrollWidth));
  if(S.hl){ var t = document.querySelector('[id^="g-'+S.hl+'-"]'); if(t && t.scrollIntoView) t.scrollIntoView({block:"center"}); }
}
document.addEventListener("click", function(ev){
  var t = ev.target.closest("[data-view],[data-card],[data-work],[data-rm],[data-mode],[data-act],[data-sort],[data-quick]");
  if(!t) return;
  if(t.hasAttribute("data-view")){ S.view = t.getAttribute("data-view"); S.hl = ""; render(); return; }
  if(t.hasAttribute("data-work")){ S.view = "work"; S.group = t.getAttribute("data-work"); S.card = ""; S.hl = ""; render(); return; }
  if(t.hasAttribute("data-rm")){ S.view = "roadmap"; S.mode = "groups"; S.hl = topGroup(byId[t.getAttribute("data-rm")]) || t.getAttribute("data-rm"); S.group = ""; S.phase = ""; render(); return; }
  if(t.hasAttribute("data-mode")){ S.mode = t.getAttribute("data-mode"); render(); return; }
  if(t.hasAttribute("data-sort")){ var k = t.getAttribute("data-sort"); if(S.sort===k) S.dir = -S.dir; else { S.sort = k; S.dir = 1; } render(); return; }
  if(t.hasAttribute("data-quick")){ S.quick = t.getAttribute("data-quick"); render(); return; }
  if(t.hasAttribute("data-act")){ var a = t.getAttribute("data-act");
    if(a==="close"){ S.card = ""; } else if(a==="reset"){ S.track=S.phase=S.group=S.owner=S.autonomy=S.q=S.quick=""; S.examples = true; } else if(a==="cleargroup"){ S.group = ""; }
    render(); return; }
  if(t.hasAttribute("data-card")){ S.card = t.getAttribute("data-card"); render(); var d = el("detail"); if(d && d.focus){ d.setAttribute("tabindex","-1"); d.focus(); } }
});
document.addEventListener("change", function(ev){
  var f = ev.target.getAttribute("data-f"); if(!f) return;
  S[f] = ev.target.type==="checkbox" ? ev.target.checked : ev.target.value; render();
});
document.addEventListener("input", function(ev){
  if(ev.target.id==="q"){ S.q = ev.target.value; var pos = ev.target.selectionStart; render(); var q = el("q"); if(q){ q.focus(); try{ q.setSelectionRange(pos,pos); }catch(e){} } }
});
document.addEventListener("keydown", function(ev){
  if(ev.key==="Escape" && S.card){ S.card = ""; render(); return; }
  if(ev.key==="Enter" || ev.key===" "){ var t = ev.target; if(t && t.getAttribute && t.getAttribute("data-card") && t.tagName!=="BUTTON"){ ev.preventDefault(); S.card = t.getAttribute("data-card"); render(); } }
});
readHash(); render();
})();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    sys.exit(main())
