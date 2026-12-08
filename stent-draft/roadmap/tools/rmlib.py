"""Shared library of the roadmap tools: YAML input and output, loading, derived state, and the validation rules.

Portable on purpose: standard library only. PyYAML is used when it can be imported; otherwise a small built-in reader
handles the subset of YAML these files use (block mappings and lists, flow lists and maps, quoted and plain scalars,
literal and folded block scalars, comments). Every file the tools write uses the same canonical subset, so the two
readers give the same result (checked by validate.py --selftest).

Used by validate.py, board.py, new_card.py and log.py. Deterministic; no network.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import re
from pathlib import Path

ROADMAP = Path(__file__).resolve().parent.parent          # the roadmap folder (tools/..)

try:                                                       # optional
    import yaml as _pyyaml                                 # type: ignore
except Exception:                                          # pragma: no cover
    _pyyaml = None

# ---------------------------------------------------------------------------------------------------------------
# Vocabulary (mirrors schema.yaml; validate.py --selftest checks that the two agree)

STATUSES = ["proposed", "ready", "running", "needs-review", "done", "blocked", "dropped"]
AUTONOMY = ["unattended", "check-in"]
OUTCOMES = ["reproduced", "not-reproduced", "inconclusive", "failed"]
GATE_STATUSES = ["open", "passed"]
FORWARD = {("proposed", "ready"), ("ready", "running"), ("running", "needs-review"), ("needs-review", "done"),
           ("ready", "proposed"), ("needs-review", "running")}
CARD_ID = re.compile(r"^C-\d{3}$")
RUN_ID = re.compile(r"^R-\d{3}$")
PHASE_ID = re.compile(r"^P\d+$")
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
CARD_KEYS = ["id", "title", "summary", "group", "parent", "track", "phase", "status", "autonomy", "owner", "depends_on",
             "question", "protocol", "evidence", "outputs", "private_data", "example", "notes", "history"]
GROUP_FORBIDDEN = ["status", "autonomy", "protocol", "history"]
RUN_KEYS = ["id", "card", "date", "actor", "environment", "code", "data", "protocol_sha", "protocol", "outcome",
            "numbers", "report", "failures", "negative_results", "supports", "notes", "example"]
HISTORY_KEYS = ["date", "actor", "from_status", "to_status", "note", "protocol_sha", "accepts"]


# ---------------------------------------------------------------------------------------------------------------
# YAML: reader

class YamlError(ValueError):
    pass


def _strip_comment(s: str) -> str:
    out, q = [], None
    for i, ch in enumerate(s):
        if q:
            out.append(ch)
            if ch == q and not (q == '"' and i and s[i - 1] == "\\"):
                q = None
            continue
        if ch in "\"'" and (i == 0 or s[i - 1] in " [{,:-"):
            q = ch
        elif ch == "#" and (i == 0 or s[i - 1] in " \t"):
            break
        out.append(ch)
    return "".join(out).rstrip()


_INT = re.compile(r"^[-+]?\d+$")
_FLOAT = re.compile(r"^[-+]?(\d+\.\d*|\.\d+|\d+)([eE][-+]?\d+)?$")


def _scalar(tok: str):
    t = tok.strip()
    if t == "":
        return None
    if t[0] == '"':
        if not t.endswith('"') or len(t) < 2:
            raise YamlError(f"unterminated double-quoted string: {t}")
        try:
            return json.loads(t)
        except json.JSONDecodeError:
            return t[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    if t[0] == "'":
        if not t.endswith("'") or len(t) < 2:
            raise YamlError(f"unterminated single-quoted string: {t}")
        return t[1:-1].replace("''", "'")
    if t[0] in "[{":
        val, rest = _flow(t, 0)
        if t[rest:].strip():
            raise YamlError(f"text after a flow collection: {t}")
        return val
    if t in ("null", "~", "Null", "NULL"):
        return None
    if t in ("true", "True", "TRUE"):
        return True
    if t in ("false", "False", "FALSE"):
        return False
    if _INT.match(t):
        return int(t)
    if _FLOAT.match(t) and any(c in t for c in ".eE"):
        return float(t)
    return t


def _flow(s: str, i: int):
    """Parse a flow list or map starting at s[i]; return (value, index after it)."""
    opener = s[i]
    closer = "]" if opener == "[" else "}"
    items, i = [], i + 1
    buf, q, depth = "", None, 0
    parts = []
    while i < len(s):
        ch = s[i]
        if q:
            buf += ch
            if ch == q and s[i - 1] != "\\":
                q = None
        elif ch in "\"'":
            q = ch
            buf += ch
        elif ch in "[{":
            depth += 1
            buf += ch
        elif ch in "]}" and depth:
            depth -= 1
            buf += ch
        elif ch == closer and depth == 0:
            if buf.strip():
                parts.append(buf)
            i += 1
            break
        elif ch == "," and depth == 0:
            parts.append(buf)
            buf = ""
        else:
            buf += ch
        i += 1
    else:
        raise YamlError(f"unterminated flow collection: {s}")
    if opener == "[":
        return [_scalar(p) for p in parts], i
    out = {}
    for p in parts:
        k, sep, v = p.partition(":")
        if not sep:
            raise YamlError(f"flow map entry without ':': {p}")
        out[_scalar(k)] = _scalar(v)
    return out, i


def _balanced(s: str) -> bool:
    depth, q = 0, None
    for i, ch in enumerate(s):
        if q:
            if ch == q and s[i - 1] != "\\":
                q = None
        elif ch in "\"'" and (i == 0 or s[i - 1] in " [{,:"):
            q = ch
        elif ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
    return depth <= 0


_KEY = re.compile(r'^("(?:[^"\\]|\\.)*"|\'[^\']*\'|[^\s#\'"\[\]{},][^:#]*?)\s*:(?:\s+(.*)|$)')


class _Reader:
    def __init__(self, text: str):
        self.raw = text.replace("\t", "    ").splitlines()
        self.lines = []                                     # (lineno, indent, content) without comments and blanks
        for n, r in enumerate(self.raw):
            c = _strip_comment(r)
            if c.strip() == "" or c.strip() in ("---", "..."):
                self.lines.append(None)
                continue
            self.lines.append((n, len(c) - len(c.lstrip(" ")), c.strip()))
        self.i = 0

    def _next(self):
        while self.i < len(self.lines) and self.lines[self.i] is None:
            self.i += 1
        return self.lines[self.i] if self.i < len(self.lines) else None

    def parse(self):
        first = self._next()
        if first is None:
            return None
        val = self._block(first[1])
        if self._next() is not None:
            n = self._next()[0]
            raise YamlError(f"line {n + 1}: unexpected indentation or content")
        return val

    def _block(self, indent):
        ln = self._next()
        if ln is None:
            return None
        if ln[2] == "-" or ln[2].startswith("- "):
            return self._list(ln[1])
        if _KEY.match(ln[2]):
            return self._map(ln[1])
        self.i += 1
        return _scalar(ln[2])

    def _list(self, indent):
        out = []
        while True:
            ln = self._next()
            if ln is None or ln[1] < indent:
                return out
            if ln[1] > indent:
                raise YamlError(f"line {ln[0] + 1}: bad indentation in a list")
            if not (ln[2] == "-" or ln[2].startswith("- ")):
                return out
            rest = ln[2][1:].lstrip()
            if rest == "":
                self.i += 1
                nxt = self._next()
                out.append(self._block(nxt[1]) if nxt and nxt[1] > indent else None)
                continue
            inner = indent + (len(ln[2]) - len(rest))
            if _KEY.match(rest) and not rest.startswith(("[", "{", '"', "'")) or (
                    rest[0] in "\"'" and _KEY.match(rest)):
                self.lines[self.i] = (ln[0], inner, rest)        # the item is a mapping starting on this line
                out.append(self._map(inner))
            elif rest.startswith(("|", ">")):
                self.i += 1
                out.append(self._blockscalar(rest, indent))
            else:
                self.i += 1
                out.append(_scalar(rest))

    def _map(self, indent):
        out = {}
        while True:
            ln = self._next()
            if ln is None or ln[1] < indent:
                return out
            if ln[1] > indent:
                raise YamlError(f"line {ln[0] + 1}: bad indentation in a mapping")
            m = _KEY.match(ln[2])
            if not m or ln[2].startswith("- "):
                return out
            key = _scalar(m.group(1)) if m.group(1)[0] in "\"'" else m.group(1).strip()
            rest = (m.group(2) or "").strip()
            if key in out:
                raise YamlError(f"line {ln[0] + 1}: duplicate key {key!r}")
            self.i += 1
            if rest == "":
                nxt = self._next()
                if nxt and (nxt[1] > indent or (nxt[1] == indent and (nxt[2] == "-" or nxt[2].startswith("- ")))):
                    out[key] = self._block(nxt[1])
                else:
                    out[key] = None
            elif rest[0] in "|>":
                out[key] = self._blockscalar(rest, indent)
            elif rest[0] in "[{":
                val = rest
                while not _balanced(val):                     # flow collection over several lines
                    nxt = self._next()
                    if nxt is None:
                        raise YamlError(f"line {ln[0] + 1}: unterminated flow collection")
                    val += " " + nxt[2]
                    self.i += 1
                out[key] = _scalar(val)
            else:
                val = rest
                while True:                                   # plain multi-line scalar continuation
                    nxt = self._next()
                    if nxt and nxt[1] > indent and rest[0] not in "\"'[{" and not _KEY.match(nxt[2]) \
                            and not nxt[2].startswith("- "):
                        val += " " + nxt[2]
                        self.i += 1
                    else:
                        break
                out[key] = _scalar(val)

    def _blockscalar(self, header, indent):
        style, chomp = header[0], ""
        if len(header) > 1 and header[1] in "+-":
            chomp = header[1]
        start = self.lines[self.i - 1][0] + 1 if self.i else 0
        body, n = [], start
        while n < len(self.raw):
            r = self.raw[n]
            if r.strip() == "":
                body.append("")
                n += 1
                continue
            if len(r) - len(r.lstrip(" ")) <= indent:
                break
            body.append(r)
            n += 1
        while self.i < len(self.lines) and (self.lines[self.i] is None or self.lines[self.i][0] < n):
            self.i += 1
        ind = min((len(b) - len(b.lstrip(" ")) for b in body if b.strip()), default=0)
        body = [b[ind:] for b in body]
        while body and body[-1] == "":
            body.pop()
        if style == "|":
            text = "\n".join(body)
        else:
            paras, cur = [], []
            for b in body:
                if b == "":
                    paras.append(" ".join(cur))
                    cur = []
                else:
                    cur.append(b)
            paras.append(" ".join(cur))
            text = "\n".join(paras)
        return text if chomp == "-" else text + "\n"


def _norm(v):
    if isinstance(v, (_dt.date, _dt.datetime)):
        return v.isoformat()[:10]
    if isinstance(v, dict):
        return {str(k): _norm(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_norm(x) for x in v]
    return v


def loads(text: str, engine: str = "auto"):
    if engine == "pyyaml" or (engine == "auto" and _pyyaml is not None):
        return _norm(_pyyaml.safe_load(text))
    return _norm(_Reader(text).parse())


def load(path: Path, engine: str = "auto"):
    return loads(Path(path).read_text(encoding="utf-8"), engine)


# ---------------------------------------------------------------------------------------------------------------
# YAML: writer (canonical subset)

_NEEDS_QUOTE = re.compile(r"""^[\s\-?:,\[\]{}#&*!|>'"%@`]|: | #|:$|\s$""")
_SPECIAL = re.compile(r"^(null|Null|NULL|~|true|True|TRUE|false|False|FALSE|yes|no|on|off|Yes|No|On|Off|y|n)$")


def _fmt_scalar(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    s = str(v)
    if s == "" or _NEEDS_QUOTE.search(s) or _SPECIAL.match(s) or _INT.match(s) or _FLOAT.match(s) \
            or any(c in s for c in "\"\\") or not s.isprintable():
        return json.dumps(s, ensure_ascii=False)
    return s


def _emit(v, indent: int, out: list):
    pad = " " * indent
    if isinstance(v, dict):
        for k, x in v.items():
            key = _fmt_scalar(k)
            if isinstance(x, dict) and x:
                out.append(f"{pad}{key}:")
                _emit(x, indent + 2, out)
            elif isinstance(x, list) and x:
                out.append(f"{pad}{key}:")
                _emit(x, indent + 2, out)
            elif isinstance(x, list):
                out.append(f"{pad}{key}: []")
            elif isinstance(x, dict):
                out.append(f"{pad}{key}: {{}}")
            elif isinstance(x, str) and "\n" in x.rstrip("\n"):
                out.append(f"{pad}{key}: |" + ("" if x.endswith("\n") else "-"))
                for line in x.rstrip("\n").split("\n"):
                    out.append(f"{pad}  {line}" if line else "")
            else:
                out.append(f"{pad}{key}: {_fmt_scalar(x)}")
    elif isinstance(v, list):
        for x in v:
            if isinstance(x, dict) and x:
                sub = []
                _emit(x, indent + 2, sub)
                sub[0] = f"{pad}- " + sub[0][indent + 2:]
                out.extend(sub)
            elif isinstance(x, list) and x:
                out.append(f"{pad}-")
                _emit(x, indent + 2, out)
            else:
                out.append(f"{pad}- {_fmt_scalar(x) if not isinstance(x, (list, dict)) else json.dumps(x)}")
    else:
        out.append(pad + _fmt_scalar(v))


def dumps(obj, header: str = "") -> str:
    out: list = []
    _emit(obj, 0, out)
    head = "".join(f"# {h}\n" if h else "#\n" for h in header.splitlines()) if header else ""
    return head + "\n".join(out) + "\n"


def ordered(d: dict, keys: list) -> dict:
    o = {k: d[k] for k in keys if k in d}
    o.update({k: v for k, v in d.items() if k not in o})
    return o


# ---------------------------------------------------------------------------------------------------------------
# Loading

class Issue:
    def __init__(self, level, code, where, msg):
        self.level, self.code, self.where, self.msg = level, code, where, msg

    def __str__(self):
        return f"{'ERROR' if self.level == 'E' else 'warning'} {self.code} {self.where}: {self.msg}"


def config():
    c = load(ROADMAP / "roadmap.yaml") or {}
    proj = (ROADMAP / c.get("project_root", "..")).resolve()
    lectures = proj / c.get("lectures", "lectures")
    roots = []
    pj = proj / "project.yaml"
    if pj.exists():
        p = load(pj) or {}
        for d in [p.get("dossiers", "dossiers")] + list(p.get("borrow_dossiers") or []):
            roots.append((proj / d).resolve())
    for d in c.get("extra_dossier_roots") or []:
        roots.append((proj / d).resolve())
    form_only = str(c.get("evidence_check", "resolve")) == "form"
    return {"project": proj, "lectures": lectures, "dossier_roots": roots, "raw": c, "form_only": form_only}


class Roadmap:
    """Everything the rules and the board need: tracks, phases, actors, cards and runs of one root."""

    def __init__(self, root: Path | None = None, engine: str = "auto"):
        self.root = Path(root).resolve() if root else ROADMAP
        self.is_main = self.root == ROADMAP
        self.engine = engine
        self.issues: list[Issue] = []
        self.cfg = config()

        def pick(name):
            p = self.root / name
            return p if p.exists() else ROADMAP / name

        self.tracks_file, self.phases_file, self.actors_file = pick("tracks.yaml"), pick("phases.yaml"), pick(
            "actors.yaml")
        self.tracks = (self._load(self.tracks_file) or {}).get("tracks") or []
        self.phases = (self._load(self.phases_file) or {}).get("phases") or []
        self.actors = {a["id"]: a for a in ((self._load(self.actors_file) or {}).get("actors") or [])
                       if isinstance(a, dict) and "id" in a}
        self.cards, self.card_files, self.runs, self.run_files = {}, {}, {}, {}
        for f in sorted((self.root / "cards").glob("*.yaml")):
            d = self._load(f)
            if not isinstance(d, dict):
                if d is not None or f.read_text().strip():
                    self.err("E-YAML", f.name, "not a mapping")
                continue
            cid = str(d.get("id", ""))
            if cid in self.cards:
                self.err("E-DUP", cid, f"id used by both {self.card_files[cid].name} and {f.name}")
                continue
            self.cards[cid], self.card_files[cid] = d, f
        for f in sorted((self.root / "runs").glob("*.yaml")):
            d = self._load(f)
            if not isinstance(d, dict):
                continue
            rid = str(d.get("id", ""))
            if rid in self.runs:
                self.err("E-DUP", rid, f"id used by both {self.run_files[rid].name} and {f.name}")
                continue
            self.runs[rid], self.run_files[rid] = d, f

    def _load(self, f):
        try:
            return load(f, self.engine)
        except Exception as e:                               # parse errors become issues
            self.err("E-YAML", f.name, f"cannot read: {e}")
            return None

    def err(self, code, where, msg):
        self.issues.append(Issue("E", code, where, msg))

    def warn(self, code, where, msg):
        self.issues.append(Issue("W", code, where, msg))

    # ----- structure -------------------------------------------------------------------------------------------
    def children(self, cid):
        return sorted(k for k, c in self.cards.items() if c.get("parent") == cid)

    def is_group(self, cid):
        """A card with children is a group; 'group: true' declares one before its first child exists."""
        return bool(self.children(cid)) or bool(self.cards.get(cid, {}).get("group"))

    def leaves_under(self, cid, seen=None):
        seen = seen or set()
        if cid in seen:
            return []
        seen.add(cid)
        ch = self.children(cid)
        if not ch:
            return [cid]
        out = []
        for k in ch:
            out += self.leaves_under(k, seen)
        return out

    def ancestors(self, cid):
        out, cur, seen = [], self.cards.get(cid, {}).get("parent"), set()
        while cur and cur in self.cards and cur not in seen:
            out.append(cur)
            seen.add(cur)
            cur = self.cards[cur].get("parent")
        return out

    def leaf_ids(self):
        return [k for k in sorted(self.cards) if not self.is_group(k)]

    def group_ids(self):
        return [k for k in sorted(self.cards) if self.is_group(k)]

    def effective_deps(self, cid):
        """Own depends_on plus those of the ancestors; a group named as a dependency stands for its leaves."""
        raw = list(self.cards.get(cid, {}).get("depends_on") or [])
        for a in self.ancestors(cid):
            raw += list(self.cards[a].get("depends_on") or [])
        out = []
        for d in raw:
            if d in self.cards:
                for leaf in self.leaves_under(d):
                    if leaf != cid and leaf not in out:
                        out.append(leaf)
        return out

    def status(self, cid):
        if self.is_group(cid):
            return self.group_state(cid)["status"]
        return self.cards.get(cid, {}).get("status")

    def group_state(self, cid):
        leaves = self.leaves_under(cid)
        st = [self.cards[x].get("status") for x in leaves if x in self.cards]
        live = [s for s in st if s != "dropped"]
        done = sum(1 for s in live if s == "done")
        if not live:
            status = "dropped" if st else "proposed"
        elif done == len(live):
            status = "done"
        elif any(s in ("running", "needs-review", "done") for s in live):
            status = "running"
        elif any(s == "blocked" for s in live):
            status = "blocked"
        elif any(s == "ready" for s in live):
            status = "ready"
        else:
            status = "proposed"
        return {"status": status, "done": done, "total": len(live), "leaves": leaves}

    def blocked_by(self, cid):
        if self.status(cid) in ("done", "dropped"):
            return []
        return [d for d in self.effective_deps(cid) if self.status(d) not in ("done",)]

    def actor_kind(self, actor):
        if not isinstance(actor, str):
            return None
        if actor == "unassigned":
            return "unassigned"
        k = actor.split(":", 1)[0]
        return k if k in ("human", "agent") else None

    def runs_for(self, cid):
        return sorted(k for k, r in self.runs.items() if r.get("card") == cid)

    def gate_requires(self, ph):
        """Cards a gate needs done. gate.requires names a subset (cards or groups; a group stands for its cards);
        empty or absent means every card of the phase. Dropped cards and unknown ids are never required."""
        g = ph.get("gate") or {}
        if g.get("requires"):
            out = []
            for r in g["requires"]:
                if r not in self.cards:
                    continue
                for k in (self.group_state(r)["leaves"] if self.is_group(r) else [r]):
                    if k not in out and self.cards[k].get("status") != "dropped":
                        out.append(k)
            return out
        return [k for k in self.leaf_ids() if self.cards[k].get("phase") == ph.get("id")
                and self.cards[k].get("status") != "dropped"]


def protocol_sha(protocol) -> str | None:
    if not isinstance(protocol, dict):
        return None
    payload = {k: str(protocol.get(k) or "").strip() for k in ("success", "tolerance")}
    if not payload["success"]:
        return None
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def protocol_fixed(protocol) -> bool:
    return isinstance(protocol, dict) and bool(str(protocol.get("success") or "").strip()) and bool(
        str(protocol.get("tolerance") or "").strip()) and bool(protocol.get("fixed_on")) and bool(
        protocol.get("fixed_by"))


_PATHLIKE = re.compile(r"(?:^|[\s(\"'`])((?:~|\.{1,2})?/[\w.\-/]+|[\w.\-]+(?:/[\w.\-]+)*\.(?:ya?ml|md|json|csv|nii|"
                       r"gz|dcm|vtk|vtp|vtu|stl|h5|npz|npy|txt|py|pdf|html|zip|tar)\b|[A-Za-z]:\\[^\s]+)")


def pathlike(s) -> list:
    return _PATHLIKE.findall(str(s or ""))


# ---------------------------------------------------------------------------------------------------------------
# Evidence links

LECTURE_LINK = re.compile(r"^(s\d+)#([\w.\-]+)/(.+)$")
DOSSIER_LINK = re.compile(r"^([A-Za-z0-9_.\-]+)#([A-Za-z0-9_.\-]+)$")
DOC_LINK = re.compile(r"^doc:([^#]+)(?:#(.+))?$")
RUN_LINK = re.compile(r"^run:(R-\d{3})$")


class Resolver:
    def __init__(self, rm: Roadmap):
        self.rm, self.cfg = rm, rm.cfg
        self._text_cache: dict = {}

    def lecture_dir(self, sid):
        hits = sorted(self.cfg["lectures"].glob(f"{sid}-*"))
        return hits[0] if hits else None

    def section_file(self, ldir, sec):
        sd = ldir / "sections"
        if (sd / f"{sec}.md").exists():
            return sd / f"{sec}.md"
        hits = sorted(sd.glob(f"{sec}*.md")) if sd.exists() else []
        return hits[0] if hits else None

    def text_file(self, tid):
        if tid in self._text_cache:
            return self._text_cache[tid]
        hit = None
        for r in self.cfg["dossier_roots"]:          # a root is a dossier folder (r/texts) or a folder of them (r/*/texts)
            cands = [r / "texts" / f"{tid}.md"] + sorted(r.glob(f"*/texts/{tid}.md"))
            hit = next((p for p in cands if p.exists()), None)
            if hit:
                break
        self._text_cache[tid] = hit
        return hit

    def kind(self, link):
        s = str(link)
        if RUN_LINK.match(s):
            return "run"
        if DOC_LINK.match(s):
            return "doc"
        if LECTURE_LINK.match(s):
            return "lecture"
        if DOSSIER_LINK.match(s):
            return "dossier"
        return None

    def resolve(self, link):
        """Return (kind, ok, detail, target_path or None)."""
        s = str(link)
        k = self.kind(s)
        if k is None:
            return None, False, "not a lecture claim (s1#section/key), dossier paragraph (textid#pid), doc: or run: link", None
        if k == "run":
            rid = RUN_LINK.match(s).group(1)
            return k, rid in self.rm.runs, "" if rid in self.rm.runs else f"no run record {rid}", None
        if self.cfg.get("form_only") and self.rm.is_main:     # fixtures keep full resolution (broken links must warn)
            return k, None, "form checked only: the lectures and dossiers are not in this copy", None
        if k == "doc":
            m = DOC_LINK.match(s)
            p = self.cfg["project"] / m.group(1)
            if not p.exists():
                return k, False, f"no file {m.group(1)} in the project", None
            anc = m.group(2)
            if anc:
                heads = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.startswith("#")]
                a = anc.lower().replace("-", " ")
                if not any(h.lstrip("# ").lower().startswith(a) or a in h.lower().replace("-", " ") for h in heads):
                    return k, False, f"no heading matching '{anc}' in {m.group(1)}", p
            return k, True, "", p
        if k == "lecture":
            sid, sec, key = LECTURE_LINK.match(s).groups()
            ld = self.lecture_dir(sid)
            if not ld:
                return k, False, f"no lecture folder {sid}-* (lecture not present here)", None
            sf = self.section_file(ld, sec)
            src = sf if sf else (ld / "note.md" if (ld / "note.md").exists() else None)
            if not src:
                return k, False, f"no section {sec} and no note.md in {ld.name}", None
            text = src.read_text(encoding="utf-8")
            attrs = re.findall(r'\{\.claim[^}]*?(?:src|k)="([^"]*)"', text) + re.findall(
                r'\{\.claim[^}]*?\bk="([^"]*)"', text)
            if not any(key in a for a in attrs):
                return k, False, f"no claim span with key '{key}' in {ld.name}/{src.relative_to(ld)}", src
            return k, True, "", src
        tid, pid = DOSSIER_LINK.match(s).groups()
        tf = self.text_file(tid)
        if not tf:
            return k, False, f"no dossier text {tid} in the project's dossier roots", None
        body = tf.read_text(encoding="utf-8")
        if f"[{pid}]" not in body:
            return k, False, f"no paragraph id [{pid}] in {tid}", tf
        return k, True, "", tf


# ---------------------------------------------------------------------------------------------------------------
# Rules

def _date_ok(d):
    return isinstance(d, str) and bool(DATE.match(d))


def check(rm: Roadmap, stale_days: int | None = None, today: str | None = None, resolve_links: bool = True):
    """Append every issue to rm.issues and return them."""
    res = Resolver(rm)
    track_ids = [t.get("id") for t in rm.tracks if isinstance(t, dict)]
    phase_ids = [p.get("id") for p in rm.phases if isinstance(p, dict)]
    phase_index = {p: i for i, p in enumerate(phase_ids)}

    for tid in set(t for t in track_ids if track_ids.count(t) > 1):
        rm.err("E-DUP", "tracks.yaml", f"track id {tid} used twice")
    for pid in set(p for p in phase_ids if phase_ids.count(p) > 1):
        rm.err("E-DUP", "phases.yaml", f"phase id {pid} used twice")
    for aid, a in rm.actors.items():
        if rm.actor_kind(aid) not in ("human", "agent") or a.get("kind") != rm.actor_kind(aid):
            rm.err("E-ACTOR", "actors.yaml", f"actor {aid} must start with 'human:' or 'agent:' and state the same kind")

    def known_actor(where, a, field):
        if a not in rm.actors:
            rm.err("E-ACTOR", where, f"{field} '{a}' is not listed in actors.yaml (use human:<role> or agent:<role>)")
            return False
        return True

    # ----- cards --------------------------------------------------------------------------------------------------
    for cid, c in rm.cards.items():
        f = rm.card_files[cid]
        if not CARD_ID.match(cid):
            rm.err("E-ID", cid or f.name, f"card id must look like C-014 (three digits), found '{cid}'")
        elif f.stem != cid:
            rm.err("E-ID", cid, f"file name {f.name} does not match the id")
        for k in c:
            if k not in CARD_KEYS:
                rm.warn("W-KEY", cid, f"unknown field '{k}'")
        if rm.is_main and c.get("example"):
            rm.err("E-EXAMPLE", cid, "example fixtures belong in examples/, not in cards/")
        for k in ("title", "summary"):
            if not str(c.get(k) or "").strip():
                rm.err("E-FIELD", cid, f"'{k}' is required")
        group = rm.is_group(cid)
        par = c.get("parent")
        if par is not None:
            if par not in rm.cards:
                rm.err("E-PARENT-MISSING", cid, f"parent {par} does not exist")
            elif len(rm.ancestors(cid)) > 2 or (group and len(rm.ancestors(cid)) > 1):
                rm.err("E-NEST", cid, "groups may nest one level only (group > subgroup > card)")
        for d in c.get("depends_on") or []:
            if d == cid:
                rm.err("E-CYCLE", cid, "a card cannot depend on itself")
            elif d not in rm.cards:
                rm.err("E-DEP-MISSING", cid, f"depends_on {d} does not exist")
        if c.get("track") is not None and c.get("track") not in track_ids:
            rm.err("E-TRACK", cid, f"track '{c.get('track')}' is not in tracks.yaml ({', '.join(track_ids)})")
        if c.get("phase") is not None and c.get("phase") not in phase_ids:
            rm.err("E-PHASE", cid, f"phase '{c.get('phase')}' is not in phases.yaml ({', '.join(phase_ids)})")
        priv = bool(c.get("private_data"))
        if priv:
            for k in ("title", "summary"):
                if pathlike(c.get(k)):
                    rm.err("E-PRIVATE-PATH", cid,
                           f"private_data card shows a path in '{k}' ({pathlike(c.get(k))[0]}); the public board shows title and summary")
        for k, v in c.items():
            if k == "approved_by" or (isinstance(v, dict) and "approved_by" in v):
                val = v if k == "approved_by" else v.get("approved_by")
                if rm.actor_kind(val) != "human":
                    rm.err("E-APPROVED-BY", cid, f"approved_by is set to '{val}': only a human may approve")
        for i, h in enumerate(c.get("history") or []):
            if isinstance(h, dict) and "approved_by" in h and rm.actor_kind(h["approved_by"]) != "human":
                rm.err("E-APPROVED-BY", cid, f"history entry {i + 1}: approved_by '{h['approved_by']}' is not a human")

        if group:
            for k in GROUP_FORBIDDEN:
                if k in c:
                    rm.err("E-GROUP-STATUS", cid,
                           f"{cid} has children, so it is a group: its '{k}' is derived from the children and must not be typed")
            continue

        # leaf card
        for k in ("track", "phase", "status", "autonomy", "owner", "question", "history"):
            if c.get(k) in (None, "", []):
                rm.err("E-FIELD", cid, f"'{k}' is required on a card")
        st = c.get("status")
        if st is not None and st not in STATUSES:
            rm.err("E-STATUS", cid, f"status '{st}' is not one of {', '.join(STATUSES)}")
        if c.get("autonomy") is not None and c.get("autonomy") not in AUTONOMY:
            rm.err("E-AUTONOMY", cid, f"autonomy '{c.get('autonomy')}' is not one of {', '.join(AUTONOMY)}")
        own = c.get("owner")
        if own not in (None, "unassigned"):
            known_actor(cid, own, "owner")
        proto = c.get("protocol")
        if proto is not None and not isinstance(proto, dict):
            rm.err("E-PROTOCOL", cid, "protocol must be a mapping with success, tolerance, fixed_on, fixed_by")
            proto = None
        if isinstance(proto, dict) and proto.get("fixed_by"):
            known_actor(cid, proto["fixed_by"], "protocol.fixed_by")
        psha = protocol_sha(proto)

        hist = c.get("history") or []
        prev, prev_date, before_block, last_running = None, None, [], None
        for i, h in enumerate(hist):
            w = f"{cid} history {i + 1}"
            if not isinstance(h, dict):
                rm.err("E-HISTORY", w, "entry must be a mapping")
                continue
            for k in h:
                if k not in HISTORY_KEYS:
                    rm.warn("W-KEY", w, f"unknown field '{k}'")
            d, a, fr, to = h.get("date"), h.get("actor"), h.get("from_status"), h.get("to_status")
            if not _date_ok(d):
                rm.err("E-HISTORY-DATE", w, f"date '{d}' must be YYYY-MM-DD")
            elif prev_date and d < prev_date:
                rm.err("E-HISTORY-DATE", w, f"date {d} is earlier than the previous entry ({prev_date}); history is append-only")
            prev_date = d if _date_ok(d) else prev_date
            known_actor(w, a, "actor")
            kind = rm.actor_kind(a)
            if not str(h.get("note") or "").strip():
                rm.err("E-HISTORY", w, "every entry needs a note saying what happened")
            if i == 0:
                if fr is not None or to != "proposed":
                    rm.err("E-HISTORY-CHAIN", w, "the first entry must create the card: from_status null, to_status proposed")
            elif fr != prev:
                rm.err("E-HISTORY-CHAIN", w, f"from_status '{fr}' does not match the previous to_status '{prev}'")
            if to not in STATUSES:
                rm.err("E-STATUS", w, f"to_status '{to}' is not a status")
            if i > 0 and fr != to and to in STATUSES:
                legal = (fr, to) in FORWARD or to in ("blocked", "dropped") or (
                        fr == "blocked" and before_block and to == before_block[-1]) or (
                                fr == "dropped" and to == "proposed")
                if not legal:
                    rm.err("E-TRANSITION", w, f"illegal status change {fr} -> {to}; allowed: proposed -> ready -> running -> "
                                              "needs-review -> done, needs-review -> running, ready -> proposed, any -> blocked "
                                              "or dropped, blocked -> the status before the block")
                if fr == "dropped" and to == "proposed" and kind != "human":
                    rm.err("E-TRANSITION", w, "only a human can reopen a dropped card")
                if to == "blocked":
                    before_block.append(fr)
                if fr == "blocked" and before_block:
                    before_block.pop()
                if c.get("autonomy") == "check-in" and (fr, to) in (("proposed", "ready"), ("ready", "running")) \
                        and kind != "human":
                    rm.err("E-CHECKIN", w, f"check-in card: {fr} -> {to} must be done by a human, not '{a}'")
                if to == "running":
                    last_running = (i, h)
                    if not protocol_fixed(proto):
                        rm.err("E-PROTOCOL", w, "status running requires a fixed protocol (success, tolerance, fixed_on, fixed_by)")
                    elif _date_ok(d) and str(proto.get("fixed_on")) > d:
                        rm.err("E-PROTOCOL", w, f"protocol was fixed on {proto.get('fixed_on')}, after the run started ({d})")
                    if not h.get("protocol_sha"):
                        rm.err("E-PROTOCOL", w, "the entry that sets running must record protocol_sha (log.py does this)")
                if to == "done":
                    if kind != "human":
                        rm.err("E-AGENT-DONE", w, f"only a human can set done; actor is '{a}' ({kind or 'unknown kind'})")
                    acc = h.get("accepts") or []
                    if not acc:
                        rm.err("E-DONE-ACCEPT", w, "the done entry must list the run records it accepts (accepts: [R-...])")
                    for r in acc:
                        if r not in rm.runs or rm.runs[r].get("card") != cid:
                            rm.err("E-DONE-ACCEPT", w, f"accepted run {r} does not exist or belongs to another card")
            prev = to
        if hist and prev != st:
            rm.err("E-HISTORY-CHAIN", cid, f"status is '{st}' but the last history entry sets '{prev}'")
        if st in ("running", "needs-review", "done") and last_running:
            rec = last_running[1].get("protocol_sha")
            if rec and psha and rec != psha:
                rm.err("E-PROTOCOL-CHANGED", cid,
                       f"protocol changed after the run started (recorded {rec}, now {psha}); send the card back with a new entry")
        if st in ("running", "needs-review", "done"):
            for d in rm.effective_deps(cid):
                if rm.status(d) != "done":
                    rm.err("E-DEP-NOT-DONE", cid, f"is {st} but depends on {d}, which is {rm.status(d)}")
            pi = phase_index.get(c.get("phase"), 0)
            for p in rm.phases[:pi]:
                if (p.get("gate") or {}).get("status") != "passed":
                    rm.warn("W-PHASE-GATE", cid, f"is {st} in {c.get('phase')} while the gate of {p.get('id')} is open")
        if st == "done":
            ok_runs = [r for r in rm.runs_for(cid) if rm.runs[r].get("outcome") in OUTCOMES]
            if not ok_runs:
                rm.err("E-DONE-RUN", cid, "status done requires at least one run record with an outcome")
            last_done = [h for h in hist if isinstance(h, dict) and h.get("to_status") == "done"]
            if last_done and rm.actor_kind(last_done[-1].get("actor")) != "human":
                rm.err("E-AGENT-DONE", cid, "the last entry that sets done must have a human actor")
        if resolve_links:
            for link in c.get("evidence") or []:
                k, ok, detail, _ = res.resolve(link)
                if k is None:
                    rm.err("E-EVIDENCE-FORMAT", cid, f"evidence '{link}': {detail}")
                elif ok is False:
                    rm.warn("W-EVIDENCE", cid, f"evidence '{link}' not resolved: {detail}")
        for o in c.get("outputs") or []:
            if not (rm.cfg.get("form_only") and rm.is_main) and not (rm.cfg["project"] / str(o)).exists() and not (rm.root / str(o)).exists():
                rm.warn("W-OUTPUT", cid, f"output '{o}' does not exist (yet)")
        if stale_days and st in ("ready", "running", "needs-review", "blocked") and hist:
            last = hist[-1].get("date") if isinstance(hist[-1], dict) else None
            t = today or _dt.date.today().isoformat()
            if _date_ok(last) and (_dt.date.fromisoformat(t) - _dt.date.fromisoformat(last)).days > stale_days:
                rm.warn("W-STALE", cid, f"{st} with no history entry since {last} (more than {stale_days} days)")

    # ----- cycles over depends_on and parent ----------------------------------------------------------------------
    edges = {k: [d for d in (c.get("depends_on") or []) if d in rm.cards] + (
        [c["parent"]] if c.get("parent") in rm.cards else []) for k, c in rm.cards.items()}
    # a card that depends on its own group closes a loop the edge graph cannot see (the group waits for the card);
    # a group that depends on its own member is found by the search below
    for k in rm.cards:
        for d in rm.cards[k].get("depends_on") or []:
            if d in rm.ancestors(k):
                rm.err("E-CYCLE", k, f"depends on {d}, which is its own group (loop through 'parent')")
    color, stack, reported = {}, [], set()

    def visit(n):
        color[n] = 1
        stack.append(n)
        for m in edges.get(n, []):
            if color.get(m) == 1:
                cyc = stack[stack.index(m):] + [m]
                key = frozenset(cyc)
                if key not in reported:
                    reported.add(key)
                    rm.err("E-CYCLE", m, "cycle through depends_on/parent: " + " -> ".join(cyc))
            elif not color.get(m):
                visit(m)
        stack.pop()
        color[n] = 2

    for n in sorted(rm.cards):
        if not color.get(n):
            visit(n)
    # cycles among leaves after expanding group dependencies
    if not reported:
        led = {k: rm.effective_deps(k) for k in rm.leaf_ids()}
        color2: dict = {}

        def visit2(n, path):
            color2[n] = 1
            for m in led.get(n, []):
                if color2.get(m) == 1:
                    rm.err("E-CYCLE", n, "cycle once group dependencies are expanded: " + " -> ".join(path + [n, m]))
                elif not color2.get(m):
                    visit2(m, path + [n])
            color2[n] = 2

        for n in sorted(led):
            if not color2.get(n):
                visit2(n, [])

    # ----- runs ---------------------------------------------------------------------------------------------------
    for rid, r in rm.runs.items():
        f = rm.run_files[rid]
        if not RUN_ID.match(rid):
            rm.err("E-ID", rid or f.name, f"run id must look like R-001, found '{rid}'")
        elif f.stem != rid:
            rm.err("E-ID", rid, f"file name {f.name} does not match the id")
        if rm.is_main and r.get("example"):
            rm.err("E-EXAMPLE", rid, "example run records belong in examples/, not in runs/")
        for k in r:
            if k not in RUN_KEYS:
                rm.warn("W-KEY", rid, f"unknown field '{k}'")
        for k in ("card", "date", "actor", "environment", "code", "data", "protocol_sha", "outcome", "numbers", "report"):
            if r.get(k) in (None, ""):
                rm.err("E-RUN-FIELD", rid, f"'{k}' is required")
        for k in ("failures", "negative_results"):
            if not isinstance(r.get(k), list):
                rm.err("E-RUN-FIELD", rid, f"'{k}' must be present as a list (empty if none); negative results are first-class")
        if r.get("outcome") is not None and r.get("outcome") not in OUTCOMES:
            rm.err("E-RUN-OUTCOME", rid, f"outcome '{r.get('outcome')}' is not one of {', '.join(OUTCOMES)}")
        if r.get("actor"):
            known_actor(rid, r.get("actor"), "actor")
        card = rm.cards.get(r.get("card"))
        if card is None:
            rm.err("E-RUN-CARD", rid, f"card {r.get('card')} does not exist")
        else:
            if rm.is_group(r.get("card")):
                rm.err("E-RUN-CARD", rid, "a run record belongs to a card, not to a group")
            psha = protocol_sha(card.get("protocol"))
            if r.get("protocol_sha") and psha and r.get("protocol_sha") != psha:
                rm.err("E-RUN-PROTOCOL", rid, f"protocol_sha {r.get('protocol_sha')} does not match the card's protocol ({psha})")
            starts = [h.get("date") for h in card.get("history") or [] if isinstance(h, dict) and h.get("to_status") == "running"]
            if not starts:
                rm.err("E-RUN-ORDER", rid, f"card {r.get('card')} was never set running; a run needs a fixed protocol first")
            elif _date_ok(r.get("date")) and r.get("date") < min(starts):
                rm.err("E-RUN-ORDER", rid, f"run dated {r.get('date')} is before the card was set running ({min(starts)})")
            data = r.get("data") or {}
            ref = data.get("ref") if isinstance(data, dict) else data
            if card.get("private_data") and pathlike(ref):
                rm.err("E-PRIVATE-PATH", rid, f"run on a private_data card names a data path ('{ref}'); use a pseudonymous id and a hash")
            elif str(ref or "").startswith(("/", "~")):
                rm.warn("W-DATA-PATH", rid, f"data ref '{ref}' is an absolute path; prefer a dataset id and a hash")
        if not _date_ok(r.get("date")):
            rm.err("E-RUN-FIELD", rid, f"date '{r.get('date')}' must be YYYY-MM-DD")
        if resolve_links:
            for link in r.get("supports") or []:
                k, ok, detail, _ = res.resolve(link)
                if k is None:
                    rm.err("E-EVIDENCE-FORMAT", rid, f"supports '{link}': {detail}")
                elif ok is False:
                    rm.warn("W-EVIDENCE", rid, f"supports '{link}' not resolved: {detail}")

    # ----- phases -------------------------------------------------------------------------------------------------
    for p in rm.phases:
        pid = p.get("id")
        if not PHASE_ID.match(str(pid)):
            rm.err("E-ID", str(pid), "phase id must look like P0")
        g = p.get("gate") or {}
        for k in ("text", "status"):
            if not g.get(k):
                rm.err("E-GATE", pid, f"gate.{k} is required")
        if g.get("status") not in GATE_STATUSES:
            rm.err("E-GATE", pid, f"gate status '{g.get('status')}' must be open or passed")
        req = g.get("requires")
        if req is not None and not isinstance(req, list):
            rm.err("E-GATE", pid, "gate.requires must be a list of card ids (empty means every card of the phase)")
            req = []
        for r in req or []:
            if r not in rm.cards:
                rm.err("E-GATE", pid, f"gate requires {r}, which does not exist")
            elif rm.cards[r].get("status") == "dropped":
                rm.warn("W-GATE-REQUIRES", pid, f"gate requires {r}, which is dropped and is not counted")
        if g.get("status") == "passed":
            if rm.actor_kind(g.get("decided_by")) != "human":
                rm.err("E-GATE-AGENT", pid, f"gate passed by '{g.get('decided_by')}': only a human can pass a gate")
            if not _date_ok(g.get("decided_on")):
                rm.err("E-GATE", pid, "a passed gate needs decided_on (YYYY-MM-DD)")
            gh = [h for h in g.get("history") or [] if isinstance(h, dict) and h.get("to_status") == "passed"]
            if not gh or rm.actor_kind(gh[-1].get("actor")) != "human":
                rm.err("E-GATE-AGENT", pid, "the last gate history entry that sets passed must have a human actor")
            missing = [x for x in rm.gate_requires(p) if rm.status(x) != "done"]
            if missing:
                rm.err("E-GATE-UNMET", pid, f"gate passed while {', '.join(missing)} not done")

    # ----- lectures that cite roadmap records (reverse direction) -------------------------------------------------
    if rm.is_main and resolve_links and rm.cfg["lectures"].exists():
        for sf in sorted(rm.cfg["lectures"].glob("*/sections/*.md")):
            for ref in re.findall(r"roadmap:((?:R|C)-\d{3})", sf.read_text(encoding="utf-8")):
                if ref not in rm.runs and ref not in rm.cards:
                    rm.warn("W-LECTURE-REF", f"{sf.parent.parent.name}/{sf.name}", f"cites roadmap:{ref}, which does not exist")
    return rm.issues


def next_id(ids, prefix):
    nums = [int(i.split("-")[1]) for i in ids if re.match(rf"^{prefix}-\d{{3}}$", str(i))]
    return f"{prefix}-{(max(nums) + 1 if nums else 1):03d}"


def today():
    return _dt.date.today().isoformat()


def private_details(rms) -> list:
    """(card id, text) pairs that must not appear on the board: details of private_data cards that no public card
    also carries (a shared link such as a roadmap section is not a private detail)."""
    public, secret = set(), []
    for rm in rms:
        for cid, c in rm.cards.items():
            proto = c.get("protocol") if isinstance(c.get("protocol"), dict) else {}
            items = [str(x) for x in (c.get("outputs") or []) + (c.get("evidence") or [])]
            items += [str(c.get("question") or ""), str(c.get("notes") or "")]
            items += [str(proto.get(k) or "") for k in ("success", "tolerance")]
            for r in rm.runs_for(cid):
                items += [str(rm.runs[r].get("report") or ""), str((rm.runs[r].get("data") or {}).get("ref") or "")]
            if c.get("private_data"):
                secret += [(cid, s) for s in items if len(s) > 6]
            else:
                public.update(items)
    return [(cid, s) for cid, s in secret if s not in public]
