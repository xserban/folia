# stent-ai roadmap (draft, public but unlisted)

This folder is the living roadmap of the stent-ai research programme: AI for the stented coronary artery, starting from public data. It is public but unlisted. Nothing on the Folia site links to it, and the board carries `<meta name="robots" content="noindex,nofollow">`, so the sitemap job skips it. It is a draft for the PI's review.

Open `index.html` for the board. It is one self-contained page with five tabs (Roadmap, Work, Dependency graph, Phase gates, and Table), and it needs no network.

## What is here

| Path | What |
|---|---|
| `index.html` | the board, generated from the files below |
| `cards/` | one YAML file per card or group (`C-NNN.yaml`) |
| `runs/` | run records, one per file, append-only (empty: no work has run yet) |
| `phases.yaml`, `tracks.yaml`, `actors.yaml` | the phases with their gates, the tracks, and who may act (roles, no names) |
| `SCHEMA.md`, `schema.yaml` | the data model and the rules |
| `roadmap.yaml` | tool settings for this copy |
| `tools/` | `validate.py`, `board.py`, `log.py`, `new_card.py`, `check_pr.py`, and the shared `rmlib.py` |
| `examples/broken/` | a fixture that must fail, with `expected.txt`, to test the validator |

The tools need Python 3 and nothing else. Evidence links name lecture claims and dossier paragraphs of the programme's readings. Those sources are not in this folder, so here the validator checks each link's form only.

```
python -I -B tools/validate.py                  # check the roadmap
python -I -B tools/board.py                     # rebuild index.html
python -I -B tools/validate.py --root examples/broken --quiet   # must fail, see expected.txt
```

## How a human and an agent work a card on GitHub

Once the PI activates the automation (below), this folder in the Folia repository is the roadmap's source of truth, and the working copy inside the stent-ai project is retired. Every change then arrives as a pull request.

1. **An agent proposes or works a card on a branch.** It runs the same tools as before (`tools/new_card.py`, `tools/log.py protocol`, `tools/log.py status`, `tools/log.py run`), which append to the card's history and refuse what the rules forbid. It opens a pull request with the changed files.
2. **Checks run on the pull request.** The workflow validates the roadmap, runs the fixture, and runs `tools/check_pr.py`, which compares the pull request with the main branch: history and run records must be append-only, every new done entry and every newly passed gate must name a human, and any change to a gate's `requires` list is reported as a decision.
3. **A human accepts.** The PI (or a reviewer the PI names) reads the run record and the diff. Accepting a result means adding the human entry (`tools/log.py status C-010 --to done --actor human:pi --accepts R-001 --note "..."`) on the same branch and approving the pull request. With branch protection and a code owners file, an agent's pull request cannot merge without that approval.
4. **On merge**, the workflow validates again and rebuilds `index.html`, so the published board always matches the files.

Agents never merge, never set done, and never pass a gate. Experiments, training, and GPU jobs do not run in GitHub Actions. They run on the group's machines, and only their run records come back through a pull request.

## What the PI must decide to activate it

1. Rename `.github/workflows/roadmap.yml.draft` to `roadmap.yml` in the Folia repository.
2. Rename `.github/CODEOWNERS.draft` to `CODEOWNERS`, replacing the placeholder with the PI's GitHub account. Folia has one CODEOWNERS file for the whole repository, so its rules must cover only `stent-draft/roadmap/` and leave the rest of the site as it is.
3. Turn on branch protection for `main` with "Require a pull request" and "Require review from Code Owners". Without it, the human named in a file is not tied to a person. Branch protection covers the whole repository, so the lecture exports would then also go through pull requests (or the PI is allowed to bypass the rule).
4. Decide who may push branches (the PI, a student, an agent account) and whether agents work from a fork.
5. Accept that the board's changes become public on merge (unlisted, but readable by anyone with the address).
