# NAGME v0.1 Orchestrate Runbook

Parallel execution of Plans P1 + P2 via `psmux orchestrate`. Two phases:

- **Phase 1** — 5 independent streams (A, B, C, D, E) run in parallel.
- **Merge** — operator merges all 5 branches to main in main session.
- **Phase 2** — 2 dependent streams (F, G) run in parallel on the merged main.

Phase split is required because orchestrate's `worktree.base` is a single git ref; Streams F (needs A) and G (needs A+D) can only start from a base that already has those commits merged.

## Prerequisites

- psmux 3.3.0+ installed and on PATH (verified: `psmux --version`).
- claude CLI installed at `~/bin/claude` (verified: `which claude`).
- Main repo at `D:/Home/NAGME/Neural-Architecture-Generation-using-MAP-Elites-Quality-Diversity`.
- Working tree on `main` and clean (`git status --short` returns empty).
- Baseline tests passing: `PYTHONIOENCODING=utf-8 py -m pytest tests/ -q` returns 225 passed.

## Phase 1 launch

```powershell
psmux new-session -d -s nagme-v01-p1
psmux orchestrate ./orchestrate/plan-phase1.json --timeout 2400000 --json
```

Wall-clock ceiling: 40 minutes. State written to `./orchestrate/.orchestration/nagme-v01-p1/state.json` atomically on every transition.

## Phase 1 monitoring

```bash
# Poll state.json
cat ./orchestrate/.orchestration/nagme-v01-p1/state.json | jq '.workers | to_entries | map({id: .key, status: .value.status})'

# Tail a specific worker's pane output
psmux capture-pane -t nagme-v01-p1:stream-a-runners-cli -p | tail -30
```

## Phase 1 merge (after orchestrate returns)

Order: merge conflict-free branches first (B, C, D, E), then A last (A touches `nagme/__init__.py` in more places).

```bash
cd D:/Home/NAGME/Neural-Architecture-Generation-using-MAP-Elites-Quality-Diversity
git checkout main

# Verify all 5 branches exist
git branch -a | grep stream-

# Merge in dependency-ordered sequence
git merge --no-ff stream-b-lm-tests -m "merge: stream B (LM-layer tests)"
git merge --no-ff stream-c-legacy -m "merge: stream C (legacy cleanup)"
git merge --no-ff stream-d-archive-bridge -m "merge: stream D (archive bridge)"
git merge --no-ff stream-e-ci -m "merge: stream E (CI workflow)"
git merge --no-ff stream-a-runners-cli -m "merge: stream A (runners + CLI)"

# Full-suite regression test
PYTHONIOENCODING=utf-8 py -m pytest tests/ -q
```

If any merge conflicts in `nagme/__init__.py` or `README.md`, resolve manually (both are additive — take union of exports).

## Phase 2 launch

```powershell
psmux new-session -d -s nagme-v01-p2
psmux orchestrate ./orchestrate/plan-phase2.json --timeout 2400000 --json
```

## Phase 2 merge

```bash
git merge --no-ff stream-f-examples -m "merge: stream F (examples)"
git merge --no-ff stream-g-docs -m "merge: stream G (docs site)"
PYTHONIOENCODING=utf-8 py -m pytest tests/ -q
```

## Final release tag

```bash
# After all 7 streams merged and tests pass
py -c "import re, pathlib; p=pathlib.Path('nagme/__init__.py'); p.write_text(re.sub(r'0\\.1\\.0-p0', '0.1.0', p.read_text()))"
git add nagme/__init__.py
git commit -m "release: bump version to 0.1.0"
git tag v0.1.0
```

## Recovery

- **Worker fails:** inspect `crash_dump_path` in state.json and the pane's captured output. Re-run the same `psmux orchestrate` command to resume (terminal-state workers are not re-spawned; failed workers re-spawn unless you pass `--cleanup`).
- **Orchestrate crashes:** re-run with the same plan; state.json survives.
- **Need full reset:** `psmux orchestrate ./orchestrate/plan-phase1.json --cleanup` removes worktrees + state.json. Then re-launch.

## Budget ceiling

- Phase 1 total per-worker budget: $3 + $2 + $1.50 + $1.50 + $0.75 = **$8.75 max**.
- Phase 2 total: $2.50 + $2 = **$4.50 max**.
- Combined worst case: **$13.25**. Real cost likely <$5.
