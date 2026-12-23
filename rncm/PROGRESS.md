# R-NCM v2: progress log

This file is the index of the research directory. It records every completed step, every decision taken, and the hashes of preregistration files.

## Documents

| file | content |
|---|---|
| `LITERATURE.md` | Review of the closest work, tagged by how deeply each paper was read, and an attempt to invalidate each proposal component |
| `ARCHITECTURE.md` | Part A: critical review of `research_proposal.md`. Part B: revised architecture R-NCM v2, with tensor shapes |
| `EXPERIMENT_ROADMAP.md` | Common protocol and experiments E0–E8, with preregistered criteria |
| `DECISION_TREE.md` | Conditional branches. [auto] marks what the chain decides itself; [USER] marks what needs the user's review |
| `COMPUTE.md` / `compute.py` | GPU-hour estimates per experiment and stage, and the approval request |
| `RISKS.md` | Scientific, technical and process risks, with how each is detected and handled |
| `RESEARCH_CONTRIBUTIONS.md` | Candidate contributions, paper options by outcome, remaining limitations |

## Log

### 2026-12-23: planning only

**Read:**
- the proposal in full;
- the repository's earlier reports:
  - Wan error-source, few-step, PhaseLock and bottleneck studies;
  - the systematic and validation studies;
  - `ncm_mac` results;
  - the `ncm_revisable` pilot and states proof of concept (both NO-GO);
  - `ncm_bidir` (G3 FAIL, gate V FAIL, CPU diagnostic);
  - the A-NCM plan.

**Literature:** about 25 papers read or searched this session; tags in LITERATURE.md.

**Main conclusions of the review:**
1. No proposal component is new by itself. Three untested combinations remain: H1, H2 with upward feedback, and validity-aware coupled evaluation.
2. Revision can help only by repairing an approximation: parallel factorization or exposure bias. Our own G4 (full ≈ blind) and gate V data argue against upward feedback and against learnable error detection.
3. Influence masks are either a side channel or standard slot compositing. They are demoted to a variant (Q-m).
4. Factorial composition assumes events combine additively, which fails once objects interact. It is replaced by Locatello-style adaptive swap consistency on simulator-rendered coupled pairs, with unpaired and random-pair controls.
5. The joint loss and the RL controller are removed (collapse risk; no learnable signal).

**Compute:** `compute.py` run on CPU. Stage S is 74.2 GPU-h (89 requested with contingency); stage I 28.8; stage R 89.9 per dataset.

**No GPU work was launched.** No earlier file outside `rncm/` was changed.

## Status

| exp | status |
|---|---|
| AP0 (roadmap and stage-S budget) | **awaiting user approval** |
| E0–E8 | not started |

## Preregistration hashes

None yet. Each `prereg/E<n>.md` is hashed here before its experiment starts.

## Earlier lines (closed, preserved)

| line | outcome |
|---|---|
| frozen-NCM correction | closed (`../ncm_bidir/REPORT_adaptive.md`) |
| ncm_bidir | stopped at G3 (`../ncm_bidir/results/REPORT.md`) |
| A-NCM | plan never approved (`../ancm/DESIGN.md`); superseded by this roadmap, which reuses its budget method and its tokenizer–generator coupling analysis |
