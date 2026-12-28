"""PPL-2 pilot pool (PROTOCOL_PPL2.md §3.4). Seed drawn with `secrets` on 2026-12-27 before any PPL-2 training and
checked unique: no hit (plain or digit-grouped) in any tracked file of the repository (git grep) or in study2 / study3 /
tools (grep -r). Used ONLY to select beta (pilot rule) and for pilot collapse checks; never to compare main-run models.
Same construction as dev2 (simcoupled.EvalSet, M 64 reference futures, 'train' mode, K_sim 16), 1,024 contexts.
dev2 (primary development evaluation), dev3t (trajectories) and the sealed pools (confirm3, confirm2, Study 1's final)
are untouched by this module."""
import simcoupled as S

PILOT2_SEED = 1_461_639
N_PILOT = 1024


def pilot_pool():
    return S.EvalSet.cached("pilot2", PILOT2_SEED, N_PILOT, 64, "train", 16)
