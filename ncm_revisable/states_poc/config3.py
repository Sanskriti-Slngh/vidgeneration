"""v3 settings (DESIGN_v3.md). Fixed before training; not changed after results."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C   # world constants, tolerances, tracker thresholds (unchanged)

D_STATE = 8
# model
D_MODEL = 96
LAYERS = 4
HEADS = 4
MLP = 384
D_SIGMA = 32
# training
BATCH = 256
LR = 1e-3
BETAS = (0.9, 0.99)
WD = 0.01
WARMUP = 1000
LR_FLOOR = 0.1
CLIP = 1.0
EMA = 0.999
P_BLIND = 0.25
MIX = (0.2, 0.2, 0.2, 0.2, 0.2)   # concept->traj, traj->concept, independent, equal, one-level-pure-noise
TRAIN_TARGET_MIN = 15.0
TRAIN_HARD_STOP_MIN = 30.0
VAL_EVERY = 1000
CKPT_EVERY = 5000
POOL = 400_000
# overfitting sanity
OVERFIT_N = 64
OVERFIT_STEPS = 2000
# sizes / seeds
N_VAL = 2000
N_TEST = 2000
N_EXTRA_COUNT = 10_000
N_E3 = 200
N_E4 = 100
POOL_SEED = 0
TRAIN_SEED = 0
VAL_SEED = 1001
TEST_SEED = 2002
OVERFIT_SEED = 7007
NOISE_SEED = 5005
INJECT_SEED = 6006
SWAP_SEED = 8008
# schedules
FACTORS = (1, 2)          # N = 16 and N = 32
SIGMA_R = 0.5
# readability margins (state level)
M_BIN = 0.3
M_COL = 0.6
# observational equivalence of concepts
EQ_MAX_DH = 0.5           # px, max over frames of the difference in simulated heights
# trajectory "unchanged"
TRAJ_RMS = 0.5
# budget
GPU_BUDGET_MIN = 47.0
GPU_CAP_GIB = 20.0
