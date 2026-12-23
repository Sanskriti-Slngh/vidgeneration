"""All settings of the drop-world pilot (DESIGN.md v2). Fixed before training; not to be changed after results."""
import math
import numpy as np

# ---------------- world ----------------
H = W = 32
T = 16
FLOOR = 28.0            # floor surface (rows 28-31 are floor)
G = 2.0                 # px / frame^2
HALF = 3.0              # ball radius / block half-size (objects are 6 px tall)
LANES = ((8.0, 12.0), (20.0, 24.0))   # slot 0 = left lane, slot 1 = right lane
H0 = (8.0, 16.0)
TR = (0.0, 2.0)
E_BALL = (0.40, 0.55)
V_REST = 1.2            # rebound speed below which the object rests
REST_BY = 13.0
MIN_APEX = 2.0
P_TWO = 0.5
P_BALL = 0.5
BG = 0.45
FLOORC = 0.95
PALETTE = np.array([[0.90, 0.15, 0.15],   # red
                    [0.15, 0.30, 0.95],   # blue
                    [0.10, 0.75, 0.20],   # green
                    [0.95, 0.85, 0.10]],  # yellow
                   dtype=np.float32)
NOM_AREA = {1: math.pi * HALF ** 2, 0: (2 * HALF) ** 2}   # 1 = ball, 0 = block

# ---------------- concept encoding (12 values per slot) ----------------
# [pres, cat, col0..3, x, h0, t_r, e, t_imp, t_rest]
D3 = 12
DC = 8                  # condition: pres, cat, col0..3, lane side, constant 1

# ---------------- model ----------------
D_MODEL = 160
LAYERS = 6
HEADS = 5
MLP = 640
D_SIGMA = 64

# ---------------- training ----------------
BATCH = 64
LR = 3e-4
BETAS = (0.9, 0.99)
WD = 0.01
WARMUP = 500
LR_FLOOR = 0.1
CLIP = 1.0
EMA = 0.999
P_BLIND = 0.25
MIX = (0.25, 0.25, 0.50)     # independent, equal, staged
TRAIN_MINUTES = 25.0         # step count chosen from P1 to fit this
TRAIN_HARD_STOP_MIN = 28.0
VAL_EVERY = 500
CKPT_EVERY = 2500

# ---------------- sampling ----------------
N_CALLS = 24
SIGMA_R = 0.5

# ---------------- seeds ----------------
TRAIN_SEED = 0
VAL_SEED = 1001
TEST_SEED = 2002
TRK_SEED_A = 3003
TRK_SEED_B = 4004
NOISE_SEED = 5005
INJECT_SEED = 6006

# ---------------- pilot sizes ----------------
N_VAL = 512
N_TEST = 512
N_INJECT = 100          # per edit type (I3, I4, I5) and for the reverse injection
N_TRK_CLEAN = 1000
N_TRK_CORRUPT = 200

# ---------------- evaluation thresholds (pre-registered) ----------------
PRESENT_AREA = 14.0     # object detected in a frame if coverage area >= this
MARGIN_BIN = 0.3
MARGIN_COL = 0.6
TOL = dict(x=0.5, h0=1.0, tr=0.5, e=0.05, timp=0.5, trest=0.5)
FIT_RMS = 0.35
G_TOL = 0.20
BALL_E_OK = (0.35, 0.60)
BLOCK_APEX_MAX = 0.5
DRIFT_MAX = 1.0
PEN_MAX = 1.0
FALL_MIN = 5.0
MOVE_BY_FRAME = 3
BOUNCE_MIN = 1.2
REST_V = 0.3
REST_H = 0.5
AREA_RANGE = (0.6, 1.4)
UNEXPLAINED_MAX = 3
DUP_AREA = 10.0

# ---------------- GPU ----------------
GPU_CAP_GIB = 20.0
GPU_BUDGET_MIN = 45.0
