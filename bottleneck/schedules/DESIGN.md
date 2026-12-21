# Do different clips prefer different skip schedules? (written before any run, 2026-12-20)

Exploratory. It asks whether adaptation has room to help at this scale; it cannot show generalization.

**Setup.** As in the pilot: Wan 2.1 1.3B, 832x480, 17 frames, 12 first-order steps, shift 8, guidance 6, 16 bits, M5.
Four clips: prompts cat (5) and cottage (2), each with starting noise 1 and 2. Both prompts' 12-step videos passed by eye in the pilot (cat/1, cottage/2).
**Schedules.** 17, each with exactly 8 model calls (4 of 12 steps reuse the last velocity): all 15 ways to skip 4 of steps 7-12, plus 6+8+10+12 and 5+8+10+12. With 7+8+10+12 the last two show whether any clip prefers an earlier first skip. Schedules skipping steps 2-4 are left out: 2 to 4 times worse in the pilot.
(The plan shown to the user had 8 schedules. Schedules with a common beginning share calls, so 17 cost about the same. More candidates favour adaptation.)
**Measure.** Relative distance of the final latent from the same clip's normal 12-step run (ranked video error at 0.99 in the pilot). No decoding. The two new normal runs are checked by eye with a linear latent-to-colour preview fitted on the pilot's decoded videos.
**Budget.** 30 minutes of wall time for the whole program, loading included, checked before every model call. Nothing is added afterwards.

**Order.** (1) 12 normal steps and 17 schedules per clip. (2) Repeat with the starting noise changed by 0.001%: normal run, then the clip's own best, the best shared schedule, and the other clips' bests. This removes the luck in having picked the winner. If time runs out, the missing repeats are reported as missing.

**Terms.** Excess = a schedule's error / the clip's lowest error - 1. Best shared schedule = the one with the smallest worst-case excess over the four clips.

**Decision.**
- STOP adaptive timestep scheduling at this scale: the best shared schedule has excess <= 10% in all four clips.
- SUBSTANTIAL preference: excess > 10% in at least 2 of 4 clips, and still > 10% in the repeats. Then look at transfer: for each clip, the excess when using the best schedule of (a) same prompt, other noise; (b) other prompt, same noise; (c) other prompt, other noise. Prompt-specific if (a) is clearly below (b) and (c); noise-specific if (b) is.
- Anything else: unclear, reported as such.

Both sides are flattered: the individual best is an upper bound for any adaptive method (it has seen the answer), and the shared best is chosen on the same four clips. So also reported: the shared schedule chosen on the other three clips, and on the other prompt only.

**Validity checks.** cat/1 schedules 7+9+11+12, 9+10+11+12 and 6+8+10+12, and the cottage/2 normal run, must equal the pilot's files bit for bit. The spread over the 17 schedules is reported: if all are alike, passing means little.

**Expectation.** The stop rule is met.
