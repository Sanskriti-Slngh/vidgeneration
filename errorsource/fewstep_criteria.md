# Few-step vs 50-step: evaluation criteria (fixed before any few-step video exists)

Applied identically to all 12 videos (3 seeds × 2, 5, 10, 50 steps). Scoring uses the anonymised sheets in `results_fewstep/blind/`, one per video (frames 0–6, 8, 10, 12, 14, 16). The full 17 frames are checked where a sheet is ambiguous. Every video is scored before `blind_key.json` is opened. Scores go to `results_fewstep/scores.md` before unblinding.

**Blinding is only partial.** The scorer (Claude) has already seen the 50-step videos, and few-step videos may be recognisable from their blur. The user can score the same sheets independently.

## A. Readability gate (applied first)
- **Readable:** every object's outline and colour can be made out in every frame.
- **Partly readable:** some frames or objects can't be made out. Criteria B–D are applied only where they can be made out; the rest is "undetermined (quality)".
- **Unreadable:** B–D are all "undetermined (quality)". Unreadable is neither a pass nor a failure.

## B. Object count and persistence
Count the balls and blocks in every frame.
- **Failure:** an object appears without entering from a frame edge or from behind another object.
- **Failure:** an object disappears without leaving the frame or being hidden.

## C. Identity
- **Failure:** an object changes category (ball ↔ block) between consecutive frames.
- **Failure:** an object changes colour class (orange / yellow-green / brown / other) between consecutive frames.
- **Minor, not a failure:** texture-only changes, such as a seam appearing or disappearing, or a small change in shade.

## D. Motion
- **Failure:** an unsupported object moves less than ¼ diameter in each of ≥3 consecutive frames, and it is not at the top of an upward path.
- **Failure:** an object moves upward without a preceding contact.
- **Failure:** an object sinks into a surface by more than ½ its diameter, beyond what a cushion's visible deformation explains.
- **Failure:** two falling objects in the same shot start from heights within a factor of 2 of each other, but one takes more than twice as many frames to land.
- **Ambiguous (possible slow motion), not a failure:** a fall that is uniformly slow but still accelerating.

## E. Verdict per video
| verdict | condition |
|---|---|
| physically incorrect | any failure in B, C or D |
| ambiguous | no failure, but at least one ambiguous or undetermined item |
| physically valid | none of the above. Valid even if it differs from the real recording ("valid alternative scene") |

**Prompt mismatches** are listed separately and never make a video physically incorrect:
- ball not brown;
- no block;
- objects at frame 0 other than one ball and one block;
- no bounce;
- no clamps;
- not a grey wall or white cushion.

## F. Visual quality
- **Rating:** clear / soft but readable / unreadable.
- **Sharpness:** variance of the Laplacian, reported next to the oracle's value.
- **Late wall speckle:** present or absent.
- None of these has a threshold, and none enters the physics verdict.

## G. Cost
- Transformer wall-clock seconds per video, and number of model calls (2 per step, because of guidance).

## H. Latent distance
- Relative L2 to the same seed's 50-step final latent, and to the real clip's latent.
- Reported only; never used as evidence of a physical error.

## Per-seed comparison rules (the 50-step run vs each few-step run of the same seed)
| finding | conclusion |
|---|---|
| Same failure type in both | Present at few steps: the faulty structure is reachable with ≤N steps. Same type means: object appears from nothing, ball ↔ block change, or inconsistent fall speeds. |
| Few-step valid or ambiguous, 50-step physically incorrect | Consistent with longer sampling adding the error, but not proof: the two schedules follow different paths from the same noise. |
| Few-step physically incorrect, 50-step not | Recorded as such. |
| Few-step unreadable | Inconclusive for that seed and step count. |

## Descriptive, already-saved comparison (no new computation)
The 2-step run's last model call is at sigma 0.889. That output is compared with the 50-step run's own clean-latent estimates at the nearest saved noise levels: step 20 (0.923) and step 30 (0.842).
