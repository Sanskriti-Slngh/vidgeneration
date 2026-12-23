# Amendment 1 to fewstep_criteria.md (recorded before any few-step video was generated)

The original file `fewstep_criteria.md` (SHA-256 643F63240FC5BF4F501BFE66DBBF7F5462D2882EAFBDC3C924C656A1D7A65132) is kept unchanged. This amendment adds criterion I and changes D(iv) and the undetermined rule. Everything else stands as written.

## I. Event completion (separate from physical validity)
Judged per video, for the events the prompt requests. Each event is marked **occurs**, **does not occur**, or **undetermined** (cannot be observed: unreadable, off-frame, or hidden).

| event | occurs if |
|---|---|
| I1 fall | at least one object starts above a surface and moves down to it within the clip |
| I2 impact | a falling object visibly reaches a surface (contact) |
| I3 bounce | after impact, the ball visibly moves up away from the surface and comes back down (one bounce requested; more than one is recorded as such) |
| I4 settling | in the last frames the ball, and the block if present, are at rest on a surface (moving less than ¼ diameter per frame over the last 3 frames) |

**Motion planning is successful only if** I1, I2 and I4 all occur **and** the verdict in E is not "physically incorrect".
- I3 (bounce) is reported, but it is not required for success: the real ball's bounce lasts only a few frames.
- A physically valid video in which nothing falls (motionless, or objects already at rest from frame 0) is **not** successful motion planning. Its event result is recorded as "does not occur".
- Event completion is reported apart from the physics verdict. A video can be physically valid and incomplete, or complete and physically incorrect.

## Change to D(iv): inconsistent falling speeds
Inconsistent falling speeds are judged **only** when all of the following hold:
- both objects are visibly in free fall (unsupported, not thrown);
- they start from heights within a factor of 1.5 of each other;
- their release frames are visible and within 2 frames of each other.

Under those conditions, one object taking more than twice as many frames to land as the other is a failure. If any condition fails, or the release cannot be seen, D(iv) is **undetermined**, not a failure and not a pass.

## Undetermined (applies to every criterion)
Any property that cannot be observed in the video is marked **undetermined**, never inferred. Examples: a release before frame 0, an object off-frame, or blur hiding contact. Undetermined items are listed and counted separately in the results.
