# Where do generation errors come from? Step 1: ground-truth reconstruction

Question for the whole study: does a failure in a Wan 2.1 video come from the latent space, from the transformer's predictions, or from the VAE decoder?
Step 1 measures the part that has nothing to do with the transformer: real video -> VAE encoder -> latent -> VAE decoder -> video.
Whatever is lost here limits every generated video, and Step 2 can only blame the transformer for errors beyond it.

No training and no downloads. Inputs (both already on the Mac):

| input | where |
|---|---|
| Wan 2.1 VAE, encoder and decoder, 16-bit safetensors (repackaged) | `bottleneck/pilot/decoder/wan_2.1_vae.safetensors` (the pilot loads only the decoder half of this file) |
| Physics-IQ real recordings, full size, 30 fps | `data/videos/<scene>/REAL_take_1__center__0.mp4` (downloaded by `src/prepare.py`) |

## Run (not yet run)

```
pip install -r requirements.txt          # or reuse bottleneck/titan/venv and add opencv-python-headless
python recon.py --videos ../data/videos --vae ../bottleneck/pilot/decoder/wan_2.1_vae.safetensors --clips roll    # first run: rolling clip only
python measure.py
```

Results: `results/summary.md`, `results/metrics.json`, and per clip `results/<clip>/` (latent, both videos as arrays and mp4, `tracks.png`, `meta.json`).

## Clips

Centre camera, take 1, the first 3.27 s after Physics-IQ's switch frame.

| name | scene | property | measured by |
|---|---|---|---|
| roll | roll-front-box | motion: a ball rolls across in front of a box | position, path length (speed) |
| fall | ball-and-block-fall | collision: a ball falls with a block and hits the table | position, frame of the impact |
| duck | duck-falls-in-box | identity: a yellow duck falls into a box | colour shift, size (area), position |

The object's start position for the tracker comes from `src/track.py` (its overlays on the real clips: `figures/sheets/tracks_real.jpg`).

## What the code does

`recon.py`, per clip:

1. **Read** with OpenCV: frames 0, 2, 4 ... 96 of the 30 fps recording = 49 frames at 15 fps. Scale to height 240 with area averaging (16:9 gives 427 x 240), crop the centre 416 columns, BGR -> RGB. uint8 `(49, 240, 416, 3)`.
2. **To the VAE's input range**: `x / 127.5 - 1`, float32 `(3, 49, 240, 416)` in [-1, 1], the same convention as Wan's own pipelines.
3. **Encode** with the official wrapper `WanVAE.encode`: the encoder runs causally (frame 0 alone, then 4 frames at a time), gives mean and log-variance per latent position, and the wrapper keeps **only the mean** (no sampling) and **normalises it per channel**: `z = (mu - mean_c) / std_c`, with Wan's 16 fixed means and stds. `z` is float32 `(16, 13, 30, 52)`: the exact space the transformer denoises in, and what Step 2 compares against. Saved as `latent.pt`.
4. **Decode** with `WanVAE.decode`: `z * std_c + mean_c`, decoder one latent frame at a time (the first gives 1 frame, each later one 4), **clamp to [-1, 1]**, back to uint8 by `round((y + 1) * 127.5)`.
5. Save both videos as `.npy` (exact, what is measured) and `.mp4` (lossy, only for looking). `meta.json` records shapes, preprocessing, weights' hash and stored precision, per-channel latent statistics, how many decoded values hit the clamp, time and peak memory.

The official `third_party/wan/vae.py` is used unchanged (same file as `bottleneck/titan`, SHA-256 `cbc02787...`). It normally `torch.load`s a `.pth`; `load_vae` builds the network, loads the safetensors weights (strictly: every encoder and decoder tensor must be present) and hands it to the official wrapper, so its constants, autocast and clamping are Wan's own.

`measure.py`, CPU only, on the saved arrays:

- **Pixels**: PSNR per frame (RGB) and SSIM per frame (luma, 11 x 11 Gaussian window); PSNR grouped by **position in the VAE's 4-frame chunk** (a seam at chunk boundaries would show here); **temporal error** = error in frame-to-frame change relative to the real change (motion that is smeared or flickers); sharpness (Laplacian) and brightness ratios.
- **Object**: from the original's first frame, near the seed: the object's colour (most different from its surroundings), a colour threshold (half the object-to-background distance, 10 to 25 dE) and its size. The same tracker with these same settings then runs on the original and on the reconstruction. Reported: frames where it is found, position error (pixels and object diameters), path length ratio (speed), area ratio (size), colour shift inside the original's object mask (dE, independent of the tracker), and the frame of the largest velocity change (impact) in each.
- A row is marked **not valid** if the tracker finds the object in under 80% of the original's frames.
- **Missed detections are reported on their own**: frames where the object is found in the original but not in the reconstruction (and the reverse) are listed by number. Position, path and area errors use only frames found in both, and that count is reported next to them; a criterion that cannot be computed shows as "not measurable" with the number of missed frames, never as a pass.
- **Visual verification** at fixed frames 0, 6, 12, 18, 24, 30, 36, 42, 48 (`tracks.png`): original | reconstruction | difference x4, with the object outline (cyan) and centre where the tracker found it, MISSED where it did not, and the track so far (green on the original, magenta on the reconstruction). Check it before reading the tables.

## Provisional physical-preservation criteria (fixed before any real clip was run)

| property | criterion | continuous value reported |
|---|---|---|
| position | median position error <= 0.25 object diameters | median and max error in pixels, per-frame errors, error in diameters |
| path | path length within 10% | path length in pixels, original and reconstruction, and their ratio |
| timing | collision / impact frame within 1 processed frame (1/15 s) | both frames, shift in frames and seconds |
| area | median area within 20% | median area ratio |

Colour shift (dE) is reported without a criterion.

## First run, rolling clip: verdict INVALID (kept as recorded)

`results/v1_invalid/` holds the first summary, metrics and tracking image unchanged, with SHA-256 of the reconstruction outputs (`original.npy`, `recon.npy`, `latent.pt`), which have not been regenerated since.
The tracker found the ball in 9 of 49 frames of the original, under the 80% rule, so the physical measurement is invalid. The first report still printed "pass" for all four criteria; that was a reporting bug. It is fixed: when the tracker is invalid on the original no criterion is tested, and the report prints INVALID (no verdict) and marks the continuous values "for inspection only".
Why: at 15 fps the ball crosses the view in 8 frames (0.47 s) and leaves; the colour tracker also outlined only part of the ball.

## Revised, visibility-aware protocol (proposed; not yet used for any verdict)

Frame rate, clip window and tracker are unchanged.

1. **Visible interval, from the original only** (`visible.py`): per-pixel median of all frames of the original = empty scene; object region in a frame = largest region that differs from it by more than 15 dE, at least 40 px. Valid only if no pixel is in the object region in half the frames or more (checked: `max_pixel_occupancy`). Frames where the region touches the image border are marked partly visible.
2. **Validity** is judged on the visible frames, not on all frames: the tracker must find the object in at least 80% of the fully visible frames, and there must be at least 6 fully visible frames; otherwise the clip gives no physical verdict.
3. **Criteria** use the visible frames only; frames where the object is visible in the original but missed in the reconstruction are counted against the reconstruction (listed, never dropped). Timing is tested only if the event lies inside the visible interval with at least 2 visible frames on each side.
4. **Region error**: error inside the object region (grown by 2 px) is reported apart from the static background (pixels never within 8 px of the object region in any frame).
5. **Manual check before any verdict**: enlarged crops of every visible frame (`object_crops.png`: original | reconstruction | difference x4 | measured region), at the same window in both videos, placed from the original.

## Remaining clips (fall, duck): revised protocol, `results_v2/`

Run with `recon.py --clips fall,duck --out results_v2`, measured with `measure_v2.py` (existing colour tracker, unchanged). The rolling clip was not rerun.
Prospective minimum, set by the reviewer before these clips were measured: **12 fully visible frames** for quantitative criteria; shorter sequences are reported descriptively only.

**Deviation found while applying the protocol:** the change-from-median rule (`visible.py`) finds *moving* frames, not *visible* ones. An object that comes to rest in view becomes part of the median background, and the occupancy check does not detect this. For `fall` (ball rests on the cushion from frame 2) visibility was therefore decided by visual inspection of the original; for `duck` the rule's frames 0-2 match visual inspection (frame 2 partly hidden by the box rim, then inside the box). Both decisions and their method are recorded in `measure_v2.py` (VISIBILITY) and in `metrics_v2.json`.

## Step 2 (prepared, not run): `step2_predict.py`

The transformer is given a noisy copy of the ground-truth latent and its clean-latent estimate `z0_hat = x_s - s * v` is compared with the truth, per latent frame.

- **A, one-step predictions** at noise levels 0.05 to 0.9, 3 noise seeds, neutral text (Wan's negative-prompt encoding) and an unrelated prompt.
- **B, short denoising runs** from 0.6 and 0.9 on Wan's own schedule (shift 8, 50 steps, Euler), free and with the first latent frame held to the truth.
- Official `model.py` unchanged; float32; transformer file must match its published SHA-256 (`6f999b0d...`). Inputs to copy from the Mac: `bottleneck/pilot/weights/wan2.1_t2v_1.3B_bf16.safetensors` (2.8 GB), `bottleneck/pilot/text_neg/umT5_wan_negative_emb.pt`, one `bottleneck/pilot/text_rcm/<i>.pt`.
- 242 transformer calls and 12 decodes per clip; time per call in float32 not yet measured (printed after the first call).

## VAE checks (in `meta.json`; `recon.py` exits with an error if any fails)

| check | how |
|---|---|
| pretrained_file | file SHA-256 equals the published hash of `wan_2.1_vae.safetensors` (Comfy-Org repackage on Hugging Face, `2fc39d31...`) |
| weights | strict load, and every tensor in the model equals the file's tensor converted to float32 |
| eval_mode | no submodule in training mode, no parameter needs gradients |
| posterior_mean | a second encode is bit-identical, and the random number generators did not move (nothing was sampled) |
| normalisation | the latent equals (raw encoder mean - Wan mean) / Wan std per channel; decoding the de-normalised latent directly gives the same video |
| float32 | hooks on every layer: inputs, weights and outputs all float32; autocast only with float32 as target; TF32 off |

Tested on synthetic data only (random weights, a drawn disc): all checks but pretrained_file pass with random weights, and an identity test (reconstruction = original) gives zero error and passes every criterion.

## Dimensions, precision, memory

| | shape | type | size |
|---|---|---|---|
| clip | 49 x 240 x 416 x 3 | uint8 | 14.7 MB |
| VAE input | 1 x 3 x 49 x 240 x 416 | float32 | 58.7 MB |
| latent | 16 x 13 x 30 x 52 (8x space, 4x time after frame 0) | float32 | 1.3 MB |
| decoded | 1 x 3 x 49 x 240 x 416 | float32 | 58.7 MB |
| VAE weights | count recorded in meta.json | stored 16-bit, run float32 | 4 bytes per parameter on the GPU |

- **Precision**: float32 throughout, as Wan 2.1's own pipelines run the VAE (`WanVAE(dtype=torch.float)`; its wrapper turns autocast on with float32 as the target, which casts nothing). `recon.py` checks this with hooks on every layer: all inputs, weights and outputs must be float32 and any active autocast must target float32. TF32 is switched off. The weights themselves were rounded to 16 bits in the repackaged file; see confounds.
- **Memory and time, estimated** (from the TITAN RTX benchmark: decoder at 832 x 480 in float32 peaked at 7.0 GiB and took 1.6 s per 4 frames; this clip has a quarter of those pixels): about 2 to 4 GiB peak, about 5 s to encode and 5 s to decode per clip, about 1 minute for all three on the TITAN RTX. On a Mac (MPS) or CPU several times slower, still expected under 10 minutes. `meta.json` records the real figures.
- 720p is avoided on purpose: on this Windows machine the 720p decoder did not fit and spilled into system memory.

## Confounds and limitations

1. **16-bit weights.** The repackaged file is the official float32 VAE rounded to 16 bits (the pilot's `weight_check.json` matched 44 of 72 large decoder tensors byte for byte after rounding; the rest were not tested). Any loss measured here includes that rounding. It is the same file a generation run would use, so it is the right baseline for Step 2, but not a statement about the official checkpoint.
2. **Encoder mean, not a sample.** The latent is the posterior mean. Wan's training and generation never see exactly this; it is the standard choice for "the latent of this video", but a sampled latent would reconstruct slightly worse.
3. **Preprocessing changes the video before the VAE sees it.** Downscaling (full size to 240p) removes detail and small objects, frame skipping doubles the motion per frame, the crop drops 5 columns at each side, and the source is H.264. The reference for every metric is the preprocessed clip, so these are not counted as VAE error, but they change how hard the clip is (fast motion per frame, small objects).
4. **Resolution and frame rate differ from generation.** Wan 2.1 1.3B generates at 832 x 480, 16 fps. At 416 x 240 the objects cover fewer latent cells (a 10-pixel ball is about one latent cell), so the VAE may do worse here than at 480p. Step 2 must use the same size, or this step must be repeated at 480p.
5. **Causal chunking.** The first frame is encoded alone and the rest in groups of 4, so errors can depend on where an event falls in a chunk. The per-position PSNR shows the average effect; three clips cannot separate it from the content.
6. **The tracker is simple.** Colour plus connected regions, no learning. Shadows, motion blur, occlusion by the box, and similarly coloured background can make it lose or swap the object; then the row is invalid or misleading. Its noise floor is not measured (for example on Physics-IQ take 2, or on a mildly blurred copy of the original). Small position errors (around a pixel) should not be read as VAE error.
7. **Metric choice.** PSNR and SSIM reward blur over shifted detail and do not track perception; LPIPS or FVD would need a model download, which is excluded.
8. **Three clips, one take, one view.** Enough to see whether the VAE visibly breaks these properties, not to estimate how often it does. No pass/fail thresholds are set yet; deciding them before the run (as in the pilot's preregistration) would keep the reading honest.
9. **Clamping.** Decoded values outside [-1, 1] are clipped, as Wan does; `decoded_clamped_fraction` says how often.
