# Corrections to the telicity feature pipeline (2026-12-02)

A review found places where the feature code in `code/` did not do what its comments, names or
docstrings described. This document lists every patch. The buggy version is commit **`4565aaf`**
("preliminary analysis"). Every result produced before this date came from that version.

## What changed in the code layout

| File | Change |
|---|---|
| `code/features.py` | **Rewritten.** This file was an unrunnable scratch copy; it is now the single module that computes all features (`compute_all_features`, `FEATURE_NAMES`, `FEATURE_LABELS`, `FEATURE_GROUP_NAMES`). |
| `code/12_03_2025new_svm.py` | Feature code removed and imported from `features.py`; statistics fixes (6–7, 13–14 below); command-line options `--data_dir`, `--out_dir`, `--aspect`; also writes `feature_matrix.csv`. |
| `code/12_03_2025_lsh_feature_hash_analysis.py`, `code/12_05_2025_svm_vs_lsh_tsne.py` | Their hard-coded feature-name lists and label maps now come from `features.py`. (They already took their features from `12_03_2025new_svm.py`, so they pick up all fixes.) |
| `code/tests/test_features.py` | **New.** 19 tests on synthetic signers whose correct answers are known. Run from `code/`: `python -m pytest tests -q` |

Not changed, so still contain the old bugs: `svm.py`, `svm_new.py`, `test.py`, `weight_contribution.py`
and `10_16_2025_landmarks_svm.py` (earlier versions of the same pipeline). Treat them as archived.
`web_experiment/tools/endpoint_features.py` is a separate, newer pipeline and was not changed (see the end).

## Feature columns

The feature vector went from 26 to **31** columns, because the setting feature is now one-hot (item 4).
Columns with the same name as before keep the same *intent*, but several now compute something different.
Never compare old and new values that share a name without checking this table.

| Old column(s) | New column(s) | Same computation? |
|---|---|---|
| `max_angle`, `sum_angle`, `max_rotation`, `sum_rotation` (A1–A4) | same names | **No** (items 1, 8, 9) |
| `aperture_change`, `aperture_range`, `aperture_std` (B1–B3) | same | yes |
| `best_region` (C1), `best_dim` (C2) | `region_above_head`, `region_head`, `region_torso`, `region_below_torso` (C1a–d), `dim_side`, `dim_vertical`, `dim_depth` (C2a–c) | **No** (items 2, 4, 5) |
| `best_signed_value` (C3) | same name | **No**: sign of vertical/depth flipped, gaps excluded (items 3, 5) |
| `straightness` (C4) | same | yes |
| `body_contact_frames` (D1) | same | **No** (item 10) |
| `min_body_distance`, `body_contact_binary` (D2, D3) | same | yes |
| `hand_contact_frames`, `min_hand_distance`, `hand_contact_binary` (D4–D6) | same | **No**: x, y only (item 12) |
| motion M1–M9 | same | yes |

Columns marked "yes" are identical to the old ones when `--aspect 1.0` (the default), except that
videos with too little data now give NaN and are dropped instead of zeros (item 6).

## Feature corrections (`features.py`)

**1. The forearm used the nose.** `wrist_pos = pose[WRIST, :3]` with `WRIST = 0`. Index 0 is the wrist in
the *hand* model but the **nose** in the *pose* model, so the "forearm" ran from the elbow to the nose.
All four orientation features (A1–A4) were wrong in every version.
*Fix:* the forearm runs from the pose elbow to the pose wrist of the same side (13→15 left, 14→16
right). Pose and hand indices now have separate names (`POSE_*`, `HAND_*`).
*Test:* `test_forearm_uses_pose_wrist_not_nose`. With a still arm and a moving head, the old code
gave `sum_angle` ≈ 2718°; the new code gives 0.

**2. The shoulder line was miscalculated.** `np.mean(L + R / 2)` adds the left shoulder to *half* the
right shoulder, so the line came out about 1.5× too far down the image. Wrist positions between
the real shoulders and that line were classified as "head" instead of "torso".
*Fix:* `np.mean((L + R) / 2)` (`body_lines`). The oldest version, `svm.py`, had this right.
*Tests:* `test_shoulder_line_is_midpoint`, `test_region_classification_uses_correct_shoulder_line`.

**3. The vertical direction was described backwards.** The comment said y runs "down ↔ up", but in MediaPipe y
grows downward, so a positive vertical change meant the hand moved **down**. The z comment
("toward ↔ away from body") was also wrong: z is depth from the camera.
*Fix:* `best_signed_value` is now in body-friendly signs: side + = image right, vertical
+ = **up**, depth + = **toward the camera**. Because of this, the sign of old vertical and depth values
is reversed relative to new ones.
*Test:* `test_vertical_movement_up_is_positive_and_one_hot`.

**4. The setting feature was not the vector its docstring described.** The docstring promised a one-hot
region (4) + one-hot dimension (3) + signed value. The code returned two integer codes (0–3, 0–2),
which the linear SVM and the scaler treated as continuous values.
*Fix:* the 7 one-hot columns now exist as documented.
*Test:* same as 3.

**5. Region movement included the jumps between separate visits.** Wrist positions were pooled per region
and then differenced, so leaving the head and coming back elsewhere counted as movement *inside*
the head (the TODO in the old code noted the gap but not this effect).
*Fix:* signed change is summed only within contiguous runs of frames in the same region.
*Test:* `test_revisiting_a_region_does_not_count_the_jump`: the old code reported 1.33 torso units for a
hand that never moved inside any region.

**6. The fallback rows had the wrong length.** With no hand or fewer than 2 frames, the old code returned
`np.zeros(15)` while real rows had 17 phonological values. Zeros were also treated as real data.
*Fix:* fallbacks return NaN of the correct length for every block, and the existing check drops those
rows. (No video in `asl_3nd_pkl` hits a fallback, so all 100 are kept.)
*Test:* `test_feature_vector_length_constant_and_nan_fallback`.

**8. Orientation "change" features measured posture, and the sums grew with video length.**
`max_angle` and `sum_angle` were raw palm-to-forearm angles (≈ 90° for any relaxed hand), and both `sum_*` features
added one value per frame, so longer videos scored higher whatever the hand did.
*Fix:* all four are now changes relative to the first tracked frame:
`max_angle` = largest |change| in flexion/extension angle; `sum_angle` = total flexion/extension
travel (sum of |frame-to-frame change|); `max_rotation` = largest |twist| about the forearm (as
before, but now about the correct forearm); `sum_rotation` = total twist travel. A still hand gives 0
for all four, at any length.
*Tests:* `test_static_hand_has_zero_orientation_change[10, 60]`,
`test_pure_twist_measured_as_rotation_not_flexion`, `test_pure_flexion_measured_as_angle`,
`test_back_and_forth_twist_travel_exceeds_max`.

**9. The palm normal pointed opposite ways for the two hands.** `cross(index − wrist, pinky − wrist)`
points out of the palm for one hand and out of the back of the hand for the other.
*Fix:* the left hand's normal is flipped. (After item 8 the features are changes from frame 0, so
this matters less, but the normals are now comparable across hands.)
*Test:* `test_left_hand_mirror_matches_right_hand`: a left-handed signer and the mirrored right-handed
signer get identical orientation values.

**10. `body_contact_frames` counted frame × landmark pairs.** A frame within the threshold of both the
nose and a shoulder counted twice (the old `svm.py` "proportion" could exceed 1).
*Fix:* counts frames.
*Test:* `test_body_contact_counts_frames_not_pairs` (old: 60 for a 30-frame clip).

**11. Aspect ratio (new option, off by default).** The `.pkl` files hold normalized image
coordinates: x in frame widths, y in frame heights. For non-square video this distorts every
angle and distance. *Fix:* `--aspect W/H` (or `features.ASPECT`) multiplies x and z by width/height
before anything is measured. **The default is 1.0 (no correction), as before, because the video
dimensions are not stored in the `.pkl` files.** Set it once they are known.
*Test:* `test_aspect_correction_makes_square_units`.

**12. Hand-to-hand distance mixed two depth references.** Each hand's z is relative to its own wrist, so
3D distances between the two hands mixed two depth origins. *Fix:* hand-to-hand contact uses x and y.
*Test:* `test_hand_contact_ignores_relative_z`.

**Numerical detail.** Angles now use `atan2(|a×b|, a·b)` instead of `arccos(a·b)`, which
was off by ≈ 0.01–0.1° near 0° (visible as non-zero "rotation" for a still hand).

## Statistics corrections (`12_03_2025new_svm.py`)

**7. The "pairwise interaction" test did not test the interaction.** It compared `[x1, x2, x1·x2]` against
an intercept-only model (3 df), so any pair containing one strong feature looked "significant".
*Fix:* compares against the main-effects model `[x1, x2]` (1 df).
*Tests:* `test_interaction_test_has_one_df_and_ignores_main_effects` (pure main effect: old joint
p < 1e-6, new interaction p > 0.01), `test_interaction_test_finds_a_real_interaction`.

**13. The comment said "L2 (Ridge)" but the code used a penalized L1 fit in the likelihood-ratio test.** The full model
was fitted with `fit_regularized(method='l1', alpha=0.1)`. A penalized log-likelihood is lower than the
maximum-likelihood one, so the LR statistic was too small and the chi² p-values were invalid.
*Fix:* both models are unpenalized MLE. Degrees of freedom come from the matrix rank, so one-hot
blocks are not over-counted. A failed fit (e.g. perfect separation) or a constant column gives p = NaN
instead of a silently substituted model.
*Tests:* `test_lr_test_is_unpenalized_mle`, `test_lr_df_counts_one_hot_blocks_by_rank`.

**14. Groups and importances were tested on the data used to choose them.**
- `top5_svm` / `top10_svm` were chosen by SVM weights fitted on the same data and then tested on it.
  *Removed* from the tested groups.
- Permutation importance was measured on the training data. *Now* measured on held-out folds
  (5-fold stratified CV, 30 repeats per fold).

**Smaller fixes**
- FDR correction (`_fdr`) skips undefined tests. Previously a single NaN p-value turned *every*
  corrected p-value into NaN, so nothing could be significant.
- The aggregated-importance plot no longer crashes when nothing is significant.
- The printed plot names match the saved files (`new_feature_distributions.png`, `new_feature_importance.png`).
- Feature groups are defined by feature name, not hard-coded index.
- Files are loaded in sorted order (reproducible runs). `filenames` is filtered together with X and y.
- The data path is a command-line option (default `processed_data/asl_3nd_pkl`) instead of a hard-coded
  path on another computer.

## Still open (not changed)

- **The "top features" ablation** (`A2, B3, C4, D2, M9`) in `main()` was chosen from the old, buggy
  results. `A2` (`sum_angle`) now measures something else. Re-choose it from the corrected results, ideally
  on held-out data.
- **`--aspect`** needs the real width/height of the model videos (item 11).
- **Thresholds** (`ABOVE_HEAD_MARGIN = 0.1`, contact thresholds 0.25 / 0.20, in torso units) are
  unchanged and untested against real contact.
- **`endpoint_features.py`** (web-experiment pipeline). No feature-changing bug found. Three small
  doc/behaviour mismatches, left alone because the file has uncommitted edits:
  (a) `count_strokes` takes the arcsin of a *mean-centred* projection, so "degrees" is approximate and stops
  tracking beyond about ±90°;
  (b) `speed()` smooths with zero-padded `np.convolve(mode="same")`, so the first and last frame are about ⅓ too slow;
  (c) the docstring says the dominant hand has the longest path "in the sign", but each hand's path is
  measured over its own window.

## Reproducing old vs new

```
git show 4565aaf:code/12_03_2025new_svm.py   # the old feature code + analysis
python code/12_03_2025new_svm.py --out_dir results/corrected_2026-12-02   # the corrected run
```
