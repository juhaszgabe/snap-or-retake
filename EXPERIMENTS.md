# Experiment log

It is already at the root of your repository; fill it in as you go.

**What counts as a step.** One change to the data handling, the network, the
training or the prediction, applied on top of the previous step, with the
reason you expected it to help. Another seed, a rerun or the same change twice
is not a step. An ensemble counts once, however many models are in it.

**What counts as an improvement.** The out-of-fold RMSE of the four
`group_strict` folds (the four `*_val.csv` files pooled, `eval_ok` rows) is
lower than the step before. The leaderboard does not count here.

The signature needs at least four steps that improved, in one chain from the
reference to your selected submission. Steps that did not help stay in the
table, marked "no", and the next step builds on the last one that did.

| # | change | why I expected it to help | config | fold 0 | fold 1 | fold 2 | fold 3 | out-of-fold | kept? |
|---|---|---|---|---|---|---|---|---|---|
| 0 | the reference, your own run (about 0.194) | | `configs/reference.yaml` | | | | | | yes |
| 1 | stem kernel 7 → 8 | a larger first filter sees more of the page at once with stride 4, so it can pick up wider blur and shadow patterns | `configs/reference_changed.yaml` | 0.1788 | 0.1895 | 0.2333 | 0.1881 | 0.2009 | no |
| 2 | on step 0: SmallCNN → ImageNet ResNet-18 (`PretrainedCNN`, all layers train), with what the switch needs: 768 → 512 px, lr 2e-3 → 3e-4, weight decay 0.05 → 0.01 | 1841 photographs are few for learning filters from scratch; ResNet-18's ImageNet filters already respond to edges and fine texture, which is what blur shows up in. The lower learning rate keeps fine-tuning from wiping out those weights, and 512 px keeps an 11 M-weight network affordable | `configs/resnet18.yaml`, run on Kaggle's T4 with `amp: false`, `num_workers: 2` | 0.1371 | 0.1236 | 0.1648 | 0.1387 | 0.1440 | yes |
| 3 | on step 2: image size 512 → 768 px | the label is mostly about fine blur, which downscaling smooths away (the reference reads 768 px for that reason); ResNet-18's stride-4 input block hands 192 px maps to layer1 instead of 128 px | `configs/resnet18_768.yaml`, run on Kaggle's T4 with `amp: false`, `num_workers: 2` | 0.1303 | 0.1298 | 0.1603 | 0.1394 | 0.1424 | yes |
| 4 | on step 3: ResNet-18 → ImageNet ConvNeXt-tiny (`PretrainedCNN`, all layers train; the stride-32 stages `features[6:]` as the tail), lr 3e-4 unchanged | a stronger ImageNet backbone (28 M weights, 82 % ImageNet top-1 against ResNet-18's 70 %) whose 7 × 7 depthwise filters see more of the page at once, and whose LayerNorm does not depend on the batch; the course's trial reached 0.121 with it at 768 px | `configs/convnext_tiny_768.yaml` | 0.1249 | 0.1144 | 0.1207 | 0.1169 | 0.1193 | yes |
| 5 | on step 4: flip test-time augmentation: every photograph is also predicted mirrored left-right and the two predictions are averaged; the step-4 checkpoints, no retraining (`scripts/rescore.py`) | mirroring is the one augmentation the network was trained with, so the mirrored photograph is an input it knows; averaging two views of the same page evens out part of the prediction noise, and each prediction still comes from one photograph | `configs/convnext_tiny_768_tta.yaml` | 0.1235 | 0.1128 | 0.1207 | 0.1171 | 0.1188 | yes |
| 6 | on step 5: a 1024 × 768 portrait canvas instead of the 768 px square; landscape photographs are turned a quarter turn so every page fills the canvas; flip TTA as in step 5 | a 768 px square wastes a quarter of its pixels on grey bands beside a 4:3 page; the portrait canvas shows the whole page at 1024 px, 1.33 × finer, so fine blur survives the downscaling better | `configs/convnext_tiny_1024x768.yaml` | 0.1262 | 0.1219 | 0.1289 | 0.1203 | 0.1244 | no |
| 7 | on step 5: an ensemble of step 5's and step 6's fold models, their two predictions averaged with equal weights, both with flip TTA; no retraining (`scripts/ensemble_val.py`). For the test set all eight fold checkpoints are averaged | the 1024 × 768 models are worse on their own but see the page at another scale and another shape, so their errors differ from the 768 px models'; averaging two partly independent predictions cancels part of each one's error. The weights are fixed at ½, not fitted on these folds | `configs/convnext_tiny_768_tta.yaml` + `configs/convnext_tiny_1024x768.yaml` | 0.1201 | 0.1143 | 0.1208 | 0.1149 | 0.1177 | yes |
| 8 | on step 7: the ensemble's 768 px model retrained with photometric augmentation (`train.aug` in `src/data.py`: gamma 0.8–1.6, contrast 0.9–1.5, a brightness ramp of up to ±35 % across the page, each with probability 0.8; never blur or noise); the 1024 × 768 model unchanged. The augmented model alone: folds 0.1257 / 0.1124 / 0.1208 / 0.1061, out-of-fold 0.1160 | the test photographs come from other rooms: darker, with more contrast and more uneven light than the training ones (median pixel sd 53 against 40, sd of the blurred page 46 against 35, 5th percentile 41 against 60). The settings were chosen so that the augmented training photographs match the test ones in these at the median and the 90th percentile; global, gentle changes leave the page as readable as it was, so the labels stay right | `configs/convnext_tiny_768_aug.yaml` + `configs/convnext_tiny_1024x768.yaml` | 0.1197 | 0.1136 | 0.1211 | 0.1077 | 0.1154 | yes |
| 9 | on step 8: a third model in the ensemble, ImageNet ConvNeXt-small at 768 px (50 M weights; stage 3 has 27 blocks instead of ConvNeXt-tiny's 9) with step 8's augmentation and flip TTA; the three models' predictions averaged with equal weights (`scripts/ensemble_val.py`) | the error analysis of step 7 showed most of the squared error on the most degraded pages (labels up to 0.6: 23 % of the photographs, 46 % of the squared error), which the test set has more of; telling those apart needs a stronger network, and a third model with its own mistakes averages out more of each model's error | `configs/convnext_tiny_768_aug.yaml` + `configs/convnext_tiny_1024x768.yaml` + `configs/convnext_small_768.yaml` | 0.1182 | 0.1132 | 0.1197 | 0.1065 | 0.1142 | yes |
| 10 | on step 9: the ensemble's 768 px model retrained with binary cross-entropy against the soft label instead of MSE on the sigmoid (`train.loss: bce`, `src/loss.py`); the other two models unchanged, equal weights. | MSE on the sigmoid has the gradient (p − y) · p (1 − p), so a degraded page predicted at 0.85 gets about half the correction of one predicted at 0.5, and those pages carry 46 % of the squared error; cross-entropy has the gradient (p − y) and its best prediction is still the mean label | `configs/convnext_tiny_768_aug_bce.yaml` + `configs/convnext_tiny_1024x768.yaml` + `configs/convnext_small_768.yaml` | 0.1191 | 0.1145 | 0.1178 | 0.1069 | 0.1142 | no |
| 11 | on step 9: step 10's cross-entropy model as a fourth model, the four weighted instead of averaged equally: each fold's weights fitted on the other three folds only (non-negative, summing to 1, steps of 0.05; `scripts/ensemble_val.py --fit-weights`) | the cross-entropy model is trained differently, so its errors may differ from the others'; fitted weights can give the weakest model (1024 × 768, 0.1244 alone) less say. Fitting on the other folds keeps the score honest | step 9's three configs + `configs/convnext_tiny_768_aug_bce.yaml` | 0.1247 | 0.1122 | 0.1171 | 0.1043 | 0.1141 | no: 0.0001 is within noise, and fold 0's weights (fitted on folds 1–3) made it 0.0065 worse, so weights fitted on the training folds may not carry over to the test set |
| 12 | on step 9: the ensemble's 768 px model retrained with an exponential moving average of its weights (`train.ema: 0.995`, about the last 2 epochs; the average is validated and saved); MSE as in step 9. That model alone: folds 0.1239 / 0.1135 / 0.1225 / 0.1070, out-of-fold 0.1165 (step 8's: 0.1160) | step 8's per-epoch validation jumps in the middle of training and fold 2 still falls at the end, so the last weights depend on where the last batches left them; an average of the last steps is steadier | `configs/convnext_tiny_768_aug_ema.yaml` + `configs/convnext_tiny_1024x768.yaml` + `configs/convnext_small_768.yaml` | 0.1178 | 0.1137 | 0.1207 | 0.1072 | 0.1147 | no |
| 13 | on step 9: the ensemble's 1024 × 768 model retrained with step 8's photometric augmentation (the same gamma, contrast and light ramp, applied to the page before it is placed on the canvas); the other two models unchanged, equal weights and flip TTA as in step 9 | the 1024 × 768 model was the weakest (0.1244 alone) and the only one trained without the augmentation, which took the 768 px model from 0.1188 to 0.1160 and the ensemble from 0.1177 to 0.1154; the test photographs are darker, with more contrast and more uneven light | `configs/convnext_tiny_768_aug.yaml` + `configs/convnext_tiny_1024x768_aug.yaml` + `configs/convnext_small_768.yaml` | 0.1217 | 0.1119 | 0.1189 | 0.1034 | 0.1136 | yes |
| 14 | on step 13: step 9's 1024 × 768 model (without augmentation) added back as a fourth model, the four averaged with equal weights; no retraining | step 13 got worse on fold 0 (0.1217 against 0.1182) and on landscape photographs, where the 1024 × 768 model without augmentation was better; keeping both versions could keep the strengths of each | step 13's three configs + `configs/convnext_tiny_1024x768.yaml` | 0.1202 | 0.1128 | 0.1198 | 0.1057 | 0.1144 | no |

**Selected submission:** step 13, `submissions/ens3_m1_all.csv`, public RMSE 0.12670,
checkpoint `<link>` (three files; sizes and SHA-256 in each folder's `SHA256SUMS.txt`).
Step 13's three configs, each retrained on all 1841 photographs with the same 12
epochs (`python -m src.train --fold all --config <config>`), averaged with equal
weights and flip TTA. The all-data models have no fold of their own: the fold
runs of the same configs validate them, as the README describes.

    python -m src.predict models/convnext_tiny_768_aug/*_foldall_*.pt models/convnext_tiny_1024x768_aug/*_foldall_*.pt models/convnext_small_768/*_foldall_*.pt --tta --out submissions/ens3_m1_all.csv

**Uploads** (public RMSE; for the record, not for choosing between steps):

| submission | what | public |
|---|---|---|
| `convnext_tiny_768.csv` | step 4, the 4 fold models | 0.1384 |
| `ensemble_768_1024x768.csv` | step 7, the 8 fold models | 0.1336 |
| `ens_all2.csv` | step 7, its 2 configs trained on all photographs | 0.12763 |
| `ens2_aug.csv` | step 8, its 2 configs trained on all photographs | 0.12789 |
| `ens3_all.csv` | step 9, its 3 configs trained on all photographs | 0.12534 |
| `ens3_m1_all.csv` | step 13, its 3 configs trained on all photographs | 0.12670 |
