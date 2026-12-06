# Separate deployment study, approved 7 November; implementation resumed 9 November

This new study replaces the old grape recipe-check AP >= 5 objective with a bounded resource comparison. The old v1/v2 failures and re-split diagnostics remain unchanged. No diagnostic checkpoint is reused. Low AP is a reported limitation, not a reason for automatic retraining.

Two COCO-initialized models, YOLO26n/s, original train_all/val/test, seed 42, ten epochs at 1280, batch 16, SGD 0.01, stronger augmentation, mosaic closes for the last two epochs. Highest validation AP selects a full FP32 EMA checkpoint; exact ties select the earliest epoch. Every checkpoint is retained with actual zero/one-based epoch and reload hash. No default FP16 checkpoint conversion or nonfinite sanitization. The ten-epoch cosine schedule differs from the previous 30-epoch diagnostics.

Two small smoke runs must pass before either full run. Frozen images and labels are copied to unique node-local directories; dataset caches stay there. Frozen cache hashes are recorded and checked afterwards. No existing files are deleted.

Deployment: FP32/INT8 at 640/1280, 256 video-balanced training-only calibration frames; original val/test, NMS o2m route, conf .001, IoU .7, max_det 300. Operating point fixed at confidence .25 and matching IoU .5. Size bins are GT square-root area in resized input pixels (<16, 16-32, >=32), not drone distance. CPU measurements are four-core Xeon observations, not Raspberry Pi estimates. Three fresh memory workers per configuration. Test videos have already been inspected in historical diagnostics, so this is not an untouched test claim.
