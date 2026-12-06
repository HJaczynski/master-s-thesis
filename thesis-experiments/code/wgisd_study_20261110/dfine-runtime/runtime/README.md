# WGISD D-FINE runtime (15 November 2026)

Pre-registered in `../dfine-protocol.json` (sha256 59641f0ed87192b8...) and `docs/dfine-protocol-2026-11-15.md`.

- **Code:** D-FINE, commit `956d1709314c2c6a4df6f34de232054578a7449f`, unpacked unmodified under `../src/D-FINE-master`. `shims/calflops` replaces an optional FLOP-printing dependency that is never called.
- **Environment:** `../env/.venv`, a small uv-built overlay (faster-coco-eval, loguru, tensorboard) chained by a `.pth` file to the existing torch 2.13 environment. Packages the base environment already provides are removed from the overlay, so the base versions are used.
- **Data:** `data/f<k>-train.json` and `data/f<k>-val.json` are COCO-format copies of the 5 grouped CV folds (category id 0 = grape). `inner-*.json` is the budget split (train folds 2-4, validate fold 1). `smoke-*.json` holds 14 images of fold 2. No official test image is present (`test_contracts.py`).
- **Training:** `dfine_run.py` runs the repository's own model, loss, data pipeline, optimiser, EMA and epoch functions, with a fixed epoch budget and the final-epoch EMA. The stock validation-based checkpoint reload and EMA search are not used.
- **Jobs:** `job-smoke-cpu.sh <arm>...` (CPU smoke), `job-gpu.sh gonogo | inner-s | fold <k>`.
