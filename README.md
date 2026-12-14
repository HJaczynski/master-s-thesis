# Model compression vs. right-sizing for CPU edge deployment of object detectors

Code, results and LaTeX source of the master's thesis

> **Research on Model Compression and Efficiency Optimization Techniques on Deep Learning Models for Edge Deployment**
> Hubert Jaczyński, Warsaw University of Technology, 2026

The thesis asks whether compressing an object detector (structured pruning, knowledge distillation, quantisation) gives a better accuracy–latency trade-off on a CPU than three simpler choices: a smaller dense model, a number format that suits the processor, or a different input size and shape. YOLO26 and YOLO11 detectors were deployed with OpenVINO on four cores of an Intel Xeon 6520P, also restricted to the AVX2-VNNI instruction set as a proxy for edge hardware.

- **COCO:** none of the compressed models lay above the line between the dense nano and small models of the same family, in any tested number format or instruction set. Matching the number format to the processor changed latency by up to a factor of 2.8.
- **GrapeMOTS** (long-range drone video): grape detection was too inaccurate to measure compression effects.
- **WGISD** (close-range images): a pruned and distilled YOLO26s lay above the dense line. Control runs showed that distillation caused the accuracy gain, while pruning contributed a latency saving at no cost in accuracy.

## Repository layout

```
Latex/
  thesis/              thesis-en.tex, references.bib, title page and declaration
  img/                 figures used in the thesis
thesis-experiments/
  code/                every experiment package used in the thesis (one folder per study)
  results/             tables, JSON receipts and plots copied back from the cluster
  reports/             study reports: protocols, deviations, result write-ups
unused/                git-ignored; earlier experiments not used in the thesis
data/                  git-ignored; local COCO copy
```

Package folders are named `<study>_<YYYYMMDD>`, with the date the study was set up. Most packages contain:

| File | Purpose |
|---|---|
| `*_common.py` | Study contracts: paths, arms, gates. Standard library only, so it is safe on the cluster login node. |
| `*_run.py`, `*_train.py`, `deploy.py`, ... | Stage runners. Heavy imports (torch, ultralytics, openvino, nncf) happen only in worker processes. |
| `job*.sh`, `submit_*.py` | Slurm entry points and job-chain submission, as they were run. |
| `protocol.json`, `settings.json`, `config.json`, `arms.json` | Frozen study parameters: arms, seeds, epochs, input sizes, thresholds. |
| `manifest.json`, `runtime-manifest.sha256` | sha256 of every runtime file at submission time. |
| `test_*.py`, `test_contracts.py` | Local CPU and contract tests (pytest). They test the plumbing on synthetic data, not accuracy. |

## Studies and where they are in the thesis

The four studies are summarised in Table 3.1 (Section 3.1) of the thesis.

### S1 — COCO compression study (Section 4.1; RQ1, RQ2)

| Step | Code (`thesis-experiments/code/`) | Results / reports |
|---|---|---|
| Data splits (adaptation, holdout, development, calibration) | `prepare_sustained_data.py`, `prepare_data_manifests.py`, `prepare_manifest_images.py`, `prepare_training_pilot.py`, `verify_data_manifests.py` | — |
| Shared model adapters and helpers | `small_detectors_20261018/`, `run_baselines.py`, `run_tensorrt.py`, `int8_quantization.py`, `paper_diagnostics.py`, `compare_trt_streams.py`, `test_trt_simplified.py`, `cross_family_device_latency.py`, `probe_nvfp4_*.py`, `gpu_energy_20261026/`, `gpu_pipeline_20261022/` | imported by the packages below |
| Number formats on the CPU (FP32 / BF16 / INT8, OpenVINO backend) | `cpu_runtimes_20261021/` | `results/cpu-runtimes-20261021/` |
| Why INT8 trails BF16; mixed INT8/BF16; per-layer profiling | `cpu_int8_mixed_20261022/` | — |
| INT8 presets, calibration sweep, ISA-capped (edge) modes | `cpu_deploy_v2_20261026/` | `results/cpu-deploy-v2-20261026/` |
| Matched fine-tuning control and knowledge distillation (KD-A = DHKD, KD-B = MGD) | `p2_training_20261023/` | `reports/p2-distillation-pruning-design-2026-10-22.md` |
| Structured pruning engine (Torch-Pruning DepGraph, Taylor importance), nano models | `p2b_pruning_20261024/` | — |
| Latency ceiling of uniform channel pruning (Figure "probe latency vs MACs") | `prune_latency_probe_20261024/` | `results/prune-latency-probe-20261024/` |
| Gradual pruning of the small models, recovery by fine-tuning or KD | `p2c_pruning_small_20261026/` | — |
| CPU accuracy–latency of trained students | `p2_eval_cpu_20261024/` | — |
| Pruning → KD → INT8 PTQ pipeline; gaps to the dense line | `p3_pipeline_cpu_20261029/` | — |
| NNCF quantisation-aware training with and without KD | `p3_qat_kd_20261029/` | — |
| Frozen 49-arm shortlist, one-shot val2017 evaluation | `final_val_20261103/` | `reports/final-shortlist.md` |
| Single timing run of the shortlist | `final_timing_20261104/` | `results/deployment-audit-20261107/timing-memory-audit.csv` |
| Paired image-level bootstrap CIs | `final_boot_20261106/` | `reports/final-bootstrap-ci-20261106.csv`, `reports/final-bootstrap-summary-20261106.md` |
| Deployed size and streaming memory | `deployment_audit_20261107/`, `deployment_memory_20261107/` | `results/deployment-audit-20261107/`, `results/deployment-memory-20261107/`, `reports/deployment-*.md` |

The `frontier_gap` rows in `reports/final-bootstrap-ci-20261106.csv` use the first frontier definition, built per family with the number formats pooled. Table A2.2 of the thesis instead reports gaps to the corrected frontier: the upper concave envelope of all dense models of both families, in the same number format and instruction-set mode. This correction changes no conclusion. All compressed arms remain below the frontier under both definitions.

### S2 — Long-range search: GrapeMOTS (Section 4.2; RQ3)

| Step | Code | Results / reports |
|---|---|---|
| Scan the source videos, split by video, build the dataset | `grape_data_20261102/` (receipts in `eden-outputs/`) | — |
| Dense YOLO26n/s training at 1280 px | `grape_train_20261104/` | `results/grape-native-results-20261109.json` |
| Export, INT8, accuracy, storage and memory on the CPU | `grape_deploy_20261107/` (CPU stage re-run from `cpu-recovery1b/`) | `results/grape-*.json`, `results/grape-deployment-results-20261109.csv`, `reports/grape-*.md` |

### S3 and S4 — Close-range approach: WGISD (Sections 4.3 and 4.4; RQ3)

All WGISD code is in `code/wgisd_study_20261110/`:

| Subfolder | Purpose | Results / reports |
|---|---|---|
| `manifests/`, `data/`, `wgisd_receipt.py` | Official train/test lists, 193/49 split, source verification | `reports/wgisd-data-report-2026-11-09.md` |
| `runtime/` | Dense baselines (n/s/m, input sizes, 3 seeds) | `results/wgisd-dense-baselines-20261110.*`, `reports/wgisd-dense-baselines-2026-11-10.md` |
| `deploy-runtime/` | Export, FP32/BF16/INT8, input-size sweep, latency and memory | `results/wgisd-deployment-*.csv`, `results/wgisd-accuracy-latency-20261110.png`, `results/wgisd-input-size-sweep-20261110.png`, `reports/wgisd-deployment-results-2026-11-10.md` |
| `prune-runtime/`, `prune-runtime-dkd/`, `deploy-runtime-prune/`, `deploy-runtime-dkd/` | Pruned + FT, pruned + KD, dense + KD and extra-training control | `results/wgisd-pruning-20261111/`, `reports/wgisd-pruning-results-2026-11-11.md` |
| `test-runtime/` | Single read of the official test set; paired bootstrap contrasts | `results/wgisd-test-20261113/`, `reports/wgisd-study-results-2026-11-13.md` |
| `full-runtime/` | Secondary protocol-matched run (all 242 training images, 300 epochs) for the comparison with GrapeUL-YOLO | `reports/DEVIATION-secondary-read-2026-11-13.md`, `reports/wgisd-grapeul-matched-2026-11-15.md` |
| `cv/`, `cv-runtime/` (folds `f0`–`f4`, `oof-runtime/`) | 5-fold grouped cross-validation: model size, teacher size, input size and shape; pooled out-of-fold AP | `results/wgisd-cv-20261113/`, `reports/wgisd-architecture-cv-2026-11-13.md` |
| `dfine-runtime/` | D-FINE-N cross-family check (Section A2.9) | `reports/dfine-protocol-2026-11-15.md`, `reports/dfine-gonogo-fold0-2026-11-16.md` |

Published WGISD baselines used for comparison are in `reports/wgisd-published-baselines-2026-11-09.{md,csv}`.

## Software and hardware

| Component | Version / model |
|---|---|
| Training | Ultralytics 8.4.152, PyTorch 2.13.0 (CUDA 13.0), torchvision 0.28.0 |
| Pruning | Torch-Pruning 1.6.1 |
| Inference | OpenVINO 2026.4.1 |
| Quantisation | NNCF 3.4.0 (separate environment with numpy 2.4.6) |
| Export / evaluation | ONNX 1.22.0, pycocotools 2.0.11, numpy 2.5.3 |
| CPU target | Intel Xeon 6520P, 4 cores (1 core for single-thread runs), with and without an AVX2-VNNI ISA cap |
| Training GPU | NVIDIA RTX PRO 6000 Blackwell (faculty Slurm cluster) |

The NNCF/QAT overlay environment is pinned in `code/p3_qat_kd_20261029/env/overlay-requirements.txt`. The versions above are the ones recorded in the result receipts.

## Reproducing the experiments

The code was written for the faculty Slurm cluster and is kept exactly as it was run.

- **Hard-coded paths:** study roots and interpreter paths are fixed in each package's `settings.json`, `config.json` and `job*.sh`. Change them before running elsewhere.
- **Not included:** model weights, exported models and datasets. Download the datasets from their sources:
  - [COCO 2017](https://cocodataset.org)
  - [GrapeMOTS](https://doi.org/10.1016/j.dib.2024.110432)
  - [Embrapa WGISD](https://github.com/thsant/wgisd)

  The COCO image subsets are recreated deterministically by `prepare_sustained_data.py`. WGISD split lists and fold annotations are in `code/wgisd_study_20261110/manifests/`, `data/` and `cv/`.
- **Tests:** the local tests run on a CPU without the cluster, e.g. `pytest thesis-experiments/code/p2_training_20261023/test_p2.py`.

## Building the thesis

```
cd Latex/thesis
latexmk -pdf thesis-en.tex
```

The bibliography uses BibTeX (`\bibliographystyle{plain}`), and figures are read from `Latex/img/`.

## Data licences

- **WGISD:** distributed under a non-commercial Creative Commons licence (CC BY-NC 4.0 on GitHub; CC BY-NC-SA 4.0 on the Zenodo record). The WGISD-derived annotation files in this repository fall under the same terms, and the dataset paper should be cited: Santos et al., *Computers and Electronics in Agriculture* 170 (2020) 105247.
- **COCO and GrapeMOTS:** see the licences on their dataset pages.
- **Code:** the training code builds on Ultralytics, which is licensed under AGPL-3.0.

## Citation

```bibtex
@mastersthesis{Jaczynski2026Compression,
  author = {Hubert Jaczyński},
  title  = {Research on Model Compression and Efficiency Optimization Techniques on Deep Learning Models for Edge Deployment},
  school = {Warsaw University of Technology},
  year   = {2026}
}
```
