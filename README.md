# Temporally stable neonatal pose estimation via large-scale pseudo-labelling

Code for the paper *Temporally Stable Neonatal Pose Estimation via Large-Scale Pseudo-Labelling*
(Scientific Reports, under revision): training configurations, pseudo-label generation, spatial evaluation
(COCO keypoint AP with paired bootstrap tests), temporal evaluation on video clips, and the statistical analysis.

## Overview

1. **Supervised-only baselines.** Six top-down pose estimators (DarkPose-32/48, HRNet-W32/48, ViTPose-B/L) are
   fine-tuned on the human-annotated Random Surveillance Dataset (RSD). The supervised-only DarkPose-32 is the teacher.
2. **Pseudo-labels.** The teacher labels 56,390 unannotated frames of the Large-Scale Surveillance Dataset (LSSD)
   inside detected infant boxes; frames and keypoints are filtered by teacher confidence (37,364 pseudo-labels).
3. **Students.** Each architecture is trained on the pseudo-labels plus the RSD with the recipe of its
   supervised-only baseline, so that each pair differs only in the pseudo-labelled data.
4. **Evaluation.** AP on the RSD validation set and its subsets, and on SyRIP; jitter (MPJVE, MPJAE) and SNR on
   sleep-state-annotated clips and on clips of 10 infants not used for training; second training run, teacher and
   pipeline ablations, off-the-shelf models.

## Installation

Python 3.8, CUDA 12.1. The results were produced with:

```
torch==2.4.1 torchvision==0.19.1 (CUDA 12.1)
mmengine==0.10.7 mmcv==2.1.0 mmpose==1.3.2 mmdet==3.3.0 mmpretrain==1.2.0
xtcocotools==1.14.3 numpy==1.24.1 pandas==2.0.3 scipy==1.10.1 statsmodels==0.14.1
onnxruntime-gpu==1.19.2 opencv-python==3.4.10.37 matplotlib==3.7.5
mediapipe==0.10.11   # MediaPipe baseline only
```

```bash
conda create -n nicu-pose python=3.8 -y && conda activate nicu-pose
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install -U openmim && mim install mmengine==0.10.7 "mmcv==2.1.0" mmdet==3.3.0 mmpretrain==1.2.0 mmpose==1.3.2
pip install -r requirements.txt
```

Run all commands from the repository root.

## Reproducing the results

### From the Source Data (supplementary file of the article)

The Source Data contain, per model and evaluated instance, the COCO score, the OKS and the error of every keypoint,
and, per model and video clip, the temporal metrics. From these, every value of Table 3, Figures 3 and 4 and
Supplementary Tables S2-S15 and S17-S19 can be recomputed. This needs only numpy, scipy, pandas and statsmodels
(no GPU, no MMPose); with the Source Data CSV files in a folder `SOURCE_DATA`:

```bash
python scripts/analysis/reproduce_from_source_data.py --source-data SOURCE_DATA --out results/source_data
```

The bootstrap comparisons take 20-40 min on a CPU. The script ends by checking the recomputed figure values against
the Figure sheets of the Source Data.

| Paper item | Output (under `results/source_data/`) |
|---|---|
| Table 3 | `pairs.csv` (validation AP, P1; SyRIP), `temporal.csv` (quiet-sleep IR MPJVE, P2; active-sleep IR SNR, S2) |
| Figures 3 and 4 | `figure_3.csv`, `figure_4.csv` (from `ap_ci.csv`, `pairs.csv`, `temporal.csv`, `cross_infant.csv`) |
| Tables S2-S7, S19 (AP, AP50, AP75, AR, PCK of every model and subset) | `metrics.csv` |
| Tables S8, S9, S15, S17, S18 (paired AP comparisons) | `pairs.csv` |
| Tables S9, S10, S13, S15, S17, S18 (temporal comparisons) | `temporal.csv` |
| Table S11 (interpolation sensitivity) | `interpolation.csv` |
| Table S12 (cross-infant analysis) | `cross_infant.csv` |
| Table S14 (per-joint velocity, left-right swaps) | `joints_swaps.csv`, `swap_effect.csv` |

Table S1 (inter-rater reliability) comes from the separate annotation study, and Table S16 (pseudo-label quality)
and the OpenPose rows of Tables S2-S4 need keypoint coordinates, which are not part of the Source Data.

### From the full evaluation data (available on reasonable request)

The keypoint annotations of the validation set, the keypoint predictions of every model and the per-frame keypoints
of all clips (no images or videos) are available from the authors on request (see the article's Data Availability
statement). They allow the per-instance and per-clip values of the Source Data themselves to be recomputed. With
the data in a folder `PKG` and the public SyRIP validation annotations (`person_keypoints_validate_infant.json`),
scored without the eye keypoints, which the NICU labels do not contain:

```bash
export DATA_ROOT=$PKG/data
mkdir -p $DATA_ROOT/syrip/annotations
python -c "import json,sys; d=json.load(open(sys.argv[1]))
for a in d['annotations']:
    a['keypoints'][3:9] = [0]*6; a['num_keypoints'] = sum(v > 0 for v in a['keypoints'][2::3])
json.dump(d, open(sys.argv[2], 'w'))" person_keypoints_validate_infant.json $DATA_ROOT/syrip/annotations/syrip_val.json
P=$PKG/predictions; T=$PKG/temporal; C=$PKG/clips; R=results
python scripts/temporal/clip_metrics.py --clips $C/sleep_clips.csv --keypoints $T/sleep/keypoints --out $R/temporal/sleep_per_clip.csv
python scripts/temporal/clip_metrics.py --clips $C/cross_infant_clips.csv --keypoints $T/cross_infant/keypoints --out $R/temporal/cross_infant_per_clip.csv
python scripts/temporal/cross_infant_analysis.py --per-clip $R/temporal/cross_infant_per_clip.csv --boxes $T/cross_infant/boxes --out $R/temporal/cross_infant
python scripts/temporal/interpolation_sensitivity.py --clips $C/sleep_clips.csv --keypoints $T/sleep/keypoints --out $R/temporal/interpolation_sensitivity
python scripts/temporal/swap_analysis.py --clips $C/sleep_clips.csv --keypoints $T/sleep/keypoints --out $R/temporal/swaps
python scripts/evaluation/pseudo_label_quality.py --eval-root $P --out $R/pseudo_label_quality
python scripts/analysis/full_metrics.py --eval-root $P --out $R/spatial
python scripts/evaluation/compare_models.py --eval-root $P --out $R/spatial
python scripts/analysis/statistics.py --results $R
python scripts/analysis/make_figures.py --results $R --out $R/figures
```

These steps reproduce the reported values exactly (about an hour on a CPU). The OpenPose rows of Tables S2-S4 are
scored from OpenPose's own result file with `scripts/evaluation/evaluate_result_file.py`.

| Paper item | Script (output under `results/`) |
|---|---|
| Table 3; primary (P1, P2), secondary (S1-S3) and descriptive tests | `analysis/statistics.py` (`statistics/main_results.*`, `all_tests.csv`) |
| Figures 3 and 4 | `analysis/make_figures.py` |
| Tables S2-S7, S19 (AP, AR, PCK of every model and subset) | `analysis/full_metrics.py` |
| Tables S8, S9, S15, S17, S18 (paired AP comparisons: students, architectures, second run, teachers, ablations) | `evaluation/compare_models.py` |
| Tables S10, S13 (sleep-state clips, all conditions incl. open incubator) | `temporal/clip_metrics.py`, `analysis/statistics.py` |
| Table S11 (interpolation sensitivity) | `temporal/interpolation_sensitivity.py` |
| Table S12 (cross-infant analysis) | `temporal/cross_infant_analysis.py` |
| Table S14 (per-joint velocity, frame-to-frame swaps) | `temporal/swap_analysis.py` |
| Table S16 (pseudo-label quality, left-right swaps) | `evaluation/pseudo_label_quality.py` |

## Training and inference

The remaining steps need the study's images and videos and the infant detector, which are not public (see the
paper's Data Availability statement); they document the procedure and can be applied to other data. Paths are set
with `DATA_ROOT`, `CKPT_ROOT` and `VIDEO_ROOT`; `scripts/run_all.sh` runs all stages in order. The clip lists and
infant identifiers are not released; the clip-selection scripts take the identifiers as arguments.

| Step | Script |
|---|---|
| Evaluation annotation files | `scripts/data/prepare_annotations.py` |
| Training (any config) | `scripts/train.py CONFIG --work-dir DIR` |
| Pseudo-labels, filtering, ablation sets | `scripts/pseudo_labels/generate.py`, `filter.py`, `make_ablation_sets.py` |
| Evaluation of a checkpoint, MediaPipe | `scripts/evaluation/evaluate.py`, `mediapipe_eval.py` |
| Clip selection, infant boxes, per-frame keypoints | `scripts/temporal/select_*_clips.py`, `detect_boxes.py`, `infer_keypoints.py` |

| Configs | Models |
|---|---|
| `configs/supervised_only/` | the six architectures trained on the RSD only (DarkPose-32 = teacher) |
| `configs/student/` | the six students, otherwise identical to `supervised_only/` |
| `configs/teacher_ablation/` | DarkPose-32 and ViTPose-B students of a DarkPose-48 or ViTPose-L teacher |
| `configs/ablations/` | 10/25/50 % of the pseudo-labels, filter 0.70 or none, RSD ×1 or ×5 |
| `configs/off_the_shelf/` | AGMA and Jahn et al. (2025) models, test only |

The CNNs are initialised from the AGMA infant models (backbone only), the ViTPose models from MAE-pretrained
backbones (downloaded automatically). The second training run uses `--cfg-options randomness.seed=1`. Retraining
reproduces the results only approximately, because GPU training is not bit-exact.

## Citation

```bibtex
@article{antal_temporally_stable_neonatal_pose,
  title   = {Temporally Stable Neonatal Pose Estimation via Large-Scale Pseudo-Labelling},
  author  = {Antal, {\'A}kos and J{\'a}noki, Imre Gergely and Mihajlik, P{\'e}ter and F{\"o}ldesy, P{\'e}ter and
             Varga, Judit and Szab{\'o}, Mikl{\'o}s and Zar{\'a}ndy, {\'A}kos},
  journal = {Scientific Reports},
  note    = {Under revision},
}
```

## License

This code is released under the Apache License 2.0; see LICENSE.
