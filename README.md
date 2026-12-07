# Human Pose Estimation Using Deep Learning

Real-time **multi-person 2D human pose estimation** from images, videos or a webcam. Each person in the frame gets an 18-keypoint skeleton (nose, neck, shoulders, elbows, wrists, hips, knees, ankles, eyes, ears), a bounding box and a tracking ID that stays the same across video frames.

The model is **Lightweight OpenPose**, a MobileNet-based version of OpenPose that runs in real time on a CPU. I used it to build the inference pipeline: video annotation, pose tracking and smoothing, then export to **ONNX** and **OpenVINO** for optimised CPU inference.

<p align="center">
  <img src="test/120.jpg" width="45%" alt="Pose estimation result">
  <img src="test/300.jpg" width="45%" alt="Pose estimation result">
</p>

*Frames from `rishi.mp4`, the annotated output of the sample video `test.mp4`. All 340 output frames are in [`test/`](test).*

---

## Features

- **Multi-person** keypoint detection with Part Affinity Fields (PAFs), with no separate person detector needed
- **Pose tracking** across frames (persistent IDs) with **One-Euro-filter** smoothing to reduce jitter
- Works on **images, video files and webcams**; saves annotated frames and/or an `.mp4`
- **Pretrained on COCO** (≈40% AP on COCO val), with the weights downloaded automatically
- **Export to ONNX → OpenVINO IR** for fast CPU deployment
- Full **training pipeline** on COCO 2017 (MobileNet v1 initialisation → refinement stages)

## Tech stack

Python · PyTorch · OpenCV · NumPy · ONNX · OpenVINO · pycocotools (training/eval)

---

## Quick start

```bash
git clone https://github.com/Rishabh-Namdev/Human_Pose_Estimation_Using_Deep_learning.git
cd Human_Pose_Estimation_Using_Deep_learning
```

### Option A: one-command launcher

On first run it creates a virtual environment, installs the requirements and downloads the pretrained model.

| | macOS / Linux | Windows |
|---|---|---|
| Webcam | `bash run.sh` | `run.bat` |
| Annotate a video | `bash run.sh video test.mp4 output.mp4` | `run.bat video test.mp4 output.mp4` |
| Annotate images | `bash run.sh images photo.jpg` | `run.bat images photo.jpg` |

### Option B: manual

```bash
pip install -r requirements.txt
python scripts/download_model.py                 # -> checkpoint_iter_370000.pth

python scripts/demo.py --video 0                 # webcam (Esc to quit, p to pause)
python scripts/demo.py --video test.mp4 --save-video output.mp4
python scripts/demo.py --images a.jpg b.jpg --output-dir results/
```

Useful flags: `--cpu` (force CPU), `--no-show` (headless, e.g. on a server), `--height-size 256` (network input height; larger is more accurate but slower), `--track 0` / `--smooth 0`.

### Option C: Google Colab

Open [`Human_Pose_Estimation_Using_Deep_learning.ipynb`](Human_Pose_Estimation_Using_Deep_learning.ipynb) in Colab. It clones the repo, runs the demo on the sample video, then exports the model to ONNX and OpenVINO.

---

## How it works

```
image ─► MobileNet v1 backbone ─► CPM ─► initial stage ─► refinement stage ─┬─► 19 keypoint heatmaps
                                                                           └─► 38 part affinity fields (PAFs)
heatmaps ─► peak detection (NMS) ─► candidate keypoints
PAFs     ─► score every candidate limb ─► greedy grouping ─► one skeleton per person
video    ─► match skeletons across frames (OKS similarity) ─► IDs + One-Euro smoothing
```

1. **Backbone:** a lightweight MobileNet v1 (with dilated convolutions) extracts features at 1/8 resolution.
2. **Two-branch heads** predict keypoint **heatmaps** (where each joint is) and **PAFs** (2D vector fields that point along each limb).
3. **Grouping:** for every limb type, candidate joint pairs are scored by integrating the PAF along the segment between them. The best non-conflicting pairs are greedily assembled into full skeletons.
4. **Tracking:** in videos, each skeleton is matched to the previous frame's skeletons by keypoint similarity. Matched skeletons keep their ID, and their keypoints are smoothed with a One-Euro filter.

## Export to ONNX / OpenVINO

```bash
python scripts/convert_to_onnx.py --checkpoint-path checkpoint_iter_370000.pth   # -> human-pose-estimation.onnx
pip install openvino
python -c "import openvino as ov; ov.save_model(ov.convert_model('human-pose-estimation.onnx'), 'human-pose-estimation.xml')"
```

This produces `human-pose-estimation.xml` + `.bin` (OpenVINO IR) for real-time inference on Intel CPUs.

## Training (optional)

Training needs the [COCO 2017](https://cocodataset.org/#download) dataset (train, val and annotations) and a GPU.

```bash
# 1. convert annotations
python scripts/prepare_train_labels.py --labels <COCO>/annotations/person_keypoints_train2017.json
python scripts/make_val_subset.py      --labels <COCO>/annotations/person_keypoints_val2017.json

# 2. train from ImageNet MobileNet v1 weights (mobilenet_sgd_68.848.pth.tar, see link below)
python scripts/train.py --train-images-folder <COCO>/train2017/ --prepared-train-labels prepared_train_annotation.pkl \
    --val-labels val_subset.json --val-images-folder <COCO>/val2017/ \
    --checkpoint-path mobilenet_sgd_68.848.pth.tar --from-mobilenet

# 3. evaluate (COCO AP)
python scripts/val.py --labels <COCO>/annotations/person_keypoints_val2017.json \
    --images-folder <COCO>/val2017 --checkpoint-path checkpoint_iter_370000.pth
```

The full three-stage schedule and the MobileNet weights link are in the [upstream training guide](https://github.com/Daniil-Osokin/lightweight-human-pose-estimation.pytorch#training).

---

## Project structure

```
├── models/with_mobilenet.py      # network: MobileNet backbone + CPM + initial/refinement stages
├── modules/
│   ├── keypoints.py              # heatmap peak extraction + PAF-based grouping
│   ├── pose.py                   # Pose class, drawing, tracking across frames
│   ├── one_euro_filter.py        # keypoint smoothing
│   ├── conv.py, loss.py, ...     # building blocks
├── datasets/                     # COCO dataset + augmentations (training)
├── scripts/
│   ├── demo.py                   # run on webcam / video / images
│   ├── download_model.py         # fetch pretrained COCO checkpoint
│   ├── convert_to_onnx.py        # export for ONNX / OpenVINO
│   ├── train.py, val.py          # training and COCO evaluation
│   └── prepare_train_labels.py, make_val_subset.py
├── test.mp4                      # sample input video
├── rishi.mp4                     # annotated output of test.mp4
├── test/                         # annotated output frames
├── Human_Pose_Estimation_Using_Deep_learning.ipynb   # Colab walkthrough
└── run.sh / run.bat              # one-command launchers
```

## Credits & license

This project builds on **[Lightweight OpenPose](https://github.com/Daniil-Osokin/lightweight-human-pose-estimation.pytorch)** by Daniil Osokin. The network, keypoint grouping, tracking and training code come from that repository, as does the pretrained COCO checkpoint.

- Paper: D. Osokin, [*Real-time 2D Multi-Person Pose Estimation on CPU: Lightweight OpenPose*](https://arxiv.org/abs/1811.12004), 2018
- Original method: Z. Cao et al., [*OpenPose: Realtime Multi-Person 2D Pose Estimation using Part Affinity Fields*](https://arxiv.org/abs/1611.08050)

Licensed under the [Apache License 2.0](LICENSE), the same license as the upstream project. See [`NOTICE`](NOTICE) for attribution details.
