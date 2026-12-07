""" Multi-person 2D pose estimation on images, a video file or a webcam.

Examples (run from the project root):
    python scripts/demo.py --video 0                                 # webcam
    python scripts/demo.py --video test.mp4 --save-video output.mp4  # video -> annotated video
    python scripts/demo.py --images photo1.jpg photo2.jpg --output-dir results/
    python scripts/demo.py --video test.mp4 --no-show --save-video output.mp4 --cpu   # headless

Keys in the preview window: Esc = quit, p = pause/resume.

Based on demo.py from Daniil Osokin's lightweight-human-pose-estimation.pytorch (Apache-2.0).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))  # project root

import cv2
import numpy as np
import torch

from models.with_mobilenet import PoseEstimationWithMobileNet
from modules.keypoints import extract_keypoints, group_keypoints
from modules.load_state import load_state
from modules.pose import Pose, track_poses
from val import normalize, pad_width

DEFAULT_CHECKPOINT = os.path.join(os.path.dirname(__file__), '..', 'checkpoint_iter_370000.pth')


class ImageReader(object):
    def __init__(self, file_names):
        self.file_names = file_names
        self.max_idx = len(file_names)

    def __iter__(self):
        self.idx = 0
        return self

    def __next__(self):
        if self.idx == self.max_idx:
            raise StopIteration
        img = cv2.imread(self.file_names[self.idx], cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            raise IOError('Image {} cannot be read'.format(self.file_names[self.idx]))
        self.idx = self.idx + 1
        return img


class VideoReader(object):
    def __init__(self, file_name):
        self.file_name = file_name
        try:  # OpenCV needs int to read from webcam
            self.file_name = int(file_name)
        except ValueError:
            pass
        self.fps = 30.0

    def __iter__(self):
        self.cap = cv2.VideoCapture(self.file_name)
        if not self.cap.isOpened():
            raise IOError('Video {} cannot be opened'.format(self.file_name))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        return self

    def __next__(self):
        was_read, img = self.cap.read()
        if not was_read:
            raise StopIteration
        return img


def infer_fast(net, img, net_input_height_size, stride, upsample_ratio, cpu,
               pad_value=(0, 0, 0), img_mean=np.array([128, 128, 128], np.float32), img_scale=np.float32(1/256)):
    height, width, _ = img.shape
    scale = net_input_height_size / height

    scaled_img = cv2.resize(img, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    scaled_img = normalize(scaled_img, img_mean, img_scale)
    min_dims = [net_input_height_size, max(scaled_img.shape[1], net_input_height_size)]
    padded_img, pad = pad_width(scaled_img, stride, pad_value, min_dims)

    tensor_img = torch.from_numpy(padded_img).permute(2, 0, 1).unsqueeze(0).float()
    if not cpu:
        tensor_img = tensor_img.cuda()

    with torch.no_grad():
        stages_output = net(tensor_img)

    stage2_heatmaps = stages_output[-2]
    heatmaps = np.transpose(stage2_heatmaps.squeeze().cpu().data.numpy(), (1, 2, 0))
    heatmaps = cv2.resize(heatmaps, (0, 0), fx=upsample_ratio, fy=upsample_ratio, interpolation=cv2.INTER_CUBIC)

    stage2_pafs = stages_output[-1]
    pafs = np.transpose(stage2_pafs.squeeze().cpu().data.numpy(), (1, 2, 0))
    pafs = cv2.resize(pafs, (0, 0), fx=upsample_ratio, fy=upsample_ratio, interpolation=cv2.INTER_CUBIC)

    return heatmaps, pafs, scale, pad


def detect_poses(net, img, height_size, cpu, stride=8, upsample_ratio=4):
    """ Runs the network on one BGR image and returns a list of Pose objects """
    num_keypoints = Pose.num_kpts
    heatmaps, pafs, scale, pad = infer_fast(net, img, height_size, stride, upsample_ratio, cpu)

    total_keypoints_num = 0
    all_keypoints_by_type = []
    for kpt_idx in range(num_keypoints):  # 19th for bg
        total_keypoints_num += extract_keypoints(heatmaps[:, :, kpt_idx], all_keypoints_by_type, total_keypoints_num)

    pose_entries, all_keypoints = group_keypoints(all_keypoints_by_type, pafs)
    for kpt_id in range(all_keypoints.shape[0]):
        all_keypoints[kpt_id, 0] = (all_keypoints[kpt_id, 0] * stride / upsample_ratio - pad[1]) / scale
        all_keypoints[kpt_id, 1] = (all_keypoints[kpt_id, 1] * stride / upsample_ratio - pad[0]) / scale
    current_poses = []
    for n in range(len(pose_entries)):
        if len(pose_entries[n]) == 0:
            continue
        pose_keypoints = np.ones((num_keypoints, 2), dtype=np.int32) * -1
        for kpt_id in range(num_keypoints):
            if pose_entries[n][kpt_id] != -1.0:  # keypoint was found
                pose_keypoints[kpt_id, 0] = int(all_keypoints[int(pose_entries[n][kpt_id]), 0])
                pose_keypoints[kpt_id, 1] = int(all_keypoints[int(pose_entries[n][kpt_id]), 1])
        current_poses.append(Pose(pose_keypoints, pose_entries[n][18]))
    return current_poses


def draw_poses(img, poses, track):
    """ Draws skeletons, bounding boxes and (optionally) track ids on a copy of img """
    orig_img = img.copy()
    for pose in poses:
        pose.draw(img)
    img = cv2.addWeighted(orig_img, 0.6, img, 0.4, 0)
    for pose in poses:
        cv2.rectangle(img, (pose.bbox[0], pose.bbox[1]),
                      (pose.bbox[0] + pose.bbox[2], pose.bbox[1] + pose.bbox[3]), (0, 255, 0))
        if track:
            cv2.putText(img, 'id: {}'.format(pose.id), (pose.bbox[0], pose.bbox[1] - 16),
                        cv2.FONT_HERSHEY_COMPLEX, 0.5, (0, 0, 255))
    return img


def run_demo(net, image_provider, height_size, cpu, track, smooth,
             show=True, output_dir=None, save_video=None):
    net = net.eval()
    if not cpu:
        net = net.cuda()
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    previous_poses = []
    writer = None
    delay = 1
    cnt = 0
    for img in image_provider:
        current_poses = detect_poses(net, img, height_size, cpu)
        if track:
            track_poses(previous_poses, current_poses, smooth=smooth)
            previous_poses = current_poses
        img = draw_poses(img, current_poses, track)

        if output_dir:
            cv2.imwrite(os.path.join(output_dir, f'{cnt}.jpg'), img)
        if save_video:
            if writer is None:
                h, w = img.shape[:2]
                fps = getattr(image_provider, 'fps', 30.0)
                writer = cv2.VideoWriter(save_video, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
            writer.write(img)
        cnt += 1
        print(f'\rframe {cnt}: {len(current_poses)} person(s)', end='', flush=True)

        if show:
            cv2.imshow('Lightweight Human Pose Estimation (Esc to quit)', img)
            key = cv2.waitKey(delay)
            if key == 27:  # esc
                break
            elif key == 112:  # 'p'
                delay = 0 if delay == 1 else 1
    print()
    if writer is not None:
        writer.release()
        print(f'Saved video to {save_video}')
    if output_dir:
        print(f'Saved {cnt} frame(s) to {output_dir}')
    if show:
        cv2.destroyAllWindows()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Lightweight human pose estimation demo')
    parser.add_argument('--checkpoint-path', type=str, default=DEFAULT_CHECKPOINT,
                        help='path to the checkpoint (default: checkpoint_iter_370000.pth in the project root)')
    parser.add_argument('--height-size', type=int, default=256, help='network input layer height size')
    parser.add_argument('--video', type=str, default='', help='path to video file or camera id')
    parser.add_argument('--images', nargs='+', default='', help='path to input image(s)')
    parser.add_argument('--cpu', action='store_true', help='run network inference on cpu')
    parser.add_argument('--track', type=int, default=1, help='track pose id in video')
    parser.add_argument('--smooth', type=int, default=1, help='smooth pose keypoints')
    parser.add_argument('--no-show', action='store_true', help='do not open a preview window')
    parser.add_argument('--output-dir', type=str, default=None, help='save annotated frames to this folder')
    parser.add_argument('--save-video', type=str, default=None, help='save annotated output as this .mp4 file')
    args = parser.parse_args()

    if args.video == '' and args.images == '':
        raise ValueError('Either --video or --images has to be provided')
    if not os.path.isfile(args.checkpoint_path):
        raise SystemExit(f"Checkpoint not found: {args.checkpoint_path}\n"
                         f"Download it first: python scripts/download_model.py")
    if not args.cpu and not torch.cuda.is_available():
        print('CUDA not available, running on CPU')
        args.cpu = True

    net = PoseEstimationWithMobileNet()
    checkpoint = torch.load(args.checkpoint_path, map_location='cpu', weights_only=False)
    load_state(net, checkpoint)

    frame_provider = ImageReader(args.images)
    if args.video != '':
        frame_provider = VideoReader(args.video)
    else:
        args.track = 0

    run_demo(net, frame_provider, args.height_size, args.cpu, args.track, args.smooth,
             show=not args.no_show, output_dir=args.output_dir, save_video=args.save_video)
