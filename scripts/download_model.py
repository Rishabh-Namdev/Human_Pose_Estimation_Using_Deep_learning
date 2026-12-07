""" Downloads the pretrained Lightweight OpenPose checkpoint (trained on COCO, ~40% AP).

Usage (from the project root):
    python scripts/download_model.py
"""
import os
import sys
import urllib.request

URL = ('https://download.01.org/opencv/openvino_training_extensions/models/'
       'human_pose_estimation/checkpoint_iter_370000.pth')
DEST = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'checkpoint_iter_370000.pth'))


def progress(block_num, block_size, total_size):
    if total_size > 0:
        done = min(block_num * block_size, total_size)
        print(f'\r  {done / 1e6:5.1f} / {total_size / 1e6:.1f} MB', end='', flush=True)


def main():
    if os.path.isfile(DEST) and os.path.getsize(DEST) > 0:
        print(f'Checkpoint already present: {DEST}')
        return
    print(f'Downloading pretrained model\n  from {URL}\n  to   {DEST}')
    tmp = DEST + '.part'
    try:
        urllib.request.urlretrieve(URL, tmp, progress)
    except Exception as e:  # network errors, 404, ...
        if os.path.exists(tmp):
            os.remove(tmp)
        sys.exit(f'\nDownload failed ({e}). Download the file manually from the URL above '
                 f'and place it in the project root.')
    os.replace(tmp, DEST)
    print('\nDone.')


if __name__ == '__main__':
    main()
