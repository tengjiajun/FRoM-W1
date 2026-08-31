import argparse
import inspect
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation as sRot


# SMPL kinematic tree (24 joints)
SMPL_PARENT = [
    -1,
    0,
    0,
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    9,
    9,
    12,
    13,
    14,
    16,
    17,
    18,
    19,
    20,
    21,
]

# Coloring by side
LEFT_JOINTS = {1, 4, 7, 10, 13, 16, 18, 20, 22}
RIGHT_JOINTS = {2, 5, 8, 11, 14, 17, 19, 21, 23}


def _compat_patch_for_chumpy():
    # chumpy/smplx compatibility on modern numpy/python
    np.bool = np.bool_
    np.int = int
    np.float = float
    np.complex = complex
    np.object = object
    np.unicode = str
    np.str = str
    inspect.getargspec = inspect.getfullargspec


def _load_joints_from_npz(npz_path: Path, apply_retarget_frame_fix: bool = False) -> np.ndarray:
    _compat_patch_for_chumpy()

    # Ensure retarget root is importable when running from scripts/.
    retarget_root = Path(__file__).resolve().parents[1]
    if str(retarget_root) not in sys.path:
        sys.path.insert(0, str(retarget_root))

    from body_retarget.smpl_parser import SMPL_Parser

    data = dict(np.load(npz_path, allow_pickle=True))
    poses = np.asarray(data["poses"][:, :72], dtype=np.float32).copy()
    trans = np.asarray(data["trans"], dtype=np.float32).copy()

    if apply_retarget_frame_fix:
        # Optional: keep consistent with load_amass_data() convention used in retarget flow.
        poses[:, :3] = (
            sRot.from_quat([0.5, 0.5, 0.5, 0.5]) * sRot.from_rotvec(poses[:, :3])
        ).as_rotvec()

    smpl = SMPL_Parser(model_path="models/smpl", gender="neutral")
    _, joints = smpl.get_joints_verts(
        torch.from_numpy(poses).float(),
        torch.zeros((1, 10), dtype=torch.float32),
        torch.from_numpy(trans).float(),
    )
    return joints.detach().cpu().numpy()  # (T, 24, 3)


def _project_xy(joints_xyz: np.ndarray, width: int, height: int, pad: int) -> np.ndarray:
    # Use x-horizontal, y-vertical (world up).
    x = joints_xyz[..., 0]
    y = joints_xyz[..., 1]

    xmin, xmax = float(x.min()), float(x.max())
    ymin, ymax = float(y.min()), float(y.max())

    sx = (width - 2 * pad) / max(1e-6, (xmax - xmin))
    sy = (height - 2 * pad) / max(1e-6, (ymax - ymin))
    s = min(sx, sy) * 0.92

    cx, cy = (xmin + xmax) * 0.5, (ymin + ymax) * 0.5
    out = np.zeros((joints_xyz.shape[0], joints_xyz.shape[1], 2), dtype=np.float32)
    out[..., 0] = (x - cx) * s + width * 0.5
    out[..., 1] = height * 0.5 - (y - cy) * s
    return out


def _draw_frame(draw: ImageDraw.ImageDraw, pts: np.ndarray, ground_y: float):
    # background
    draw.rectangle((0, 0, 10_000, 10_000), fill=(240, 240, 240))
    draw.rectangle((70, ground_y, 690, ground_y + 70), fill=(190, 190, 190))

    for j in range(1, len(SMPL_PARENT)):
        p = SMPL_PARENT[j]
        if p < 0:
            continue
        p0 = tuple(pts[p])
        p1 = tuple(pts[j])
        if j in LEFT_JOINTS:
            color = (20, 60, 255)
        elif j in RIGHT_JOINTS:
            color = (235, 30, 30)
        else:
            color = (10, 10, 10)
        draw.line((p0, p1), fill=color, width=6)

    # pelvis marker
    r = 5
    c = pts[0]
    draw.ellipse((c[0] - r, c[1] - r, c[0] + r, c[1] + r), fill=(20, 20, 20))


def render_stickman_gif(
    npz_path: Path,
    out_gif: Path,
    width: int = 760,
    height: int = 760,
    fps: int = 30,
    step: int = 1,
    apply_retarget_frame_fix: bool = False,
):
    joints = _load_joints_from_npz(npz_path, apply_retarget_frame_fix=apply_retarget_frame_fix)  # (T,24,3)
    pts_all = _project_xy(joints, width=width, height=height, pad=80)

    foot_ids = [7, 8, 10, 11]
    foot_y = pts_all[:, foot_ids, 1]
    ground_y = float(np.percentile(foot_y, 95)) + 20.0

    frames = []
    for t in range(0, joints.shape[0], max(1, step)):
        img = Image.new("RGB", (width, height), (240, 240, 240))
        draw = ImageDraw.Draw(img)
        _draw_frame(draw, pts_all[t], ground_y=ground_y)
        frames.append(img)

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(1, int(round(1000 / max(1, fps))))
    frames[0].save(
        out_gif,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
        disposal=2,
    )
    print(out_gif)
    print({"frames": len(frames), "step": step, "fps": fps})


def parse_args():
    parser = argparse.ArgumentParser(description="Render SMPL npz as a stickman gif.")
    parser.add_argument("--input", required=True, help="Input smplx npz path.")
    parser.add_argument("--output", default="", help="Output gif path.")
    parser.add_argument("--width", type=int, default=760)
    parser.add_argument("--height", type=int, default=760)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument(
        "--apply-retarget-frame-fix",
        action="store_true",
        help="Apply retarget frame rotation (same as load_amass_data). Default: off for natural npz view.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    in_path = Path(args.input).resolve()
    out_path = (
        Path(args.output).resolve()
        if args.output
        else in_path.with_name(in_path.stem + "_stickman.gif").resolve()
    )
    render_stickman_gif(
        npz_path=in_path,
        out_gif=out_path,
        width=args.width,
        height=args.height,
        fps=args.fps,
        step=args.step,
        apply_retarget_frame_fix=bool(args.apply_retarget_frame_fix),
    )


if __name__ == "__main__":
    main()
