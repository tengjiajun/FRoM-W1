import argparse
from pathlib import Path

import joblib
import mujoco
import numpy as np
from PIL import Image


def load_motion(pkl_path: Path):
    data = joblib.load(pkl_path)
    if "motion 0" in data:
        return data["motion 0"]
    return data


def make_camera(
    root_positions: np.ndarray,
    azimuth: float,
    elevation: float,
    distance_scale: float,
    min_distance: float,
    lookat_height: float,
):
    mins = root_positions.min(axis=0)
    maxs = root_positions.max(axis=0)
    center = (mins + maxs) / 2.0
    span = float(np.linalg.norm(maxs[[0, 2]] - mins[[0, 2]]))

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = np.array([center[0], lookat_height, center[2]])
    cam.distance = max(min_distance, 2.2 + span * distance_scale)
    cam.azimuth = azimuth
    cam.elevation = elevation
    return cam


def frame_to_qpos(motion, frame_idx: int, model_nq: int):
    qpos = np.zeros(model_nq, dtype=np.float64)
    qpos[:3] = motion["root_trans_offset"][frame_idx]

    quat_xyzw = np.asarray(motion["root_rot"][frame_idx], dtype=np.float64)
    qpos[3:7] = np.array(
        [quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]], dtype=np.float64
    )
    qpos[7:] = np.asarray(motion["dof"][frame_idx], dtype=np.float64)
    return qpos


def configure_lighting(model, ambient: float, diffuse: float, specular: float):
    model.vis.headlight.ambient[:] = np.full(3, ambient, dtype=np.float32)
    model.vis.headlight.diffuse[:] = np.full(3, diffuse, dtype=np.float32)
    model.vis.headlight.specular[:] = np.full(3, specular, dtype=np.float32)


def adjust_image_brightness(frame: np.ndarray, exposure: float, gamma: float) -> np.ndarray:
    image = np.asarray(frame, dtype=np.float32) / 255.0
    image = np.clip(image * exposure, 0.0, 1.0)
    if gamma != 1.0:
        image = np.power(image, gamma)
    return np.clip(image * 255.0, 0, 255).astype(np.uint8)


def fit_subject_to_frame(frame: np.ndarray, margin_ratio: float, threshold: int = 12) -> np.ndarray:
    mask = np.max(frame, axis=2) > threshold
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return frame

    height, width = frame.shape[:2]
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    subject_w = max(1, x1 - x0)
    subject_h = max(1, y1 - y0)
    margin = max(0.0, float(margin_ratio))

    crop_w = int(round(subject_w * (1.0 + margin * 2.0)))
    crop_h = int(round(subject_h * (1.0 + margin * 2.0)))
    target_aspect = width / height
    crop_aspect = crop_w / max(1, crop_h)
    if crop_aspect < target_aspect:
        crop_w = int(round(crop_h * target_aspect))
    else:
        crop_h = int(round(crop_w / target_aspect))

    cx = (x0 + x1) // 2
    cy = (y0 + y1) // 2
    left = max(0, cx - crop_w // 2)
    top = max(0, cy - crop_h // 2)
    right = min(width, left + crop_w)
    bottom = min(height, top + crop_h)
    left = max(0, right - crop_w)
    top = max(0, bottom - crop_h)

    crop = frame[top:bottom, left:right]
    image = Image.fromarray(crop)
    image = image.resize((width, height), Image.Resampling.LANCZOS)
    return center_subject(np.asarray(image, dtype=np.uint8), threshold=threshold)


def center_subject(frame: np.ndarray, threshold: int = 12) -> np.ndarray:
    mask = np.max(frame, axis=2) > threshold
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return frame

    height, width = frame.shape[:2]
    cx = (int(xs.min()) + int(xs.max())) // 2
    cy = (int(ys.min()) + int(ys.max())) // 2
    shift_x = width // 2 - cx
    shift_y = height // 2 - cy

    output = np.zeros_like(frame)
    src_x0 = max(0, -shift_x)
    src_x1 = min(width, width - shift_x) if shift_x >= 0 else width
    dst_x0 = max(0, shift_x)
    dst_x1 = dst_x0 + (src_x1 - src_x0)

    src_y0 = max(0, -shift_y)
    src_y1 = min(height, height - shift_y) if shift_y >= 0 else height
    dst_y0 = max(0, shift_y)
    dst_y1 = dst_y0 + (src_y1 - src_y0)

    output[dst_y0:dst_y1, dst_x0:dst_x1] = frame[src_y0:src_y1, src_x0:src_x1]
    return output


def render_gif(
    pkl_path: Path,
    xml_path: Path,
    output_path: Path,
    width: int,
    height: int,
    fps: int | None,
    step: int,
    ambient: float,
    diffuse: float,
    specular: float,
    exposure: float,
    gamma: float,
    camera_azimuth: float,
    camera_elevation: float,
    camera_distance_scale: float,
    camera_min_distance: float,
    camera_lookat_height: float,
    auto_fit: bool,
    auto_fit_margin: float,
):
    motion = load_motion(pkl_path)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    configure_lighting(model, ambient=ambient, diffuse=diffuse, specular=specular)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height, width)
    camera = make_camera(
        np.asarray(motion["root_trans_offset"]),
        azimuth=camera_azimuth,
        elevation=camera_elevation,
        distance_scale=camera_distance_scale,
        min_distance=camera_min_distance,
        lookat_height=camera_lookat_height,
    )

    if model.nq != 7 + motion["dof"].shape[1]:
        raise ValueError(
            f"XML expects nq={model.nq}, but motion provides {motion['dof'].shape[1]} DOF."
        )

    frame_ids = range(0, len(motion["dof"]), step)
    frames = []
    for frame_idx in frame_ids:
        data.qpos[:] = frame_to_qpos(motion, frame_idx, model.nq)
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=camera)
        frame = adjust_image_brightness(renderer.render(), exposure=exposure, gamma=gamma)
        if auto_fit:
            frame = fit_subject_to_frame(frame, margin_ratio=auto_fit_margin)
        frames.append(Image.fromarray(frame))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_fps = fps or max(1, int(motion.get("fps", 30) / step))
    duration_ms = int(round(1000 / save_fps))
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )
    renderer.close()


def main():
    script_dir = Path(__file__).resolve().parent
    retarget_dir = script_dir.parent

    parser = argparse.ArgumentParser(
        description="Render a retargeted robot motion pickle into a GIF."
    )
    parser.add_argument(
        "--input",
        default=str(retarget_dir / "data" / "output" / "0_feats_out.pkl"),
        help="Input robot motion .pkl file",
    )
    parser.add_argument(
        "--xml",
        default=str(retarget_dir / "assets" / "robot" / "g1" / "g1_29dof.xml"),
        help="MuJoCo XML used to render the motion",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Output GIF path. Defaults to the input path with a .gif suffix.",
    )
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument(
        "--fps",
        type=int,
        default=None,
        help="Output GIF fps. Defaults to the motion fps after frame skipping.",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=1,
        help="Render every Nth frame to reduce GIF size.",
    )
    parser.add_argument("--ambient", type=float, default=0.8, help="Headlight ambient intensity.")
    parser.add_argument("--diffuse", type=float, default=1.0, help="Headlight diffuse intensity.")
    parser.add_argument("--specular", type=float, default=0.3, help="Headlight specular intensity.")
    parser.add_argument("--exposure", type=float, default=1.8, help="Post-render exposure multiplier.")
    parser.add_argument("--gamma", type=float, default=0.85, help="Post-render gamma; lower values brighten shadows.")
    parser.add_argument("--camera-azimuth", type=float, default=180.0, help="Camera azimuth. 180 usually shows H1 from the front.")
    parser.add_argument("--camera-elevation", type=float, default=-8.0, help="Camera elevation.")
    parser.add_argument("--camera-distance-scale", type=float, default=1.4, help="Extra distance for moving motions.")
    parser.add_argument("--camera-min-distance", type=float, default=4.0, help="Minimum camera distance.")
    parser.add_argument("--camera-lookat-height", type=float, default=0.8, help="Camera look-at height in meters.")
    parser.add_argument("--auto-fit", action="store_true", help="Crop around the visible robot and recenter it.")
    parser.add_argument("--auto-fit-margin", type=float, default=0.18, help="Subject margin used by --auto-fit.")

    args = parser.parse_args()
    input_path = Path(args.input).resolve()
    xml_path = Path(args.xml).resolve()
    output_path = (
        Path(args.output).resolve()
        if args.output
        else input_path.with_suffix(".gif").resolve()
    )

    render_gif(
        pkl_path=input_path,
        xml_path=xml_path,
        output_path=output_path,
        width=args.width,
        height=args.height,
        fps=args.fps,
        step=args.step,
        ambient=args.ambient,
        diffuse=args.diffuse,
        specular=args.specular,
        exposure=args.exposure,
        gamma=args.gamma,
        camera_azimuth=args.camera_azimuth,
        camera_elevation=args.camera_elevation,
        camera_distance_scale=args.camera_distance_scale,
        camera_min_distance=args.camera_min_distance,
        camera_lookat_height=args.camera_lookat_height,
        auto_fit=args.auto_fit,
        auto_fit_margin=args.auto_fit_margin,
    )
    print(output_path)


if __name__ == "__main__":
    main()
