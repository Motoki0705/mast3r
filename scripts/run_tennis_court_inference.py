#!/usr/bin/env python3
import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from PIL import Image, ImageDraw
from PIL.ImageOps import exif_transpose
from scipy.spatial.transform import Rotation
import trimesh

from mast3r.cloud_opt.sparse_ga import sparse_global_alignment
from mast3r.image_pairs import make_pairs
from mast3r.model import AsymmetricMASt3R
from mast3r.utils.misc import hash_md5

import mast3r.utils.path_to_dust3r  # noqa: F401
from dust3r.utils.image import load_images
from dust3r.utils.device import to_numpy
from dust3r.viz import CAM_COLORS, OPENGL, add_scene_cam


def parse_args() -> argparse.Namespace:
    default_output_dir = REPO_ROOT / "results" / "scene"
    parser = argparse.ArgumentParser(description="Run MASt3R-SfM on tennis_court and build viewer assets.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Dataset root containing images/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_output_dir,
        help="Directory where all artifacts are written.",
    )
    parser.add_argument(
        "--model-name",
        default="naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric",
        help="HF model id or local checkpoint path.",
    )
    parser.add_argument("--device", default="cuda", help="Torch device.")
    parser.add_argument("--image-size", type=int, default=512, help="Long side resize used by MASt3R.")
    parser.add_argument("--scene-graph", default="swin", choices=["swin", "logwin", "complete"], help="Pairing strategy.")
    parser.add_argument("--winsize", type=int, default=3, help="Window size for swin/logwin.")
    parser.add_argument("--shared-intrinsics", action="store_true", help="Optimize one intrinsic matrix for all images.")
    parser.add_argument("--lr1", type=float, default=0.07)
    parser.add_argument("--niter1", type=int, default=150)
    parser.add_argument("--lr2", type=float, default=0.01)
    parser.add_argument("--niter2", type=int, default=150)
    parser.add_argument("--matching-conf-thr", type=float, default=2.0)
    parser.add_argument("--min-conf-thr", type=float, default=1.5)
    parser.add_argument("--cam-size", type=float, default=0.03)
    parser.add_argument("--max-points", type=int, default=50000, help="Max sparse points embedded into viewer JSON.")
    parser.add_argument("--max-match-viz", type=int, default=120, help="Max correspondences drawn per pair image.")
    return parser.parse_args()


class SceneState:
    def __init__(self, sparse_ga, cache_dir: Path, outfile_name: Path):
        self.sparse_ga = sparse_ga
        self.cache_dir = cache_dir
        self.outfile_name = outfile_name


def ensure_dirs(output_dir: Path) -> dict[str, Path]:
    paths = {
        "root": output_dir,
        "cache": output_dir / "cache",
        "pair_matches": output_dir / "pair_matches",
        "viewer": output_dir / "viewer",
        "viewer_images": output_dir / "viewer" / "images",
        "viewer_data": output_dir / "viewer" / "data",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def build_scene_graph(scene_graph: str, winsize: int) -> str:
    if scene_graph == "complete":
        return "complete"
    return f"{scene_graph}-{winsize}-noncyclic"


def list_image_files(images_dir: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png"}
    return sorted(path for path in images_dir.iterdir() if path.suffix.lower() in exts)


def unique_pairs(pairs) -> list[tuple[dict, dict]]:
    seen = set()
    uniq = []
    for img1, img2 in pairs:
        key = tuple(sorted((img1["idx"], img2["idx"])))
        if key in seen:
            continue
        seen.add(key)
        uniq.append((img1, img2))
    return uniq


def downsample_points(points: np.ndarray, colors: np.ndarray, max_points: int) -> tuple[np.ndarray, np.ndarray]:
    if len(points) <= max_points:
        return points, colors
    rng = np.random.default_rng(0)
    idx = rng.choice(len(points), size=max_points, replace=False)
    return points[idx], colors[idx]


def save_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    colors = np.clip(colors * 255.0 if colors.max() <= 1.0 else colors, 0, 255).astype(np.uint8)
    with path.open("w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        for xyz, rgb in zip(points, colors):
            f.write(f"{xyz[0]} {xyz[1]} {xyz[2]} {int(rgb[0])} {int(rgb[1])} {int(rgb[2])}\n")


def export_scene_glb(scene_state: SceneState, outfile: Path, min_conf_thr: float, cam_size: float) -> str:
    scene = scene_state.sparse_ga
    rgbimg = scene.imgs
    focals = scene.get_focals().cpu()
    cams2world = scene.get_im_poses().cpu()
    pts3d, _, confs = to_numpy(scene.get_dense_pts3d(clean_depth=True))
    masks = to_numpy([c > min_conf_thr for c in confs])

    pts3d = to_numpy(pts3d)
    imgs = to_numpy(rgbimg)
    focals = to_numpy(focals)
    cams2world = to_numpy(cams2world)

    glb_scene = trimesh.Scene()
    pts = np.concatenate([p[m.ravel()] for p, m in zip(pts3d, masks)]).reshape(-1, 3)
    col = np.concatenate([p[m] for p, m in zip(imgs, masks)]).reshape(-1, 3)
    valid_msk = np.isfinite(pts.sum(axis=1))
    point_cloud = trimesh.PointCloud(
        pts[valid_msk],
        colors=np.clip(col[valid_msk] * 255.0 if col.max() <= 1.0 else col[valid_msk], 0, 255).astype(np.uint8),
    )
    glb_scene.add_geometry(point_cloud)

    for idx, pose_c2w in enumerate(cams2world):
        add_scene_cam(
            glb_scene,
            pose_c2w,
            CAM_COLORS[idx % len(CAM_COLORS)],
            imgs[idx],
            focals[idx],
            imsize=imgs[idx].shape[1::-1],
            screen_width=cam_size,
        )

    rot = np.eye(4)
    rot[:3, :3] = Rotation.from_euler("y", np.deg2rad(180)).as_matrix()
    glb_scene.apply_transform(np.linalg.inv(cams2world[0] @ OPENGL @ rot))
    glb_scene.export(file_obj=str(outfile))
    return str(outfile)


def make_preview(src: Path, dst: Path, max_side: int = 1400) -> tuple[int, int]:
    with Image.open(src) as img:
        img = img.convert("RGB")
        w, h = img.size
        scale = min(1.0, max_side / max(w, h))
        if scale < 1.0:
            img = img.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)
        img.save(dst, quality=90)
        return img.size


def hash_to_name_map(image_files: list[Path]) -> dict[str, str]:
    return {hash_md5(str(path)): path.name for path in image_files}


def processed_to_original_coords(points: np.ndarray, image_path: Path, image_size: int, patch_size: int = 16) -> np.ndarray:
    with Image.open(image_path) as src:
        src = exif_transpose(src)
        orig_w, orig_h = src.size

    scale = image_size / max(orig_w, orig_h)
    resized_w = int(round(orig_w * scale))
    resized_h = int(round(orig_h * scale))
    cx, cy = resized_w // 2, resized_h // 2
    halfw = ((2 * cx) // patch_size) * patch_size / 2
    halfh = ((2 * cy) // patch_size) * patch_size / 2
    if resized_w == resized_h:
        halfh = 3 * halfw / 4
    left = cx - halfw
    top = cy - halfh

    mapped = points.astype(np.float32).copy()
    mapped[:, 0] = (mapped[:, 0] + left) * (orig_w / resized_w)
    mapped[:, 1] = (mapped[:, 1] + top) * (orig_h / resized_h)
    mapped[:, 0] = np.clip(mapped[:, 0], 0, orig_w - 1)
    mapped[:, 1] = np.clip(mapped[:, 1], 0, orig_h - 1)
    return mapped


def draw_pair_matches(path1: Path, path2: Path, xy1: np.ndarray, xy2: np.ndarray, out_path: Path, max_draw: int, image_size: int) -> None:
    xy1 = processed_to_original_coords(xy1, path1, image_size=image_size)
    xy2 = processed_to_original_coords(xy2, path2, image_size=image_size)

    with Image.open(path1) as img1:
        img1 = exif_transpose(img1).convert("RGB")
        with Image.open(path2) as img2:
            img2 = exif_transpose(img2).convert("RGB")
            h = max(img1.height, img2.height)
            canvas = Image.new("RGB", (img1.width + img2.width, h), color=(0, 0, 0))
            canvas.paste(img1, (0, 0))
            canvas.paste(img2, (img1.width, 0))
            draw = ImageDraw.Draw(canvas, "RGBA")
            if len(xy1) > max_draw:
                idx = np.linspace(0, len(xy1) - 1, max_draw, dtype=int)
                xy1 = xy1[idx]
                xy2 = xy2[idx]
            for i, (p1, p2) in enumerate(zip(xy1, xy2)):
                hue = i / max(1, len(xy1) - 1)
                color = tuple(int(c * 255) for c in hsv_to_rgb(hue, 0.8, 1.0)) + (210,)
                x1, y1 = float(p1[0]), float(p1[1])
                x2, y2 = float(p2[0]) + img1.width, float(p2[1])
                r = 3
                draw.line((x1, y1, x2, y2), fill=color, width=3)
                draw.ellipse((x1 - r, y1 - r, x1 + r, y1 + r), fill=color)
                draw.ellipse((x2 - r, y2 - r, x2 + r, y2 + r), fill=color)
            canvas.save(out_path, quality=90)


def hsv_to_rgb(h: float, s: float, v: float) -> tuple[float, float, float]:
    i = int(h * 6.0)
    f = h * 6.0 - i
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    i %= 6
    if i == 0:
        return v, t, p
    if i == 1:
        return q, v, p
    if i == 2:
        return p, v, t
    if i == 3:
        return p, q, v
    if i == 4:
        return t, p, v
    return v, p, q


def save_pair_visualizations(cache_dir: Path, image_files: list[Path], pairs, out_dir: Path, max_draw: int, image_size: int) -> list[dict]:
    hash_to_name = hash_to_name_map(image_files)
    name_to_path = {path.name: path for path in image_files}
    pair_dir = cache_dir / "corres_conf=desc_conf_subsample=8"
    manifest = []
    if not pair_dir.is_dir():
        return manifest

    seen = set()
    for img1, img2 in unique_pairs(pairs):
        h1 = hash_md5(str(image_files[img1["idx"]]))
        h2 = hash_md5(str(image_files[img2["idx"]]))
        if (h1, h2) in seen or (h2, h1) in seen:
            continue
        seen.add((h1, h2))
        pair_path = pair_dir / f"{h1}-{h2}.pth"
        reverse = False
        if not pair_path.exists():
            pair_path = pair_dir / f"{h2}-{h1}.pth"
            reverse = True
        if not pair_path.exists():
            continue
        score, (xy1, xy2, confs) = torch.load(pair_path, map_location="cpu")
        if reverse:
            xy1, xy2 = xy2, xy1
        name1 = image_files[img1["idx"]].name
        name2 = image_files[img2["idx"]].name
        safe_name = f"{Path(name1).stem}__{Path(name2).stem}.jpg"
        out_path = out_dir / safe_name
        draw_pair_matches(
            name_to_path[name1],
            name_to_path[name2],
            xy1.numpy(),
            xy2.numpy(),
            out_path,
            max_draw=max_draw,
            image_size=image_size,
        )
        manifest.append(
            {
                "image1": name1,
                "image2": name2,
                "score": [float(x) for x in score],
                "matches": int(len(confs)),
                "file": out_path.name,
            }
        )
    manifest.sort(key=lambda item: item["score"][2], reverse=True)
    return manifest


def rotation_to_forward(cam2w: np.ndarray) -> np.ndarray:
    return cam2w[:3, :3] @ np.array([0.0, 0.0, 1.0], dtype=np.float32)


def build_viewer_payload(scene, image_files: list[Path], viewer_img_dir: Path, max_points: int) -> dict:
    sparse_pts = torch.cat([p.detach().cpu() for p in scene.get_sparse_pts3d()], dim=0).numpy()
    sparse_cols = np.concatenate([c for c in scene.get_pts3d_colors()], axis=0)
    sparse_pts, sparse_cols = downsample_points(sparse_pts, sparse_cols, max_points)

    cam2w = scene.get_im_poses().detach().cpu().numpy()
    intrinsics = scene.intrinsics.detach().cpu().numpy()
    focals = scene.get_focals().detach().cpu().numpy()

    cameras = []
    for idx, (img_path, pose, K, focal) in enumerate(zip(image_files, cam2w, intrinsics, focals)):
        preview_name = img_path.name
        preview_size = make_preview(img_path, viewer_img_dir / preview_name)
        cameras.append(
            {
                "index": idx,
                "name": img_path.name,
                "image": f"images/{preview_name}",
                "preview_size": list(preview_size),
                "position": pose[:3, 3].round(6).tolist(),
                "rotation": pose[:3, :3].round(6).tolist(),
                "forward": rotation_to_forward(pose).round(6).tolist(),
                "intrinsics": K.round(6).tolist(),
                "focal": float(focal),
            }
        )

    return {
        "points": sparse_pts.round(6).tolist(),
        "colors": np.clip(sparse_cols * 255.0 if sparse_cols.max() <= 1.0 else sparse_cols, 0, 255).astype(int).tolist(),
        "cameras": cameras,
    }


def viewer_html() -> str:
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>MASt3R-SfM Viewer</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {
      --bg: #0f172a;
      --panel: #111827;
      --card: #1f2937;
      --line: #334155;
      --text: #e5eef8;
      --muted: #9fb0c2;
      --accent: #f59e0b;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Segoe UI", sans-serif;
      background: radial-gradient(circle at top, #18253d, var(--bg) 60%);
      color: var(--text);
    }
    .layout {
      display: grid;
      grid-template-columns: minmax(0, 1.4fr) 360px;
      min-height: 100vh;
    }
    #plot {
      min-height: 100vh;
    }
    .sidebar {
      border-left: 1px solid var(--line);
      background: rgba(17, 24, 39, 0.94);
      padding: 20px;
      overflow: auto;
    }
    h1 {
      margin: 0 0 8px;
      font-size: 22px;
      letter-spacing: 0.03em;
    }
    p {
      color: var(--muted);
      line-height: 1.5;
      margin: 0 0 16px;
    }
    .stat {
      display: inline-block;
      padding: 6px 10px;
      margin: 0 8px 8px 0;
      border-radius: 999px;
      background: rgba(245, 158, 11, 0.12);
      color: #ffd89b;
      border: 1px solid rgba(245, 158, 11, 0.25);
      font-size: 12px;
    }
    .card {
      background: rgba(31, 41, 55, 0.85);
      border: 1px solid rgba(148, 163, 184, 0.18);
      border-radius: 16px;
      padding: 14px;
      margin-top: 14px;
    }
    .card h2 {
      margin: 0 0 10px;
      font-size: 15px;
      color: #f8fafc;
    }
    .meta {
      font-family: ui-monospace, monospace;
      font-size: 12px;
      white-space: pre-wrap;
      color: #cbd5e1;
    }
    img {
      width: 100%;
      min-height: 180px;
      border-radius: 12px;
      display: block;
      border: 1px solid rgba(148, 163, 184, 0.15);
      object-fit: contain;
      background: rgba(15, 23, 42, 0.9);
    }
    .hint {
      font-size: 12px;
      color: var(--muted);
    }
    @media (max-width: 980px) {
      .layout { grid-template-columns: 1fr; }
      .sidebar { border-left: 0; border-top: 1px solid var(--line); }
      #plot { min-height: 64vh; }
    }
  </style>
</head>
<body>
  <div class="layout">
    <div id="plot"></div>
    <aside class="sidebar">
      <h1>MASt3R-SfM Tennis Court</h1>
      <p>Camera centers and sparse points reconstructed from <code>tennis_court/images</code>. Click a camera marker to inspect its image.</p>
      <div id="stats"></div>
      <div class="card">
        <h2>Camera Picker</h2>
        <select id="camera-select" style="width:100%;padding:10px;border-radius:10px;background:#0f172a;color:#e5eef8;border:1px solid rgba(148,163,184,0.25);"></select>
      </div>
      <div class="card">
        <h2>Selected Camera</h2>
        <div id="camera-name" class="meta">No camera selected.</div>
      </div>
      <div class="card">
        <img id="camera-image" alt="Selected camera image" />
      </div>
      <div class="card">
        <h2>Pose</h2>
        <div id="camera-pose" class="meta"></div>
      </div>
      <div class="hint">The first trace contains clickable camera markers. Orbit, pan, and zoom freely.</div>
    </aside>
  </div>
  <script>
    async function main() {
      const payload = await fetch("data/scene.json").then(r => r.json());
      const stats = document.getElementById("stats");
      stats.innerHTML = `
        <span class="stat">${payload.cameras.length} cameras</span>
        <span class="stat">${payload.points.length} sparse points</span>
      `;

      const camX = payload.cameras.map(c => c.position[0]);
      const camY = payload.cameras.map(c => c.position[1]);
      const camZ = payload.cameras.map(c => c.position[2]);
      const camNames = payload.cameras.map(c => c.name);
      const picker = document.getElementById("camera-select");
      payload.cameras.forEach((camera, idx) => {
        const option = document.createElement("option");
        option.value = String(idx);
        option.textContent = `${idx}: ${camera.name}`;
        picker.appendChild(option);
      });

      const pointColors = payload.colors.map(rgb => `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`);

      const traces = [{
        type: "scatter3d",
        mode: "markers",
        x: camX,
        y: camY,
        z: camZ,
        text: camNames,
        hovertemplate: "%{text}<extra></extra>",
        marker: { size: 5, color: "#f59e0b", line: { color: "#fff7ed", width: 1 } },
        name: "Cameras"
      }, {
        type: "scatter3d",
        mode: "markers",
        x: payload.points.map(p => p[0]),
        y: payload.points.map(p => p[1]),
        z: payload.points.map(p => p[2]),
        marker: { size: 2, color: pointColors, opacity: 0.75 },
        hoverinfo: "skip",
        name: "Sparse Points"
      }];

      payload.cameras.forEach((camera, idx) => {
        const s = 0.08;
        const p = camera.position;
        const r = camera.rotation;
        const fwd = [r[0][2], r[1][2], r[2][2]];
        const right = [r[0][0], r[1][0], r[2][0]];
        const up = [r[0][1], r[1][1], r[2][1]];
        const c = [
          p[0] + fwd[0] * s + right[0] * s * 0.5 + up[0] * s * 0.35,
          p[1] + fwd[1] * s + right[1] * s * 0.5 + up[1] * s * 0.35,
          p[2] + fwd[2] * s + right[2] * s * 0.5 + up[2] * s * 0.35
        ];
        const d = [
          p[0] + fwd[0] * s - right[0] * s * 0.5 + up[0] * s * 0.35,
          p[1] + fwd[1] * s - right[1] * s * 0.5 + up[1] * s * 0.35,
          p[2] + fwd[2] * s - right[2] * s * 0.5 + up[2] * s * 0.35
        ];
        const e = [
          p[0] + fwd[0] * s - right[0] * s * 0.5 - up[0] * s * 0.35,
          p[1] + fwd[1] * s - right[1] * s * 0.5 - up[1] * s * 0.35,
          p[2] + fwd[2] * s - right[2] * s * 0.5 - up[2] * s * 0.35
        ];
        const f = [
          p[0] + fwd[0] * s + right[0] * s * 0.5 - up[0] * s * 0.35,
          p[1] + fwd[1] * s + right[1] * s * 0.5 - up[1] * s * 0.35,
          p[2] + fwd[2] * s + right[2] * s * 0.5 - up[2] * s * 0.35
        ];
        traces.push({
          type: "scatter3d",
          mode: "lines",
          x: [p[0], c[0], d[0], e[0], f[0], c[0], null, p[0], d[0], null, p[0], e[0], null, p[0], f[0]],
          y: [p[1], c[1], d[1], e[1], f[1], c[1], null, p[1], d[1], null, p[1], e[1], null, p[1], f[1]],
          z: [p[2], c[2], d[2], e[2], f[2], c[2], null, p[2], d[2], null, p[2], e[2], null, p[2], f[2]],
          line: { color: "rgba(255,255,255,0.32)", width: 3 },
          hoverinfo: "skip",
          showlegend: false
        });
      });

      const layout = {
        margin: { l: 0, r: 0, t: 0, b: 0 },
        paper_bgcolor: "rgba(0,0,0,0)",
        scene: {
          bgcolor: "rgba(0,0,0,0)",
          xaxis: { title: "X", color: "#cbd5e1", gridcolor: "rgba(148,163,184,0.15)" },
          yaxis: { title: "Y", color: "#cbd5e1", gridcolor: "rgba(148,163,184,0.15)" },
          zaxis: { title: "Z", color: "#cbd5e1", gridcolor: "rgba(148,163,184,0.15)" },
          camera: { eye: { x: 1.5, y: 1.5, z: 0.9 } }
        },
        legend: { font: { color: "#e5eef8" } }
      };

      const plot = document.getElementById("plot");
      await Plotly.newPlot(plot, traces, layout, { responsive: true, displaylogo: false });

      function showCamera(camera) {
        picker.value = String(camera.index);
        document.getElementById("camera-name").textContent = camera.name;
        document.getElementById("camera-image").src = camera.image;
        document.getElementById("camera-pose").textContent =
          `position: ${camera.position.join(", ")}\\n` +
          `forward:  ${camera.forward.join(", ")}\\n` +
          `focal:    ${camera.focal.toFixed(4)}\\n` +
          `K:\\n${camera.intrinsics.map(row => row.join(", ")).join("\\n")}`;
      }

      showCamera(payload.cameras[0]);
      picker.addEventListener("change", (event) => {
        showCamera(payload.cameras[Number(event.target.value)]);
      });
      plot.on("plotly_click", (event) => {
        const point = event.points[0];
        if (point.curveNumber !== 0) return;
        showCamera(payload.cameras[point.pointIndex]);
      });
    }
    main().catch((err) => {
      const plot = document.getElementById("plot");
      plot.innerHTML = `<div style="padding:24px;color:#fecaca;font-family:ui-monospace,monospace;">Viewer failed to initialize: ${String(err)}</div>`;
      console.error(err);
    });
  </script>
</body>
</html>
"""


def main() -> None:
    args = parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    dirs = ensure_dirs(args.output_dir)
    images_dir = args.data_dir / "images"
    image_files = list_image_files(images_dir)
    if not image_files:
        raise FileNotFoundError(f"No images found in {images_dir}")

    model = AsymmetricMASt3R.from_pretrained(args.model_name).to(args.device)
    imgs = load_images([str(path) for path in image_files], size=args.image_size, verbose=True)
    scene_graph = build_scene_graph(args.scene_graph, args.winsize)
    pairs = make_pairs(imgs, scene_graph=scene_graph, prefilter=None, symmetrize=True, sim_mat=None)

    scene = sparse_global_alignment(
        [str(path) for path in image_files],
        pairs,
        str(dirs["cache"]),
        model,
        lr1=args.lr1,
        niter1=args.niter1,
        lr2=args.lr2,
        niter2=args.niter2,
        device=args.device,
        shared_intrinsics=args.shared_intrinsics,
        matching_conf_thr=args.matching_conf_thr,
    )

    state = SceneState(scene, cache_dir=dirs["cache"], outfile_name=args.output_dir / "scene.glb")
    glb_path = export_scene_glb(state, args.output_dir / "scene.glb", min_conf_thr=args.min_conf_thr, cam_size=args.cam_size)

    cam2w = scene.get_im_poses().detach().cpu().numpy()
    intrinsics = scene.intrinsics.detach().cpu().numpy()
    focals = scene.get_focals().detach().cpu().numpy()
    sparse_pts = torch.cat([p.detach().cpu() for p in scene.get_sparse_pts3d()], dim=0).numpy()
    sparse_cols = np.concatenate([c for c in scene.get_pts3d_colors()], axis=0)
    save_ply(args.output_dir / "sparse_points.ply", sparse_pts, sparse_cols)

    np.savez(
        args.output_dir / "camera_poses.npz",
        image_names=np.array([path.name for path in image_files]),
        cam2w=cam2w,
        intrinsics=intrinsics,
        focals=focals,
    )

    pose_manifest = [
        {
            "image_name": path.name,
            "cam2w": pose.round(6).tolist(),
            "intrinsics": K.round(6).tolist(),
            "focal": float(focal),
        }
        for path, pose, K, focal in zip(image_files, cam2w, intrinsics, focals)
    ]
    (args.output_dir / "camera_poses.json").write_text(json.dumps(pose_manifest, indent=2), encoding="utf-8")

    pair_manifest = save_pair_visualizations(
        dirs["cache"], image_files, pairs, dirs["pair_matches"], args.max_match_viz, args.image_size
    )
    (args.output_dir / "pair_matches_manifest.json").write_text(json.dumps(pair_manifest, indent=2), encoding="utf-8")

    payload = build_viewer_payload(scene, image_files, dirs["viewer_images"], args.max_points)
    (dirs["viewer_data"] / "scene.json").write_text(json.dumps(payload), encoding="utf-8")
    (dirs["viewer"] / "index.html").write_text(viewer_html(), encoding="utf-8")

    config = {
        "data_dir": str(args.data_dir),
        "output_dir": str(args.output_dir),
        "image_size": args.image_size,
        "scene_graph": scene_graph,
        "num_images": len(image_files),
        "num_pairs_total": len(pairs),
        "num_pairs_unique": len(unique_pairs(pairs)),
        "shared_intrinsics": args.shared_intrinsics,
        "lr1": args.lr1,
        "niter1": args.niter1,
        "lr2": args.lr2,
        "niter2": args.niter2,
        "matching_conf_thr": args.matching_conf_thr,
        "min_conf_thr": args.min_conf_thr,
        "glb_path": glb_path,
    }
    (args.output_dir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    print(json.dumps(config, indent=2))
    print(f"Saved viewer to {dirs['viewer'] / 'index.html'}")


if __name__ == "__main__":
    main()
