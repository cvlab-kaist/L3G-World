"""Local Gaussian trajectory editor; only seed initialization uses a server GPU."""

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import subprocess
import sys
import threading
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from l3g_world.src.util import CONFIG_DIR
from l3g_world.src.util.geometry import crop_image, crop_transform, load_cameras
from gui.trajectory import interpolate_keyframes


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_json(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def default_trajectory():
    return dict(
        mode="keyframes",
        keyframes=[dict(c2w=np.eye(4).tolist(), frames=0)],
        translation_scale=1.0,
        frame_gap=80,
    )


def camera_input(workspace):
    path = workspace / ".viewer/camera_input.npz"
    image = workspace / "input.png"
    if not path.is_file() or not image.is_file():
        return None
    with np.load(path, allow_pickle=False) as data:
        if str(data["image_sha256"].item()) != digest(image):
            return None
        return data["c2w"].copy(), data["K"].copy()


def seed_intrinsics(workspace, fov):
    imported = camera_input(workspace)
    if imported is not None:
        return imported[1][0]
    focal = 832 / (2 * np.tan(np.deg2rad(fov) / 2))
    return np.array([[focal, 0, 416], [0, focal, 240], [0, 0, 1.0]])


def import_cameras(workspace, content, *, preserve_review=False):
    image = workspace / "input.png"
    if not image.is_file():
        raise ValueError("The workspace must contain the corresponding input image")
    temporary = workspace / ".viewer/cameras.pending.npz"
    try:
        temporary.write_bytes(content)
        poses, k = load_cameras(temporary)
    finally:
        temporary.unlink(missing_ok=True)
    if not 2 <= len(poses) <= 8001:
        raise ValueError("A loaded trajectory must have between 2 and 8,001 cameras")
    source = read_json(workspace / ".viewer/image_source.json", dict(size=[832, 480]))
    transform, _ = crop_transform(source["size"])
    k = transform @ k
    poses = np.linalg.inv(poses[0]) @ poses
    poses[0] = np.eye(4)
    destination = workspace / ".viewer/camera_input.npz"
    image_hash, source_hash = digest(image), hashlib.sha256(content).hexdigest()
    if destination.is_file():
        with np.load(destination, allow_pickle=False) as old:
            if (
                preserve_review
                and old["image_sha256"].item() == image_hash
                and old["source_sha256"].item() == source_hash
            ):
                return
    np.savez_compressed(
        destination, c2w=poses, K=k, image_sha256=image_hash, source_sha256=source_hash
    )
    settings = default_trajectory()
    settings["mode"] = "imported"
    write_json(workspace / ".viewer/keyframes.json", settings)


def prepare_workspace(args):
    workspace = args.workspace.resolve()
    source = args.input.resolve() if args.input else None
    if source == workspace:
        raise ValueError(
            "Use a separate --workspace so the input folder stays unchanged"
        )
    inputs = source or workspace
    for filename in ("input.png", "prompt.txt"):
        if not (inputs / filename).is_file():
            raise ValueError(
                f"Missing {inputs / filename}; provide an input folder with --input"
            )
    if not (inputs / "prompt.txt").read_text().strip():
        raise ValueError("prompt.txt must contain a video prompt")
    workspace.mkdir(parents=True, exist_ok=True)
    private = workspace / ".viewer"
    private.mkdir(exist_ok=True)
    if source:
        previous_image = (
            digest(workspace / "input.png")
            if (workspace / "input.png").is_file()
            else None
        )
        original = Image.open(source / "input.png").convert("RGB")
        image, _ = crop_image(original, np.eye(3))
        image.save(workspace / "input.png")
        write_json(private / "image_source.json", dict(size=list(original.size)))
        (workspace / "prompt.txt").write_text((source / "prompt.txt").read_text())
        if (source / "cameras.npz").is_file():
            import_cameras(
                workspace, (source / "cameras.npz").read_bytes(), preserve_review=True
            )
        else:
            camera_file, keyframes_file = (
                private / "camera_input.npz",
                private / "keyframes.json",
            )
            had_cameras = camera_file.is_file()
            camera_file.unlink(missing_ok=True)
            trajectory = read_json(keyframes_file)
            if (
                previous_image != digest(workspace / "input.png")
                or had_cameras
                or trajectory is None
                or trajectory.get("mode") == "imported"
            ):
                write_json(keyframes_file, default_trajectory())
    return workspace


def gaussian_buffer(path):
    from scipy.spatial.transform import Rotation

    with np.load(path, allow_pickle=False) as data:
        raw = data["gaussians"].reshape(-1, data["gaussians"].shape[-1])
    raw = raw[raw[:, 10] > 0.005]
    if raw.shape[1] not in (14, 23):
        raise ValueError(
            "The viewer supports degree-zero and degree-one Gaussian memory"
        )
    rot = Rotation.from_quat(raw[:, [7, 8, 9, 6]]).as_matrix()
    axes = rot * raw[:, None, 3:6]
    cov = axes @ axes.transpose(0, 2, 1)
    sh = raw[:, 14:23] if raw.shape[1] == 23 else np.zeros((len(raw), 9))
    packed = np.concatenate(
        [
            raw[:, :3],
            cov[:, [0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]],
            0.5 + 0.28209479177387814 * raw[:, 11:14],
            raw[:, 10:11],
            sh,
        ],
        axis=1,
    ).astype("<f4")
    return np.array([len(raw)], dtype="<u4").tobytes() + packed.tobytes()


def initialize(args):
    from l3g_world.src.util.checkpoints import require_assets
    from l3g_world.src.l3g_mem.seed import initialize_seed

    workspace = args.workspace
    private = workspace / ".viewer"
    path = workspace / "input.png"
    k = seed_intrinsics(workspace, args.fov)
    fov = float(np.rad2deg(2 * np.arctan(832 / (2 * k[0, 0]))))
    state = dict(
        status="initializing",
        pid=os.getpid(),
        image_sha256=digest(path),
        fov=fov,
        K=k.tolist(),
        seed=args.seed,
        seed_gaussians=args.seed_gaussians,
    )
    write_json(private / "initialization.json", state)
    try:
        image = Image.open(path).convert("RGB")
        assets = require_assets(args.checkpoints, config_dir=args.config_dir)
        memory, vae, latent = initialize_seed(
            image,
            k,
            assets,
            device=args.device,
            seed=args.seed,
            seed_gaussians=args.seed_gaussians,
            min_gaussians=args.min_gaussians,
            retrieval_tokens=args.retrieval_tokens,
            config_dir=args.config_dir,
        )
        temporary = private / "seed.pending.npz"
        memory.save(temporary)
        median = memory.seed_median_depth(np.eye(4), k)
        temporary.replace(private / "seed.npz")
        state.update(
            status="ready",
            K=k.tolist(),
            median_depth=median,
            gaussian_count=int(memory.state.raw_gaussians.num_gaussians),
        )
        write_json(private / "initialization.json", state)
    except Exception as error:
        state.update(status="error", error=str(error))
        write_json(private / "initialization.json", state)
        raise


def serve(args):
    workspace = prepare_workspace(args)
    private = workspace / ".viewer"
    assets = Path(__file__).parent / "assets"
    lock = threading.Lock()
    cache = {}
    process = None

    def state():
        result = read_json(private / "initialization.json", dict(status="empty"))
        image = workspace / "input.png"
        result = dict(result)
        if image.is_file() and result.get("image_sha256") != digest(image):
            result["status"] = "empty"
        if image.is_file():
            result["image_sha256"] = digest(image)
        imported = camera_input(workspace)
        expected_k = seed_intrinsics(workspace, result.get("fov", args.fov))
        if result.get("K") is None or not np.allclose(
            result["K"], expected_k, atol=1e-8, rtol=1e-8
        ):
            result["status"] = "empty"
        if result.get("status") == "initializing":
            try:
                os.kill(result["pid"], 0)
            except (ProcessLookupError, KeyError):
                result.update(
                    status="error",
                    error="Initialization process stopped; initialize again.",
                )
        trajectory = read_json(private / "keyframes.json", default_trajectory())
        if trajectory.get("mode") == "imported" and imported is None:
            trajectory = default_trajectory()
        result.update(
            workspace=str(workspace),
            has_image=image.is_file(),
            checkpoints=str(args.checkpoints.resolve()),
            default_checkpoints=args.checkpoints.resolve()
            == Path("checkpoints").resolve(),
            prompt=(workspace / "prompt.txt").read_text()
            if (workspace / "prompt.txt").is_file()
            else "",
            trajectory=trajectory,
            has_camera_file=imported is not None,
            imported_frames=len(imported[0]) if imported is not None else 0,
            imported_K=imported[1][0].tolist() if imported is not None else None,
        )
        return result

    def start_initialization(fov):
        nonlocal process
        if camera_input(workspace) is None and (
            not np.isfinite(fov) or not 10 <= fov <= 140
        ):
            raise ValueError("Horizontal FOV must be between 10 and 140 degrees")
        current = state()
        if current["status"] == "initializing":
            raise ValueError("Seed initialization is already running")
        settings = default_trajectory()
        if current["trajectory"].get("mode") == "imported":
            settings["mode"] = "imported"
        write_json(private / "keyframes.json", settings)
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--initialize",
            "--workspace",
            str(workspace),
            "--checkpoints",
            str(args.checkpoints.resolve()),
            "--device",
            args.device,
            "--fov",
            str(fov),
            "--config-dir",
            str(args.config_dir.resolve()),
            "--seed",
            str(args.seed),
            "--seed-gaussians",
            str(args.seed_gaussians),
            "--min-gaussians",
            str(args.min_gaussians),
            "--retrieval-tokens",
            str(args.retrieval_tokens),
        ]
        with (private / "initialize.log").open("w") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        k = seed_intrinsics(workspace, fov)
        write_json(
            private / "initialization.json",
            dict(
                status="initializing",
                pid=process.pid,
                image_sha256=digest(workspace / "input.png"),
                fov=fov,
                K=k.tolist(),
                seed=args.seed,
                seed_gaussians=args.seed_gaussians,
            ),
        )
        return dict(status="initializing")

    class Handler(BaseHTTPRequestHandler):
        def reply(self, value, kind="application/json", code=200):
            data = (
                value
                if isinstance(value, bytes)
                else json.dumps(value, allow_nan=False).encode()
            )
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            try:
                route = urlparse(self.path).path
                files = {
                    "/": "index.html",
                    "/app.js": "app.js",
                    "/renderer.js": "renderer.js",
                    "/style.css": "style.css",
                }
                if route in files:
                    path = assets / files[route]
                    return self.reply(
                        path.read_bytes(), mimetypes.guess_type(path)[0] or "text/plain"
                    )
                if route == "/api/state":
                    return self.reply(state())
                if route == "/api/image":
                    return self.reply(
                        (workspace / "input.png").read_bytes(), "image/png"
                    )
                if route == "/api/memory":
                    if state()["status"] != "ready":
                        raise ValueError("Initialize Gaussian memory first")
                    path = private / "seed.npz"
                    key = path.stat().st_mtime_ns
                    if cache.get("key") != key:
                        cache.clear()
                        cache.update(key=key, buffer=gaussian_buffer(path))
                    return self.reply(cache["buffer"], "application/octet-stream")
                return self.reply(dict(error="Not found"), code=404)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except (ValueError, KeyError, OSError) as error:
                self.reply(dict(error=str(error)), code=400)

        def do_POST(self):
            try:
                origin = self.headers.get("Origin")
                if origin and urlparse(origin).netloc != self.headers.get("Host"):
                    raise ValueError("Cross-origin writes rejected")
                route = urlparse(self.path).path
                if route not in ("/api/initialize", "/api/path", "/api/export"):
                    return self.reply(dict(error="Not found"), code=404)
                count = int(self.headers.get("Content-Length", 0))
                if not 0 < count <= 1024 * 1024:
                    raise ValueError("Request is too large or empty")
                body = self.rfile.read(count)
                with lock:
                    data = json.loads(body)
                    if route == "/api/initialize":
                        return self.reply(start_initialization(float(data["fov"])))
                    if route in ("/api/path", "/api/export"):
                        mode = data.get("mode", "keyframes")
                        scale = float(data["translation_scale"])
                        if not np.isfinite(scale) or scale <= 0:
                            raise ValueError(
                                "Translation scale must be finite and positive"
                            )
                        if mode == "imported":
                            imported = camera_input(workspace)
                            if imported is None:
                                raise ValueError(
                                    "Load a camera file for the current input image"
                                )
                            path, k = imported
                            path[:, :3, 3] *= scale
                        elif mode == "keyframes":
                            path = interpolate_keyframes(data["keyframes"], scale)
                            k = seed_intrinsics(workspace, state().get("fov", args.fov))
                        else:
                            raise ValueError("Unknown trajectory mode")
                        if route == "/api/path":
                            return self.reply(
                                dict(c2w=path.tolist(), K=k.tolist(), frames=len(path))
                            )
                        current = state()
                        if current["status"] != "ready":
                            raise ValueError("Initialize Gaussian memory first")
                        if len(path) < 2:
                            raise ValueError("Add a camera keyframe before saving")
                        prompt = data["prompt"].strip()
                        if not prompt:
                            raise ValueError("Enter a video prompt")
                        frame_gap = data.get("frame_gap", 80)
                        if (
                            isinstance(frame_gap, bool)
                            or not isinstance(frame_gap, int)
                            or not 1 <= frame_gap <= 8000
                        ):
                            raise ValueError(
                                "Frame gap must be an integer between 1 and 8000"
                            )
                        camera_file = workspace / "cameras.npz"
                        np.savez_compressed(camera_file, c2w=path, K=k)
                        (workspace / "prompt.txt").write_text(prompt + "\n")
                        calibration = dict(
                            camera_to_native_scale=1.0,
                            seed_gaussians=current["seed_gaussians"],
                            seed=current["seed"],
                            image_sha256=digest(workspace / "input.png"),
                            cameras_sha256=digest(camera_file),
                        )
                        write_json(
                            workspace / "source.json",
                            dict(
                                source="Local trajectory viewer",
                                calibration=calibration,
                            ),
                        )
                        write_json(
                            private / "keyframes.json",
                            dict(
                                keyframes=data["keyframes"],
                                translation_scale=scale,
                                frame_gap=frame_gap,
                                mode=mode,
                            ),
                        )
                        return self.reply(
                            dict(ok=True, frames=len(path), workspace=str(workspace))
                        )
                    return self.reply(dict(error="Not found"), code=404)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except (ValueError, TypeError, KeyError, OSError) as error:
                self.reply(dict(error=str(error)), code=400)

        def log_message(self, fmt, *values):
            if values and "/api/state" in str(values[0]):
                return
            super().log_message(fmt, *values)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    print(f"Local trajectory viewer: http://{args.host}:{args.port}/", flush=True)
    if state()["status"] in ("empty", "error"):
        start_initialization(args.fov)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument(
        "--input",
        type=Path,
        help="Input folder containing input.png, prompt.txt and an optional cameras.npz",
    )
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--config-dir", type=Path, default=CONFIG_DIR)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fov", type=float, default=60.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seed-gaussians", type=int, default=10240)
    parser.add_argument("--min-gaussians", type=int, default=1024)
    parser.add_argument("--retrieval-tokens", type=int, default=2048)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--initialize", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if camera_input(args.workspace) is None and (
        not np.isfinite(args.fov) or not 10 <= args.fov <= 140
    ):
        parser.error("FOV must be between 10 and 140 degrees")
    if args.initialize:
        initialize(args)
    else:
        serve(args)


if __name__ == "__main__":
    main()
