"""Streaming MP4/PNG writers and tensor conversion helpers."""

from pathlib import Path

import numpy as np
import torch


def move_tensors(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: move_tensors(item, device) for key, item in value.items()}
    return value


def rgb_uint8(rgb):
    return (
        rgb.permute(1, 2, 3, 0).add(1).mul(127.5).round().clamp(0, 255).byte().numpy()
    )


class VideoWriter:
    def __init__(self, path, fps, *, png_folder=None):
        import av
        from fractions import Fraction

        self.av = av
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.temporary = self.path.with_suffix(".partial.mp4")
        self.container = av.open(
            str(self.temporary), "w", options={"movflags": "+faststart"}
        )
        self.stream = self.container.add_stream(
            "libx264", rate=Fraction(str(fps)).limit_denominator(10000)
        )
        self.stream.width, self.stream.height = 832, 480
        self.stream.pix_fmt = "yuv420p"
        self.stream.codec_context.thread_count = 2
        self.stream.options = {"crf": "18", "preset": "fast"}
        self.count = 0
        self.png_folder = Path(png_folder) if png_folder else None
        if self.png_folder:
            self.png_folder.mkdir(parents=True, exist_ok=True)

    def append(self, frames):
        from PIL import Image

        for frame in frames:
            if frame.shape != (480, 832, 3) or frame.dtype != np.uint8:
                raise ValueError("Video frame must be uint8 RGB at 832x480")
            for packet in self.stream.encode(
                self.av.VideoFrame.from_ndarray(frame, format="rgb24")
            ):
                self.container.mux(packet)
            if self.png_folder:
                Image.fromarray(frame).save(self.png_folder / f"{self.count:06d}.png")
            self.count += 1

    def close(self):
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()
        self.temporary.replace(self.path)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is None:
            self.close()
        else:
            self.container.close()
