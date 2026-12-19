<h1 align="center">L3G-World</h1>
<h3 align="center">Real-Time Infinite World Generation with Latent 3D Gaussian Memory</h3>

<p align="center"><strong>ICLR 2027</strong></p>

<p align="center">
  <a href="https://wlsguur.github.io/">Jinhyeok Choi</a><sup>1*</sup> ·
  <a href="https://joungbinlee.github.io/">JoungBin Lee</a><sup>1*</sup> ·
  <a href="https://icetea-cv.github.io/">Jongmin Lee</a><sup>1</sup> ·
  <a href="https://sites.google.com/view/minjeon/home">Minkyeong Jeon</a><sup>1</sup> ·
  <a href="https://rlawldud53.github.io/">Jiyoung Kim</a><sup>1</sup> ·
  <a href="#">Kaeun Han</a><sup>2</sup><br>
  <a href="https://sites.google.com/view/yoonjintrue/home?authuser=0">Yoonjin Yoon</a><sup>1,3†</sup> ·
  <a href="https://cvlab.kaist.ac.kr/members/faculty">Seungryong Kim</a><sup>1†</sup>
</p>

<p align="center">
  <sup>1</sup> KAIST AI &nbsp; <sup>2</sup> Ewha Womans University &nbsp; <sup>3</sup> KAIST Urban AI Institute<br>
  <sup>*</sup> Equal contribution &nbsp; <sup>†</sup> Corresponding authors
</p>

<p align="center">
  <a href="https://cvlab-kaist.github.io/L3G-World/"><img src="https://img.shields.io/badge/Project-Page-blue" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2610.40614"><img src="https://img.shields.io/badge/Paper-arXiv-b31b1b" alt="arXiv"></a>
  <a href="https://huggingface.co/wlsgur1018/L3G-World"><img src="https://img.shields.io/badge/🤗 Model-Hugging Face-yellow" alt="Hugging Face"></a>
</p>

<p align="center">
  <img src="assets/teaser.png" alt="L3G-World overview: input images, text and cameras initialize latent 3D Gaussian memory; L3G-Mem updates the memory while L3G-Gen generates subsequent video chunks." width="100%">
</p>

**L3G-World couples L3G-Mem and L3G-Gen to generate consistent worlds over long horizons.** Given one image, a text prompt, and a camera trajectory, L3G-World alternates between generating video chunks and updating a persistent **latent 3D Gaussian memory**. Its memory grows with the extent of the explored scene, while direct rendering into the diffusion model's latent space enables real-time generation with a few-step video diffusion model.

_**Check out our [project page](https://cvlab-kaist.github.io/L3G-World/) for more videos and details!**_

## 🌟 Features

- **Adaptive 3D memory.** L3G-Mem spawns Gaussians in newly observed regions and refines existing ones, reducing redundant accumulation and correcting geometric errors.
- **Direct latent rendering.** Each Gaussian stores VAE latents that render directly into the diffusion model's latent space, avoiding RGB rendering followed by VAE re-encoding when conditioning L3G-Gen.
- **Consistent world generation.** L3G-World autoregressively conditions each video chunk on the updated 3D memory to maintain consistency over long horizons.

## 📢 News

- 🎉 Our paper has been accepted to **ICLR 2027**!
- 🚀 **2026.11.28** - Released L3G-World inference code and checkpoints!
- 🚀 **2026.10.30** - Released our project page and arXiv paper!

## 🛠️ Installation

L3G-World has been tested on Linux with:

- Python 3.10
- PyTorch 2.7.0
- CUDA 12.8
- NVIDIA A100 GPU (80 GB)

#### 1. Clone the repository

```bash
git clone https://github.com/cvlab-kaist/L3G-World.git
cd L3G-World
```

The repository is organized as follows:

```text
l3g_world/
  src/             # L3G-Mem, L3G-Gen, and shared utilities
  external/        # Upstream model implementations and licenses
scripts/           # Inference, downloads, and data preparation
gui/               # Interactive trajectory viewer and browser assets
config/            # Downloaded L3G-Mem and L3G-Gen configurations
```

#### 2. Set up the environment

Use either a Conda environment or a uv virtual environment:

```bash
# Conda environment

conda create -n l3g-world python=3.10 pip -y
conda activate l3g-world
./scripts/install_dependencies.sh
```

Alternatively, install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```bash
# uv environment

uv venv --python 3.10 .venv
source .venv/bin/activate
L3G_INSTALLER=uv ./scripts/install_dependencies.sh
```

#### 3. Prepare a metric-depth estimator (optional)

For world generation on your own data, install the optional
dependency and download the [Depth Anything 3](https://github.com/bytedance-seed/depth-anything-3) checkpoint for metric depth:

```bash
python -m pip install addict==2.4.0
hf download depth-anything/DA3NESTED-GIANT-LARGE-1.1 \
  --local-dir checkpoints/DA3NESTED-GIANT-LARGE-1.1
```

For a uv environment, use `uv pip install addict==2.4.0` instead of the pip command.

## 🤖 Checkpoints

The checkpoints and configuration files are available at
[`wlsgur1018/L3G-World`](https://huggingface.co/wlsgur1018/L3G-World):

| File | Model |
| --- | --- |
| `L3G-Mem/L3G-Mem.pt` | L3G-Mem: 3D Gaussian memory updater |
| `L3G-Gen/L3G-Gen.pt` | L3G-Gen: video DiT adapter weights |

The L3G-Gen checkpoint contains the trained LoRA, UCPE camera-conditioning,
and input-projection weights.

World generation also requires the original
[Cosmos-Predict2.5-2B](https://github.com/nvidia-cosmos/cosmos-predict2.5) checkpoint.
Accept the model's access terms on its [Hugging Face repository](https://huggingface.co/nvidia/Cosmos-Predict2.5-2B) before downloading the checkpoints.

Download the checkpoints:

```bash
# For online 3D reconstruction only (L3G-Mem and the Cosmos video VAE)
python scripts/download_checkpoints.py --profile memory --local-dir checkpoints

# For world generation (the above models, L3G-Gen, and Cosmos-Predict2.5-2B)
hf auth login
python scripts/download_checkpoints.py --profile world --local-dir checkpoints
```

Weights are saved in `checkpoints/` and model configurations in `config/`.

World generation automatically downloads [Cosmos-Reason1-7B](https://huggingface.co/nvidia/Cosmos-Reason1-7B)
on its first run to prepare text conditioning.

## 🌏 World Generation

L3G-World generates camera-controlled videos of a consistent 3D world from a
single input image and a text prompt.

We provide three examples in `examples/generation/`. Each includes an input
image, a text prompt, and an OpenCV camera trajectory (c2w).

Run generation from an example:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/generate.py \
  --image examples/generation/cathedral/input.png \
  --text-prompt examples/generation/cathedral/prompt.txt \
  --cameras examples/generation/cathedral/cameras.npz \
  --output outputs/generation/cathedral
```

Outputs are saved in `outputs/generation/cathedral`, including:

- `generated.mp4`: generated RGB video.
- `memory_condition.mp4`: an RGB visualization of the conditioning memory.
- `memory/*.npz`: initial and per-chunk Gaussian memory snapshots, including
  geometry and stored VAE features.
- `cameras.npz`: transformed OpenCV camera poses and intrinsics, aligned with
  the saved memory.
- `input.png` and `prompt.txt`: the cropped input image and text prompt.
- `frames/*.png`: generated RGB frames, saved when `--save-frames` is enabled.

L3G-World generates videos at 832 × 480 resolution (width × height).

**Configuration options**

| Option | Default value | Description |
| --- | --- | --- |
| `--steps` | `35` | Number of diffusion sampling steps. |
| `--config-dir` | `config/` | Directory containing the L3G-Mem and L3G-Gen model configurations. |
| `--guidance` | `3.0` | Classifier-free guidance scale. |
| `--max-gaussians` | `51200` | Maximum new Gaussians predicted per memory update. |
| `--min-gaussians` | `5120` | Minimum new Gaussians predicted per memory update. |
| `--retrieval-tokens` | `2048` | Maximum Gaussian-memory tokens retrieved per update. |
| `--save-frames` | Disabled | Save generated RGB frames as PNGs. |
| `--depth` | None | First-frame depth aligned with the camera trajectory. Without it, generation on custom inputs first estimates metric depth. |

### World Generation on Custom Data

Choose a workflow based on the camera information available:

- **Run on a prepared dataset:** use metric-scale cameras, or provide first-frame depth
  aligned with the camera trajectory.
- **Review or design a trajectory:** use the interactive viewer when cameras have arbitrary
  scale and no aligned depth, or when no trajectory is available.

### Run on a prepared dataset

1. Prepare input files in the same format as the provided examples:

```text
inputs/my_world/
  input.png
  prompt.txt
  cameras.npz
  depth.npz        # Optional first-frame reference depth for scale alignment
```

Provide the camera parameters in an NPZ file with the following fields:

- `c2w`, an array of shape `[frames,4,4]` containing OpenCV camera-to-world transforms
  (x right, y down, z forward).
- `K`, pixel-space intrinsics of shape `[frames,3,3]` or one shared `[3,3]` matrix,
  expressed at the supplied image/video resolution before cropping.

The first camera must correspond to the input image. Images are cropped without stretching to
832 × 480, and intrinsics and depth are transformed consistently.

2. If you have **metric-scale cameras**, run generation with automatic first-frame metric-depth estimation:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/generate.py \
  --image inputs/my_world/input.png \
  --text-prompt inputs/my_world/prompt.txt \
  --cameras inputs/my_world/cameras.npz \
  --output outputs/my_world
```

3. Alternatively, you can use **first-frame depth and aligned cameras**. Store positive camera-axis depth in `depth.npz` under the key `depth`
as a float32 `[H,W]` array matching the original input image.
An optional boolean `valid_mask` of the same shape can exclude invalid pixels.

For example, given a NumPy depth array:

```python
np.savez_compressed("inputs/my_world/depth.npz",
                    depth=depth.astype(np.float32),
                    valid_mask=np.isfinite(depth) & (depth > 0))
```

Run generation with the `--depth` option:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/generate.py \
  --image inputs/my_world/input.png \
  --text-prompt inputs/my_world/prompt.txt \
  --cameras inputs/my_world/cameras.npz \
  --depth inputs/my_world/depth.npz \
  --output outputs/my_world
```

### Review or design a trajectory interactively

1. To review or design a trajectory, prepare an input folder with this structure:

```text
inputs/my_world/
  input.png
  cameras.npz     # Optional: existing trajectory to review
  prompt.txt
```

2. Launch the viewer with an input folder and a separate workspace:

```bash
CUDA_VISIBLE_DEVICES=0 python gui/viewer.py \
  --input inputs/my_world --workspace inputs/my_world_review \
  --port 8001
```

`--workspace` is a writable working folder.
It stores the copied inputs, initialized Gaussian memory, keyframes, and
exported trajectory and calibration.


Open `http://localhost:8001`. You can adjust
**Translation scale** to align camera travel with the reconstructed scene.
Click **Play path** to follow the trajectory.

3. To build your own trajectory, click **Reset keyframes** and add the current camera as a keyframe.

- Use WASD to move and Q/E to move down/up. Use the arrow keys or drag the mouse
  to look around.
- You can set **Frame gap** before adding each camera or edit the
  gap on an existing keyframe.
- Click **Play path** to play the trajectory.
- Click **Save trajectory & inputs** to save `cameras.npz` and the reviewed
  calibration in `source.json` in the workspace folder.

To resume editing, rerun the viewer with the same `--workspace` and omit `--input`.

4. Run generation using the saved workspace files:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/generate.py \
  --image inputs/my_world_review/input.png \
  --text-prompt inputs/my_world_review/prompt.txt \
  --cameras inputs/my_world_review/cameras.npz \
  --output outputs/my_world
```

## 🧩 Online 3D Reconstruction

L3G-Mem reconstructs 3D Gaussians from an input video stream in real time.

You can download input data from [DL3DV](https://github.com/DL3DV-10K/Dataset).
For example, accept the access terms for
[`DL3DV/DL3DV-ALL-960P`](https://huggingface.co/datasets/DL3DV/DL3DV-ALL-960P),
then download an example scene:

```bash
hf auth login
dl3dv_scene=0bfdd020cf475b9c68e4b469d1d1a2d0cad303eefe8b78fb2307855afdaac8be
hf download DL3DV/DL3DV-ALL-960P "8K/$dl3dv_scene.zip" --repo-type dataset \
  --local-dir inputs/dl3dv
python -m zipfile -e "inputs/dl3dv/8K/$dl3dv_scene.zip" "inputs/dl3dv/$dl3dv_scene"

python scripts/prepare_reconstruction_example.py \
  --scene-dir "inputs/dl3dv/$dl3dv_scene" \
  --output inputs/reconstruction/dl3dv_example
```

The preparation script creates `input.mp4` and `cameras.npz`, converting
Nerfstudio cameras to OpenCV camera-to-world poses and adjusting intrinsics
for the crop. You can use another officially downloaded scene by pointing
`--scene-dir` at its directory containing `transforms.json` and images.

Run online reconstruction from an example:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/reconstruct.py \
  --video inputs/reconstruction/dl3dv_example/input.mp4 \
  --cameras inputs/reconstruction/dl3dv_example/cameras.npz \
  --output outputs/reconstruction/dl3dv_example
```

Outputs are saved in `outputs/reconstruction/dl3dv_example`, including:

- `input.mp4`: the cropped input video.
- `rgb.mp4`: RGB rendering of the reconstructed Gaussian memory.
- `vae_pca.mp4`: PCA visualization of the rendered VAE latents, omitted with `--no-vae`.
- `memory/*.npz`: Gaussian memory snapshots after each update, including
  geometry and, when enabled, stored VAE features.
- `cameras.npz`: normalized OpenCV camera poses and transformed intrinsics,
  aligned with the saved memory.

Output videos are synchronized and saved at 832 × 480 resolution (width × height).
L3G-Mem performs reconstruction using RGB frames at 364 × 210 resolution.
Use `--no-vae` to skip VAE encoding and latent lifting.

**Configuration options**

| Option | Default value | Description |
| --- | --- | --- |
| `--max-gaussians` | `10240` | Maximum new Gaussians predicted per memory update. |
| `--config-dir` | `config/` | Directory containing the L3G-Mem model configuration. |
| `--min-gaussians` | `2048` | Minimum new Gaussians predicted per memory update. |
| `--retrieval-tokens` | `1024` | Maximum Gaussian-memory tokens retrieved per update. |
| `--views-per-update` | `9` | Number of observed RGB/VAE views per memory update. |
| `--observer-offset` | `0.0` | Move the rendering camera behind the input viewpoint; `0` uses the input viewpoint. |
| `--no-vae` | Disabled | Disable VAE encoding and latent lifting; save RGB rendering only. |


## 📌 Release Plan

- [x] L3G-Mem and L3G-Gen checkpoints.
- [x] L3G-Mem inference code (online reconstruction).
- [x] L3G-World inference code (world generation).
- [ ] Few-step model checkpoints and L3G-World Fast inference code.

## 🙏 Acknowledgements

We thank the authors and contributors of [Cosmos-Predict2.5](https://github.com/nvidia-cosmos/cosmos-predict2.5) and [ZipSplat](https://github.com/cvg/ZipSplat.git) for their open-source projects.

Some example input images are sourced from [Atlas](https://www.worldlabs.ai/blog/atlas) by World Labs.
We also thank the [DL3DV-10K](https://github.com/DL3DV-10K/Dataset) authors for making
their dataset available.

## ⚖️ License

Our original code is licensed under [MIT](LICENSE). Code from [Cosmos-Predict2.5](https://github.com/nvidia-cosmos/cosmos-predict2.5) and [ZipSplat](https://github.com/cvg/ZipSplat.git)
retains its Apache-2.0 license. L3G-Mem weights are subject to
[CC BY-NC 4.0](https://huggingface.co/veichta/zipsplat#license) (non-commercial),
while L3G-Gen and L3G-Gen Fast weights follow the
[NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/).
Additional dependency and dataset terms apply; see [NOTICE](NOTICE).

**Built on NVIDIA Cosmos.**

## 📜 Citation

If you find our work useful, please consider citing:

```bibtex
@inproceedings{choi2027l3gworldrealtimeinfiniteworld,
      title={L3G-World: Real-Time Infinite World Generation with Latent 3D Gaussian Memory},
      author={Jinhyeok Choi and JoungBin Lee and Jongmin Lee and Minkyeong Jeon and Jiyoung Kim and Kaeun Han and Yoonjin Yoon and Seungryong Kim},
      booktitle={International Conference on Learning Representations (ICLR)},
      year={2027},
      url={https://arxiv.org/abs/2610.40614},
}
```
