"""Download official L3G-World assets and the required upstream base models."""

import argparse
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from l3g_world.src.util.checkpoints import (
    BASE_FILE,
    BASE_REPOSITORY,
    BASE_REVISION,
    REPOSITORY,
    WAN_REPOSITORY,
    WAN_REVISION,
    CONFIG_DIR,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--config-dir", type=Path, default=CONFIG_DIR)
    parser.add_argument("--profile", choices=["memory", "world"], default="world")
    parser.add_argument("--repo-type", choices=["model", "dataset"], default="model")
    args = parser.parse_args()
    from huggingface_hub import hf_hub_download

    names = ["L3G-Mem/L3G-Mem.pt", "L3G-Mem/L3G-Mem.yaml"]
    if args.profile == "world":
        names += ["L3G-Gen/L3G-Gen.pt", "L3G-Gen/L3G-Gen.yaml"]
    assets = [(REPOSITORY, args.repo_type, None, name) for name in names]
    assets += [(WAN_REPOSITORY, "model", WAN_REVISION, "Wan2.1_VAE.pth")]
    if args.profile == "world":
        assets += [(BASE_REPOSITORY, "model", BASE_REVISION, BASE_FILE)]
    args.local_dir.mkdir(parents=True, exist_ok=True)
    for repo, kind, revision, filename in assets:
        destination = args.config_dir if filename.endswith(".yaml") else args.local_dir
        destination.mkdir(parents=True, exist_ok=True)
        target = destination / Path(filename).name
        source = hf_hub_download(repo, filename, repo_type=kind, revision=revision)
        with tempfile.TemporaryDirectory(prefix=".download-", dir=destination) as work:
            temporary = Path(work) / target.name
            shutil.copy2(source, temporary)
            temporary.replace(target)
        print(f"Downloaded {repo}/{filename} to {target}", flush=True)


if __name__ == "__main__":
    main()
