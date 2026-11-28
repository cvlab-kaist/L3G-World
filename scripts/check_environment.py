"""Check the source tree and native dependencies before loading large models."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import l3g_world
import torch
import torchvision
import gsplat
import flash_attn
import xformers
import transformer_engine.pytorch
from l3g_world.src.l3g_gen.model import CosmosI2VUCPELoRA
from cosmos_predict2._src.predict2.networks.minimal_v1_lvg_dit import MinimalV1LVGDiT
from l3g_world.src.l3g_mem.runtime import GaussianMemory
from l3g_world.src.util.vae import VideoVAE
import splatfactory
import cosmos_predict2

print(
    f"Python {sys.version.split()[0]}, PyTorch {torch.__version__}, CUDA {torch.version.cuda}"
)
for module in [l3g_world, splatfactory, cosmos_predict2]:
    path = Path(module.__file__).resolve()
    assert path.is_relative_to(l3g_world.ROOT), f"Imported a different checkout: {path}"
    print(path)
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
else:
    print("CUDA unavailable to this process")
