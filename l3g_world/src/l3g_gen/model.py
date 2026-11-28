"""Inference-only Cosmos video generation with retrieved latents, Gaussian memory, and UCPE camera conditioning."""

from pathlib import Path
from types import MethodType
import torch
from torch import nn
from l3g_world.src.l3g_gen.text import prepare_projection
from l3g_world.src.l3g_gen.history import INPUT_SINK_POSITION, SINK_REFERENCE_OFFSET
from l3g_world.src.l3g_gen.components.ucpe_camera import camera_inputs
from l3g_world.src.l3g_gen.components.lora import LoRALinear
from l3g_world.src.l3g_gen.components.temporal_rope import generate_embeddings
from ucpe.camera_control import UcpeSelfAttention


class CosmosI2VUCPELoRA(nn.Module):
    def __init__(
        self,
        pretrained_checkpoint,
        null_context,
        projection_sha256,
        lora_rank=16,
        lora_alpha=16,
        ucpe_compress=8,
        ucpe_translation_scale=1.0,
        max_references=3,
        reference_rope_offset=-128,
        flow_shift=5.0,
        height=480,
        width=832,
    ):
        super().__init__()
        from cosmos_predict2._src.predict2.networks.minimal_v1_lvg_dit import (
            MinimalV1LVGDiT,
        )
        from cosmos_predict2._src.predict2.networks.minimal_v4_dit import SACConfig

        if not 0 <= max_references <= 3 or reference_rope_offset + max_references >= 0:
            raise ValueError(
                "References require 0..3 frames and negative separated temporal positions"
            )
        if 2048 % ucpe_compress or 16 % ucpe_compress or flow_shift <= 0:
            raise ValueError("Invalid UCPE compression or flow shift")
        (self.height, self.width) = (height, width)
        (self.max_references, self.reference_rope_offset) = (
            max_references,
            reference_rope_offset,
        )
        self.ucpe_translation_scale = float(ucpe_translation_scale)
        self.flow_shift = flow_shift
        self.pretrained_checkpoint = str(Path(pretrained_checkpoint).resolve())
        self.net = MinimalV1LVGDiT(
            max_img_h=240,
            max_img_w=240,
            max_frames=128,
            in_channels=16,
            out_channels=16,
            patch_spatial=2,
            patch_temporal=1,
            concat_padding_mask=True,
            model_channels=2048,
            num_blocks=28,
            num_heads=16,
            mlp_ratio=4.0,
            atten_backend="torch",
            crossattn_emb_channels=1024,
            use_crossattn_projection=True,
            crossattn_proj_in_channels=100352,
            pos_emb_cls="rope3d",
            pos_emb_learnable=True,
            pos_emb_interpolation="crop",
            use_adaln_lora=True,
            adaln_lora_dim=256,
            rope_h_extrapolation_ratio=3.0,
            rope_w_extrapolation_ratio=3.0,
            rope_t_extrapolation_ratio=1.0,
            rope_enable_fps_modulation=False,
            use_wan_fp32_strategy=True,
            timestep_scale=0.001,
            sac_config=SACConfig(mode="none"),
        )
        payload = torch.load(
            pretrained_checkpoint, map_location="cpu", weights_only=True, mmap=True
        )
        weights = {
            key.removeprefix("net."): value
            for (key, value) in payload.items()
            if key.startswith("net.") and (not key.endswith(".attn_op._extra_state"))
        }
        self.net.load_state_dict(weights, strict=True)
        del weights, payload
        self.net.disable_context_parallel()
        self.net.requires_grad_(False)
        self.projection_sha256 = prepare_projection(self.net, projection_sha256)
        self.net.crossattn_proj = nn.Identity()
        self.register_buffer(
            "null_context", null_context.detach().clone(), persistent=False
        )
        old = self.net.x_embedder.proj[1]
        projection = nn.Linear(35 * 4, 2048, bias=False, device=old.weight.device)
        with torch.no_grad():
            projection.weight.zero_()
            projection.weight[:, :64].copy_(old.weight[:, :64])
            projection.weight[:, 132:140].copy_(old.weight[:, 64:72])
        self.net.x_embedder.proj[1] = projection
        self.net.in_channels = 34
        self.net.pos_embedder.generate_embeddings = MethodType(
            generate_embeddings, self.net.pos_embedder
        )
        for block in self.net.blocks:
            for name in ("q_proj", "k_proj", "v_proj", "output_proj"):
                setattr(
                    block.self_attn,
                    name,
                    LoRALinear(getattr(block.self_attn, name), lora_rank, lora_alpha),
                )
            for name in ("layer1", "layer2"):
                setattr(
                    block.mlp,
                    name,
                    LoRALinear(getattr(block.mlp, name), lora_rank, lora_alpha),
                )
            block.cam_self_attn = UcpeSelfAttention(
                dim=2048,
                attn_dim=2048 // ucpe_compress,
                num_heads=16 // ucpe_compress,
                patches_x=width // 16,
                patches_y=height // 16,
                image_width=width,
                image_height=height,
                emb_dim=3,
                adaptation_method="parallel",
            )

            def add_camera(attention, args, output, block=block):
                dtype = args[0].dtype
                block.cam_self_attn.prope_attn.to(dtype=dtype)
                camera = {k: v.to(dtype=dtype) for (k, v) in self._camera.items()}
                return output + block.cam_self_attn(args[0], camera)

            block.self_attn.register_forward_hook(add_camera)

    def _conditioning(self, batch, reference_count=None):
        clean = batch["latent"]
        (b, _, t, h, w) = clean.shape
        if (h * 8, w * 8) != (self.height, self.width):
            raise ValueError(
                "Cached resolution differs from configured camera patch grid"
            )
        has_sink = "input_sink_count" in batch
        explicit_ids = None
        if has_sink:
            if self.training or reference_count is not None:
                raise ValueError(
                    "The fixed input sink is supported only in full-context inference"
                )
            (counts, retrieved) = (
                batch["reference_count"],
                batch["retrieved_reference_count"],
            )
            if (
                not bool((batch["input_sink_count"] == 1).all())
                or not bool((counts == counts[0]).all())
                or (
                    not bool(
                        ((retrieved >= 0) & (retrieved <= self.max_references)).all()
                    )
                )
                or (not bool((counts == retrieved + 1).all()))
            ):
                raise ValueError(
                    "Expected one input sink plus at most three retrieved frames"
                )
            r = int(counts[0])
            explicit_ids = batch["reference_temporal_ids"]
            expected = torch.cat(
                [
                    torch.arange(
                        SINK_REFERENCE_OFFSET,
                        SINK_REFERENCE_OFFSET + r - 1,
                        device=clean.device,
                    ),
                    torch.tensor([INPUT_SINK_POSITION], device=clean.device),
                ]
            )
            if (
                explicit_ids.shape != (b, r)
                or not torch.equal(explicit_ids, expected[None].expand(b, -1))
                or batch["reference_latents"].shape[2] != r
                or (not bool((batch["reference_frame_indices"][:, -1] == -1).all()))
                or (not bool((batch["reference_frame_indices"][:, :-1] > 0).all()))
            ):
                raise ValueError(
                    "Use retrieved-frame RoPE -129..-127, followed by the input sink at -126"
                )
        else:
            available = min(self.max_references, int(batch["reference_count"].min()))
            r = available if reference_count is None else reference_count
            if not 0 <= r <= available:
                raise ValueError("Requested reference count is unavailable")
        ids = batch["reference_frame_indices"][:, :r]
        order = (
            torch.arange(r, device=clean.device)[None].expand(b, -1)
            if has_sink
            else ids.argsort(dim=1)
        )
        refs = batch["reference_latents"][:, :, :r].gather(
            2, order[:, None, :, None, None].expand(b, 16, r, h, w)
        )
        poses = batch["camera"]["c2w_opencv_metric"]
        intrinsics = batch["camera"]["intrinsics_images4"]
        if poses.shape[1] != t or intrinsics.shape[1] != t:
            raise ValueError("Expected exactly one camera per latent frame")
        ref_poses = batch["reference_c2w"][:, :r].gather(
            1, order[:, :, None, None].expand(b, r, 4, 4)
        )
        ref_intrinsics = batch["reference_intrinsics"][:, :r].gather(
            1, order[:, :, None, None].expand(b, r, 3, 3)
        )
        self._camera = camera_inputs(
            torch.cat([ref_poses, poses], 1),
            torch.cat([ref_intrinsics, intrinsics], 1),
            batch["camera"]["image_size_hw"],
            poses[:, 0],
            self.height,
            self.width,
            self.ucpe_translation_scale,
        )
        self.net.pos_embedder.temporal_ids = torch.cat(
            [
                explicit_ids[0]
                if has_sink
                else torch.arange(
                    self.reference_rope_offset,
                    self.reference_rope_offset + r,
                    device=clean.device,
                ),
                torch.arange(t, device=clean.device),
            ]
        )
        gs = torch.cat(
            [batch["gs_features"].to(clean), batch["gs_mask"].to(clean)], dim=1
        )
        # Keep the published sampling RNG sequence while retaining all conditioning.
        dropped = torch.rand(b, device=clean.device) < 0.0
        gs = gs * (~dropped).to(gs.dtype).view(b, 1, 1, 1, 1)
        gs = torch.cat(
            [torch.zeros(b, 17, r, h, w, device=clean.device, dtype=clean.dtype), gs], 2
        )
        mask = torch.zeros(b, 1, r + t, h, w, device=clean.device, dtype=clean.dtype)
        mask[:, :, : r + 1] = 1
        return {
            "refs": refs,
            "gs": gs,
            "mask": mask,
            "r": r,
            "clean": clean,
            "gs_dropped": dropped,
            "reference_ids": ids.gather(1, order),
            "c2w": torch.cat([ref_poses, poses], 1),
            "temporal_rope_ids": self.net.pos_embedder.temporal_ids[None].expand(b, -1),
            "camera_inputs": self._camera,
        }

    def _velocity(self, noisy, sigma, context, conditioning):
        (clean, r) = (conditioning["clean"], conditioning["r"])
        target = torch.cat([clean[:, :, :1], noisy[:, :, 1:]], dim=2)
        inputs = torch.cat([conditioning["refs"], target], dim=2)
        inputs = torch.cat([inputs, conditioning["gs"]], dim=1)
        timesteps = sigma.float()[:, None].expand(-1, inputs.shape[2]) * 1000.0
        result = self.net(
            inputs,
            timesteps,
            context,
            condition_video_input_mask_B_C_T_H_W=conditioning["mask"],
            padding_mask=torch.zeros(
                clean.shape[0], 1, *clean.shape[-2:], device=clean.device
            ),
        )
        return result[:, :, r:]

    @torch.no_grad()
    def sample(self, batch, steps=16, guidance=3.0, reference_count=None):
        if steps < 1:
            raise ValueError("Sampling steps must be positive")
        cond = self._conditioning(batch, reference_count)
        self.last_sample_conditioning = cond
        clean = cond["clean"]
        x = torch.randn_like(clean).float()
        x[:, :, :1] = clean[:, :, :1]
        schedule = torch.linspace(1, 0, steps + 1, device=clean.device)
        schedule = self.flow_shift * schedule / (1 + (self.flow_shift - 1) * schedule)
        for current, following in zip(schedule, schedule[1:]):
            sigma = current.expand(clean.shape[0])
            velocity = self._velocity(
                x.to(clean.dtype), sigma, batch["context"], cond
            ).float()
            if guidance != 1:
                unconditional = self._velocity(
                    x.to(clean.dtype),
                    sigma,
                    self.null_context.expand(clean.shape[0], -1, -1),
                    cond,
                ).float()
                velocity = unconditional + guidance * (velocity - unconditional)
            x += (following - current) * velocity
            x[:, :, :1] = clean[:, :, :1]
        return x

    @torch.no_grad()
    def load_checkpoint_state_dict(self, state, allow_pretrained_relocation=False):
        base_matches = state["pretrained_checkpoint"] == self.pretrained_checkpoint
        if allow_pretrained_relocation:
            base_matches = (
                Path(state["pretrained_checkpoint"]).name
                == Path(self.pretrained_checkpoint).name
            )
        if not base_matches or state["projection_sha256"] != self.projection_sha256:
            raise ValueError("Adapter checkpoint base model/text cache mismatch")

        parameters = {
            name: (name, value)
            for name, value in self.named_parameters()
            if value.requires_grad
        }
        saved = {name: (name, value) for name, value in state["parameters"].items()}
        if len(parameters) != len(saved) or parameters.keys() != saved.keys():
            missing = sorted(parameters.keys() - saved.keys())
            unexpected = sorted(saved.keys() - parameters.keys())
            raise ValueError(
                f"Adapter parameter keys differ; missing={missing[:5]}, unexpected={unexpected[:5]}"
            )
        for key, (parameter_name, parameter) in parameters.items():
            (saved_name, saved_value) = saved[key]
            if parameter.shape != saved_value.shape:
                raise ValueError(
                    f"Adapter parameter shape differs for {parameter_name} (saved as {saved_name}): expected {tuple(parameter.shape)}, got {tuple(saved_value.shape)}"
                )
            parameter.copy_(saved_value)
