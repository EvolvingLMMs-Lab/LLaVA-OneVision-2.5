"""Unit and integration tests for backward-compatible 3D Vision RoPE frequency interleaving."""
from __future__ import annotations

import argparse
import ast
import dataclasses
import importlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import types

from packaging.version import Version
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def _bitwise(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    )


def _load_module(rel_path: str, module_name: str, monkeypatch=None):
    spec = importlib.util.spec_from_file_location(module_name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    if monkeypatch is not None:
        monkeypatch.setitem(sys.modules, module_name, mod)
    else:
        sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def rotate_half_interleaved(x: torch.Tensor) -> torch.Tensor:
    x_even = x[..., ::2]
    x_odd = x[..., 1::2]
    return torch.stack((-x_odd, x_even), dim=-1).flatten(-2)


def apply_rope(q: torch.Tensor, k: torch.Tensor, freqs_half: torch.Tensor, interleave_freqs: bool):
    if interleave_freqs:
        freqs = freqs_half.repeat_interleave(2, dim=-1)
    else:
        freqs = torch.cat([freqs_half, freqs_half], dim=-1)
    cos = freqs.cos().unsqueeze(1).float()
    sin = freqs.sin().unsqueeze(1).float()
    q_out = (q.float() * cos) + (rotate_half_interleaved(q.float()) * sin)
    k_out = (k.float() * cos) + (rotate_half_interleaved(k.float()) * sin)
    return q_out.to(q.dtype), k_out.to(k.dtype)


def build_466_freqs_from_positions(positions: torch.Tensor, head_dim: int = 64, base: float = 10000.0):
    half = head_dim // 2
    unit = half // 16
    t_size, h_size, w_size = 4 * unit, 6 * unit, 6 * unit
    inv_t = 1.0 / (base ** (torch.arange(t_size, dtype=torch.float32) / t_size))
    inv_h = 1.0 / (base ** (torch.arange(h_size, dtype=torch.float32) / h_size))
    inv_w = 1.0 / (base ** (torch.arange(w_size, dtype=torch.float32) / w_size))
    ft = positions[..., 0:1].float() * inv_t
    fh = positions[..., 1:2].float() * inv_h
    fw = positions[..., 2:3].float() * inv_w
    return torch.cat([ft, fh, fw], dim=-1)


# ---------------------------------------------------------------------------
# 1. Mathematical Reference & Backward-Compatibility Invariants
# ---------------------------------------------------------------------------


def test_legacy_bit_exact_backward_compatibility():
    torch.manual_seed(42)
    q = torch.randn(2, 16, 32, 64, dtype=torch.bfloat16)
    k = torch.randn(2, 16, 32, 64, dtype=torch.bfloat16)
    pos = torch.randint(0, 50, (2, 32, 3))
    freqs_half = build_466_freqs_from_positions(pos, head_dim=64)

    freqs_legacy = torch.cat([freqs_half, freqs_half], dim=-1)
    cos, sin = freqs_legacy.cos().unsqueeze(1).float(), freqs_legacy.sin().unsqueeze(1).float()
    q_ref = ((q.float() * cos) + (rotate_half_interleaved(q.float()) * sin)).to(q.dtype)
    k_ref = ((k.float() * cos) + (rotate_half_interleaved(k.float()) * sin)).to(k.dtype)

    q_new, k_new = apply_rope(q, k, freqs_half, interleave_freqs=False)
    assert _bitwise(q_new, q_ref)
    assert _bitwise(k_new, k_ref)


def test_orthogonal_norm_preservation():
    torch.manual_seed(42)
    q = torch.randn(2, 16, 64, 64, dtype=torch.float32)
    k = torch.randn(2, 16, 64, 64, dtype=torch.float32)
    pos = torch.randint(0, 300, (2, 64, 3))
    freqs_half = build_466_freqs_from_positions(pos, head_dim=64)

    q_rot, k_rot = apply_rope(q, k, freqs_half, interleave_freqs=True)
    assert torch.allclose(q_rot.norm(dim=-1), q.norm(dim=-1), atol=1e-5, rtol=1e-5)
    assert torch.allclose(k_rot.norm(dim=-1), k.norm(dim=-1), atol=1e-5, rtol=1e-5)


def test_orthogonal_3d_relative_shift_invariance():
    torch.manual_seed(42)
    q = torch.randn(1, 16, 20, 64, dtype=torch.float32)
    k = torch.randn(1, 16, 20, 64, dtype=torch.float32)
    p1 = torch.randint(0, 40, (1, 20, 3))
    offset = torch.randint(-5, 15, (1, 20, 3))
    p2 = p1 + offset
    global_shift = torch.tensor([[[19, 37, 53]]])

    q1, _ = apply_rope(q, k, build_466_freqs_from_positions(p1), interleave_freqs=True)
    _, k2 = apply_rope(q, k, build_466_freqs_from_positions(p2), interleave_freqs=True)
    dots_orig = (q1 * k2).sum(dim=-1)

    q1_s, _ = apply_rope(q, k, build_466_freqs_from_positions(p1 + global_shift), interleave_freqs=True)
    _, k2_s = apply_rope(q, k, build_466_freqs_from_positions(p2 + global_shift), interleave_freqs=True)
    dots_shifted = (q1_s * k2_s).sum(dim=-1)

    assert torch.allclose(dots_orig, dots_shifted, atol=1e-4, rtol=1e-4)


def test_backward_gradient_adjoint_both_modes():
    torch.manual_seed(42)
    for interleave in (False, True):
        x = torch.randn(2, 8, 16, 64, dtype=torch.float64, requires_grad=True)
        g = torch.randn_like(x)
        pos = torch.randint(0, 30, (2, 16, 3))
        freqs_half = build_466_freqs_from_positions(pos, head_dim=64).double()
        freqs = freqs_half.repeat_interleave(2, dim=-1) if interleave else torch.cat([freqs_half, freqs_half], dim=-1)
        c, s = freqs.cos().unsqueeze(1), freqs.sin().unsqueeze(1)

        y = x * c + rotate_half_interleaved(x) * s
        y.backward(g)
        dx_analytic = g * c - rotate_half_interleaved(g * s)
        assert torch.allclose(x.grad, dx_analytic, atol=1e-12)


# ---------------------------------------------------------------------------
# 2. Hugging Face Modeling, Config Serialization & Consistency Harness
# ---------------------------------------------------------------------------


def test_onevision_encoder_hf_video_visible_indices_and_positions():
    import transformers

    if Version(transformers.__version__).release < (5, 0):
        pytest.skip("OneVisionEncoder v5 attention interface targets transformers >= 5.x")
    from transformers_impl.onevision_encoder.configuration_onevision_encoder import OneVisionEncoderConfig
    from transformers_impl.onevision_encoder.modeling_onevision_encoder import OneVisionEncoderModel

    cfg_default = OneVisionEncoderConfig(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,  # head_dim=64
        image_size=28,
        patch_size=14,
        rope_temporal_size=None,  # use actual T=3 frames -> non-zero temporal RoPE slice
        use_head=False,
    )
    cfg_default._attn_implementation = "eager"
    assert cfg_default.rope_interleave_freqs is False

    # Legacy dict without rope_interleave_freqs key must deserialize to False
    legacy_dict = cfg_default.to_dict()
    legacy_dict.pop("rope_interleave_freqs", None)
    assert OneVisionEncoderConfig.from_dict(legacy_dict).rope_interleave_freqs is False

    cfg_inter = OneVisionEncoderConfig.from_dict({**legacy_dict, "rope_interleave_freqs": True})
    cfg_inter._attn_implementation = "eager"
    assert cfg_inter.rope_interleave_freqs is True

    torch.manual_seed(7)
    model_legacy = OneVisionEncoderModel(cfg_default).eval()
    model_inter = OneVisionEncoderModel(cfg_inter).eval()
    model_inter.load_state_dict(model_legacy.state_dict())

    # 5D video (B=2, C=3, T=3, H=28, W=28) -> 12 patches/sample with t in {0, 1, 2}
    video_px = torch.randn(2, 3, 3, 28, 28)
    vis_idx = torch.tensor([[0, 2, 5, 7, 9, 11], [1, 3, 4, 6, 8, 10]], dtype=torch.long)
    pos_3d = torch.stack(
        torch.meshgrid(torch.arange(3), torch.arange(2), torch.arange(2), indexing="ij"), dim=-1
    ).reshape(1, 12, 3).expand(2, -1, -1).contiguous()

    with torch.no_grad():
        # Path A: grid + visible_indices token-dropping
        out_leg_vis = model_legacy(video_px, visible_indices=vis_idx).last_hidden_state
        out_int_vis = model_inter(video_px, visible_indices=vis_idx).last_hidden_state
        # Path B: explicit 3D patch_positions (B, S, 3)
        out_leg_pos = model_legacy(video_px, patch_positions=pos_3d).last_hidden_state
        out_int_pos = model_inter(video_px, patch_positions=pos_3d).last_hidden_state

        assert not torch.allclose(out_leg_vis, out_int_vis, atol=1e-4)
        assert not torch.allclose(out_leg_pos, out_int_pos, atol=1e-4)

        model_inter.config.rope_interleave_freqs = False
        assert _bitwise(model_inter(video_px, visible_indices=vis_idx).last_hidden_state, out_leg_vis)
        assert _bitwise(model_inter(video_px, patch_positions=pos_3d).last_hidden_state, out_leg_pos)


def test_llava_onevision2_dense_and_moe_vision_hf_both_modes():
    pytest.importorskip("huggingface_hub.dataclasses")
    import transformers

    if Version(transformers.__version__).release[:2] < (5, 5):
        pytest.skip("LlavaOnevision2 @strict PreTrainedConfig targets transformers >= 5.5")

    from transformers_impl.llavaonevision2.configuration_llava_onevision2 import LlavaOnevision2VisionConfig
    from transformers_impl.llavaonevision2.configuration_llava_onevision2_moe import (
        LlavaOnevision2VisionConfig as MoeVisionConfig,
    )
    from transformers_impl.llavaonevision2.modeling_llava_onevision2 import (
        LlavaOnevision2VisionPretrainedModel as DenseVisionModel,
    )
    from transformers_impl.llavaonevision2.modeling_llava_onevision2_moe import (
        LlavaOnevision2VisionPretrainedModel as MoeVisionModel,
    )

    for cfg_cls, model_cls in ((LlavaOnevision2VisionConfig, DenseVisionModel), (MoeVisionConfig, MoeVisionModel)):
        cfg = cfg_cls(
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=2,  # head_dim=64
            patch_size=14,
            spatial_merge_size=2,
            frame_windows_size=4,
            out_hidden_size=128,
            use_head=False,
        )
        cfg._attn_implementation = "eager"
        assert cfg.rope_interleave_freqs is False

        # Legacy config.json dict missing rope_interleave_freqs must resolve to False
        raw_legacy = cfg.to_dict()
        raw_legacy.pop("rope_interleave_freqs", None)
        assert cfg_cls.from_dict(raw_legacy).rope_interleave_freqs is False

        cfg_true = cfg_cls.from_dict({**raw_legacy, "rope_interleave_freqs": True})
        cfg_true._attn_implementation = "eager"
        assert cfg_true.rope_interleave_freqs is True

        torch.manual_seed(11)
        m_legacy = model_cls(cfg).eval()
        m_inter = model_cls(cfg_true).eval()
        m_inter.load_state_dict(m_legacy.state_dict())

        # Multi-frame T=3, H=4, W=4 (48 patches) -> non-zero T, H, and W RoPE frequencies
        grid_thw = torch.tensor([[3, 4, 4]], dtype=torch.long)
        patches = torch.randn(48, 3, 14, 14)
        pos_rowmajor = torch.stack(
            torch.meshgrid(torch.arange(3), torch.arange(4), torch.arange(4), indexing="ij"), dim=-1
        ).reshape(-1, 3)

        with torch.no_grad():
            # Test both explicit patch_positions and patch_positions=None (_default_patch_positions_from_grid)
            out_leg = m_legacy(patches, grid_thw=grid_thw, patch_positions=pos_rowmajor).last_hidden_state
            out_int = m_inter(patches, grid_thw=grid_thw, patch_positions=pos_rowmajor).last_hidden_state
            if cfg_cls is LlavaOnevision2VisionConfig:
                out_leg_auto = m_legacy(patches, grid_thw=grid_thw, patch_positions=None).last_hidden_state
                out_int_auto = m_inter(patches, grid_thw=grid_thw, patch_positions=None).last_hidden_state
                assert not torch.allclose(out_leg_auto, out_int_auto, atol=1e-4)

            dbg_leg = m_legacy.forward_debug(patches, grid_thw=grid_thw, patch_positions=pos_rowmajor)
            dbg_int = m_inter.forward_debug(patches, grid_thw=grid_thw, patch_positions=pos_rowmajor)

            rope_leg = dbg_leg["rotary_pos_emb"]  # (1, 48, 64)
            rope_int = dbg_int["rotary_pos_emb"]  # (1, 48, 64)
            # Confirm temporal slice (t > 0 frames) is non-zero
            assert rope_leg[0, 16:, :8].abs().max().item() > 0.0
            assert _bitwise(rope_leg[..., :32], rope_leg[..., 32:])
            assert _bitwise(rope_int[..., 0::2], rope_int[..., 1::2])
            assert _bitwise(rope_int[..., 0::2], rope_leg[..., :32])
            assert not torch.allclose(out_leg, out_int, atol=1e-4)

            m_inter.config.rope_interleave_freqs = False
            out_back = m_inter(patches, grid_thw=grid_thw, patch_positions=pos_rowmajor).last_hidden_state
            assert _bitwise(out_back, out_leg)


def test_align_rotary_debug_and_conftest_cli_forwarding(tmp_path, monkeypatch):
    utils = _load_module("tests/consistency/test_consistency_utils.py", "_test_consistency_utils_rope", monkeypatch)
    conftest = _load_module("tests/conftest.py", "_test_conftest_rope", monkeypatch)

    mcore_half = torch.randn(12, 32)
    hf_legacy = torch.cat([mcore_half, mcore_half], dim=-1).unsqueeze(0)
    hf_inter = mcore_half.repeat_interleave(2, dim=-1).unsqueeze(0)

    a_leg, b_leg = utils.align_rotary_debug_tensors(hf_legacy, mcore_half)
    assert torch.equal(torch.from_numpy(a_leg), torch.from_numpy(b_leg))

    a_int, b_int = utils.align_rotary_debug_tensors(hf_inter, mcore_half, interleave_freqs=True)
    assert torch.equal(torch.from_numpy(a_int), torch.from_numpy(b_int))

    # Verify conftest._build_megatron_cli_args forwards --vision-rope-interleave-freqs iff True
    hf_dir = tmp_path / "hf_ckpt"
    hf_dir.mkdir()
    (hf_dir / "config.json").write_text(json.dumps({"vision_config": {}}), encoding="utf-8")
    args_default = conftest._build_megatron_cli_args(
        hf_model_path=str(hf_dir), mcore_checkpoint_path="/tmp/mc", tp=1, pp=1
    )
    assert "--vision-rope-interleave-freqs" not in args_default

    (hf_dir / "config.json").write_text(
        json.dumps({"vision_config": {"rope_interleave_freqs": True}}), encoding="utf-8"
    )
    args_true = conftest._build_megatron_cli_args(
        hf_model_path=str(hf_dir), mcore_checkpoint_path="/tmp/mc", tp=1, pp=1
    )
    assert "--vision-rope-interleave-freqs" in args_true


# ---------------------------------------------------------------------------
# 3. Megatron Config / CLI & Triton Fused Kernel Parity (CUDA)
# ---------------------------------------------------------------------------


def test_megatron_vision_config_defaults_and_cli_arg(monkeypatch):
    for pkg, rel in (
        ("aiak_training_llm", "aiak_training_llm"),
        ("aiak_training_llm.utils", "aiak_training_llm/utils"),
        ("aiak_training_llm.models", "aiak_training_llm/models"),
        ("aiak_training_llm.models.llava_onevision2", "aiak_training_llm/models/llava_onevision2"),
        ("aiak_training_llm.train", "aiak_training_llm/train"),
    ):
        if pkg not in sys.modules:
            m = types.ModuleType(pkg)
            m.__path__ = [str(ROOT / rel)]
            monkeypatch.setitem(sys.modules, pkg, m)

    _load_module("aiak_training_llm/utils/constants.py", "aiak_training_llm.utils.constants", monkeypatch)
    _load_module("aiak_training_llm/models/factory.py", "aiak_training_llm.models.factory", monkeypatch)
    ov2_cfg = _load_module(
        "aiak_training_llm/models/llava_onevision2/llava_onevision2_config.py",
        "aiak_training_llm.models.llava_onevision2.llava_onevision2_config",
        monkeypatch,
    )
    for arch in ("llava-onevision2-4b", "llava-onevision2_5-4b", "llava-onevision2_5-35b-a3b"):
        vc = ov2_cfg.get_vision_config("llava_onevision2", arch)
        assert vc.vision_rope_interleave_freqs is False

    # Critical invariant: vision_rope_interleave_freqs must NOT be on LlavaOnevision2Config
    # so arguments.py:_validate_extra_model_args never clobbers --vision-rope-interleave-freqs.
    assert "vision_rope_interleave_freqs" not in {f.name for f in dataclasses.fields(ov2_cfg.LlavaOnevision2Config)}

    # Compile and execute the actual _add_extra_multimodal_args AST node from arguments.py
    arg_src = (ROOT / "aiak_training_llm/train/arguments.py").read_text(encoding="utf-8")
    tree = ast.parse(arg_src, filename="arguments.py")
    fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_add_extra_multimodal_args")
    mod_ast = ast.Module(body=[fn_node], type_ignores=[])
    constants_mod = sys.modules["aiak_training_llm.utils.constants"]
    ns = {"constants": constants_mod, "get_support_model_archs": lambda _fams: ["llava-onevision2_5-4b"]}
    exec(compile(mod_ast, "arguments.py", "exec"), ns)
    parser = ns["_add_extra_multimodal_args"](argparse.ArgumentParser())
    assert parser.parse_args([]).vision_rope_interleave_freqs is False
    assert parser.parse_args(["--vision-rope-interleave-freqs"]).vision_rope_interleave_freqs is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@pytest.mark.parametrize("interleave_freqs", [False, True])
def test_triton_fused_vision_rope_fp32_kernels_bitwise(interleave_freqs: bool, monkeypatch):
    pytest.importorskip("triton")
    fvr = _load_module(
        "aiak_training_llm/models/llava_onevision2/fused_vision_rope.py",
        "_test_fused_vision_rope_mod",
        monkeypatch,
    )
    torch.manual_seed(0)
    T, H, D = 257, 4, 64
    base_buf = torch.randn(T, H, 2 * D, device="cuda", dtype=torch.bfloat16)
    base_buf[0].zero_()
    base_buf[1].fill_(-0.0)  # exercise IEEE-754 signed -0.0 handling
    t = base_buf[..., :D]  # strided view, matching Q/K slice of mixed QKV
    freqs = torch.randn(T, 1, 1, D // 2, device="cuda", dtype=torch.float32) * 3.0
    cu = torch.tensor([0, 113, T], dtype=torch.int32, device="cuda")
    assert fvr.supported(t, freqs, cu)
    g = torch.randn(T, H, D, device="cuda", dtype=torch.bfloat16)
    g[0].zero_()
    g[1].fill_(-0.0)

    # Exact fp32 reference matching fused_vision_rope rounding contract
    ref_in = t.detach().clone().requires_grad_()
    tf = ref_in.float()
    f = freqs.squeeze(1)
    if interleave_freqs:
        c_ref = f.cos().float().repeat_interleave(2, dim=-1)
        s_ref = f.sin().float().repeat_interleave(2, dim=-1)
    else:
        c_ref = f.cos().float().repeat(1, 1, 2)
        s_ref = f.sin().float().repeat(1, 1, 2)
    ref_out = ((tf * c_ref) + (rotate_half_interleaved(tf) * s_ref)).to(torch.bfloat16)
    ref_out.backward(g)

    # Active kernel2 path via public API
    out_in = t.detach().requires_grad_()
    out = fvr.fused_apply_rotary_pos_emb_vision(out_in, freqs, interleave_freqs=interleave_freqs)
    out.backward(g)
    assert _bitwise(out, ref_out)
    assert _bitwise(out_in.grad.contiguous(), ref_in.grad)

    # Also verify v1 _rope_fwd_kernel / _rope_bwd_kernel directly
    c_tab, s_tab = fvr._cos_sin(freqs)
    v1_out = torch.empty_like(ref_out)
    fvr._launch(fvr._rope_fwd_kernel, t, c_tab, s_tab, v1_out, interleave_freqs=interleave_freqs)
    v1_grad = torch.empty_like(ref_in.grad)
    fvr._launch(fvr._rope_bwd_kernel, g, c_tab, s_tab, v1_grad, interleave_freqs=interleave_freqs)
    assert _bitwise(v1_out, ref_out)
    assert _bitwise(v1_grad, ref_in.grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@pytest.mark.parametrize("interleave_freqs", [False, True])
def test_triton_fused_vit_rope_bf16_and_qkv_rope_bitwise(interleave_freqs: bool, monkeypatch):
    pytest.importorskip("triton")
    fvr_bf16 = _load_module(
        "aiak_training_llm/models/llava_onevision2/fused_vit_rope_bf16.py",
        "_test_fused_vit_rope_bf16_mod",
        monkeypatch,
    )
    fqkv = _load_module(
        "aiak_training_llm/models/llava_onevision2/fused_vit_qkv_rope.py",
        "_test_fused_vit_qkv_rope_mod",
        monkeypatch,
    )
    torch.manual_seed(123)
    N, H, D = 193, 16, 64
    mixed_qkv = torch.randn(N, 1, 3 * H * D, device="cuda", dtype=torch.bfloat16)
    mixed_qkv[0].zero_()
    mixed_qkv[1].fill_(-0.0)
    freqs = torch.randn(N, 1, 1, D // 2, device="cuda", dtype=torch.float32) * 2.5
    f = freqs.squeeze(1)
    if interleave_freqs:
        cos_ = f.cos().to(torch.bfloat16).repeat_interleave(2, dim=-1)
        sin_ = f.sin().to(torch.bfloat16).repeat_interleave(2, dim=-1)
    else:
        cos_ = f.cos().to(torch.bfloat16).repeat(1, 1, 2)
        sin_ = f.sin().to(torch.bfloat16).repeat(1, 1, 2)
    assert fvr_bf16.usable(mixed_qkv.view(N, H, 3 * D)[..., :D], cos_, sin_)

    dq = torch.randn(N, H, D, device="cuda", dtype=torch.bfloat16)
    dk = torch.randn(N, H, D, device="cuda", dtype=torch.bfloat16)
    dv = torch.randn(N, H, D, device="cuda", dtype=torch.bfloat16)
    dq[0].zero_()
    dk[1].fill_(-0.0)

    # Eager bf16 reference
    m_ref = mixed_qkv.clone().requires_grad_()
    q_r, k_r, v_r = m_ref.view(N, H, 3 * D).split(D, dim=-1)
    q_ref = (q_r * cos_) + (rotate_half_interleaved(q_r) * sin_)
    k_ref = (k_r * cos_) + (rotate_half_interleaved(k_r) * sin_)
    v_ref = v_r.contiguous()
    torch.autograd.backward([q_ref, k_ref, v_ref], [dq, dk, dv])

    # fused_vit_rope_bf16 path
    m_bf16 = mixed_qkv.clone().requires_grad_()
    q_b, k_b, v_b = m_bf16.view(N, H, 3 * D).split(D, dim=-1)
    q_bf16 = fvr_bf16.fused_vision_rope(q_b, cos_, sin_)
    k_bf16 = fvr_bf16.fused_vision_rope(k_b, cos_, sin_)
    v_bf16 = v_b.contiguous()
    torch.autograd.backward([q_bf16, k_bf16, v_bf16], [dq, dk, dv])
    assert _bitwise(q_bf16, q_ref) and _bitwise(k_bf16, k_ref)
    assert _bitwise(m_bf16.grad, m_ref.grad)

    # fused_vit_qkv_rope path (used by vit_local_tp.py)
    m_qkv = mixed_qkv.clone().requires_grad_()
    q_f, k_f, v_f = fqkv.fused_vit_qkv_rope(m_qkv, cos_, sin_, H, D)
    torch.autograd.backward([q_f, k_f, v_f], [dq, dk, dv])
    assert _bitwise(q_f, q_ref) and _bitwise(k_f, k_ref) and _bitwise(v_f, v_ref)
    assert _bitwise(m_qkv.grad, m_ref.grad)


def _import_layer_spec_with_stubs(monkeypatch):
    if str(ROOT) not in sys.path:
        monkeypatch.syspath_prepend(str(ROOT))
    if (ROOT / "aiak_megatron").is_dir() and str(ROOT / "aiak_megatron") not in sys.path:
        monkeypatch.syspath_prepend(str(ROOT / "aiak_megatron"))

    before_keys = set(sys.modules.keys())
    try:
        return importlib.import_module("aiak_training_llm.models.llava_onevision2.llava_onevision2_layer_spec")
    except (ModuleNotFoundError, ImportError):
        for k in list(sys.modules.keys()):
            if k not in before_keys:
                sys.modules.pop(k, None)

    def _ensure_mod(name: str, attrs: dict | None = None):
        m = types.ModuleType(name)
        if attrs:
            for k, v in attrs.items():
                setattr(m, k, v)
        monkeypatch.setitem(sys.modules, name, m)
        return m

    for pkg in (
        "megatron",
        "megatron.core",
        "megatron.core.extensions",
        "megatron.core.fusions",
        "megatron.core.transformer",
        "megatron.core.tensor_parallel",
    ):
        _ensure_mod(pkg, {"__path__": []})
    _ensure_mod(
        "megatron.core",
        {
            "__path__": [],
            "parallel_state": types.SimpleNamespace(model_parallel_is_initialized=lambda: False),
        },
    )
    _ensure_mod(
        "megatron.core.extensions.transformer_engine",
        {
            "TEDotProductAttention": torch.nn.Module,
            "TEColumnParallelLinear": torch.nn.Module,
            "TELayerNormColumnParallelLinear": torch.nn.Module,
            "TELinear": torch.nn.Module,
            "TERowParallelLinear": torch.nn.Module,
        },
    )
    _ensure_mod("megatron.core.fusions.fused_bias_dropout", {"get_bias_dropout_add": object})
    _ensure_mod(
        "megatron.core.transformer.attention",
        {"SelfAttention": torch.nn.Module, "SelfAttentionSubmodules": object},
    )
    _ensure_mod(
        "megatron.core.transformer.enums",
        {"AttnMaskType": types.SimpleNamespace(no_mask=0, padding=1, causal=2, arbitrary=3)},
    )
    _ensure_mod("megatron.core.transformer.mlp", {"MLP": torch.nn.Module, "MLPSubmodules": object})
    _ensure_mod("megatron.core.transformer.spec_utils", {"ModuleSpec": object, "build_module": object})
    _ensure_mod("megatron.core.transformer.transformer_config", {"TransformerConfig": object})
    _ensure_mod("megatron.core.transformer.module", {"MegatronModule": torch.nn.Module})
    _ensure_mod(
        "megatron.core.transformer.transformer_layer",
        {"TransformerLayer": torch.nn.Module, "TransformerLayerSubmodules": object},
    )
    _ensure_mod("megatron.core.tensor_parallel.layers", {"ColumnParallelLinear": torch.nn.Module})
    for pkg in (
        "aiak_training_llm",
        "aiak_training_llm.utils",
        "aiak_training_llm.models",
        "aiak_training_llm.models.custom",
        "aiak_training_llm.models.custom.common",
        "aiak_training_llm.models.llava_onevision1_5",
        "aiak_training_llm.models.llava_onevision2",
    ):
        _ensure_mod(pkg, {"__path__": [str(ROOT / pkg.replace(".", "/"))]})
    _ensure_mod("aiak_training_llm.models.custom.common.local_norm", {"LocalNorm": torch.nn.Module})
    _ensure_mod(
        "aiak_training_llm.models.llava_onevision2.adapter",
        {"AdapterSubmodules": object, "get_adapter_type": lambda: "LINEAR"},
    )
    opt_sw = _load_module("aiak_training_llm/utils/opt_switches.py", "aiak_training_llm.utils.opt_switches", monkeypatch)
    setattr(sys.modules["aiak_training_llm.utils"], "opt_switches", opt_sw)
    _ensure_mod(
        "aiak_training_llm.models.llava_onevision1_5.llava_onevision1_5_layer_spec",
        {"get_qwen_layer_with_te_spec": object},
    )

    has_triton = importlib.util.find_spec("triton") is not None
    triton_mods = (
        (
            "aiak_training_llm/models/llava_onevision2/fused_vit_rope_bf16.py",
            "aiak_training_llm.models.llava_onevision2.fused_vit_rope_bf16",
        ),
        (
            "aiak_training_llm/models/llava_onevision2/fused_vit_qkv_rope.py",
            "aiak_training_llm.models.llava_onevision2.fused_vit_qkv_rope",
        ),
        (
            "aiak_training_llm/models/llava_onevision2/fused_vision_rope.py",
            "aiak_training_llm.models.llava_onevision2.fused_vision_rope",
        ),
    )
    for rel, full_name in triton_mods:
        if has_triton:
            mod = _load_module(rel, full_name, monkeypatch)
        else:
            mod = _ensure_mod(full_name, {"ENABLED": False, "usable": lambda *_a: False, "supported": lambda *_a: False})
        setattr(sys.modules["aiak_training_llm.models.llava_onevision2"], full_name.rsplit(".", 1)[-1], mod)

    for rel, full_name in (
        (
            "aiak_training_llm/models/llava_onevision2/vit_local_tp.py",
            "aiak_training_llm.models.llava_onevision2.vit_local_tp",
        ),
        (
            "aiak_training_llm/models/llava_onevision2/llava_onevision2_layer_spec.py",
            "aiak_training_llm.models.llava_onevision2.llava_onevision2_layer_spec",
        ),
    ):
        mod = _load_module(rel, full_name, monkeypatch)
        setattr(sys.modules["aiak_training_llm.models.llava_onevision2"], full_name.rsplit(".", 1)[-1], mod)
    return sys.modules["aiak_training_llm.models.llava_onevision2.llava_onevision2_layer_spec"]


def test_megatron_apply_rotary_and_vit_local_tp_shared_cache(monkeypatch):
    ls = _import_layer_spec_with_stubs(monkeypatch)
    vltp = sys.modules["aiak_training_llm.models.llava_onevision2.vit_local_tp"]
    monkeypatch.delenv("OV2_OPT_FUSED_VISION_ROPE", raising=False)
    monkeypatch.setattr(ls._fused_vit_rope_bf16, "ENABLED", False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(99)
    T, H, D = 32, 4, 64
    t_thd = torch.randn(T, H, D, device=device, dtype=torch.bfloat16)
    freqs = torch.randn(T, 1, 1, D // 2, device=device, dtype=torch.float32)
    cu = torch.tensor([0, 16, T], dtype=torch.int32, device=device)

    cfg_false = types.SimpleNamespace(vision_rope_interleave_freqs=False, flash_decode=False)
    cfg_true = types.SimpleNamespace(vision_rope_interleave_freqs=True, flash_decode=False)

    # 1. Passing rotary_interleaved=True with vision_rope_interleave_freqs=False MUST stay legacy
    out_false_default = ls.apply_rotary_pos_emb_vision(t_thd, freqs, cfg_false, cu_seqlens=cu, rotary_interleaved=False)
    out_false_rot_arg = ls.apply_rotary_pos_emb_vision(t_thd, freqs, cfg_false, cu_seqlens=cu, rotary_interleaved=True)
    out_none_cfg = ls.apply_rotary_pos_emb_vision(t_thd, freqs, None, cu_seqlens=cu, rotary_interleaved=True)
    assert _bitwise(out_false_default, out_false_rot_arg)
    assert _bitwise(out_false_default, out_none_cfg)

    # 2. Same freqs data_ptr toggled False -> True -> False must NOT collide in _ROPE_CACHE
    out_true = ls.apply_rotary_pos_emb_vision(t_thd, freqs, cfg_true, cu_seqlens=cu)
    out_false_again = ls.apply_rotary_pos_emb_vision(t_thd, freqs, cfg_false, cu_seqlens=cu)
    assert _bitwise(out_false_again, out_false_default)
    assert not torch.allclose(out_true.float(), out_false_default.float(), atol=1e-3)

    f_thd = freqs.squeeze(1)
    c_true = f_thd.cos().to(t_thd.dtype).repeat_interleave(2, dim=-1)
    s_true = f_thd.sin().to(t_thd.dtype).repeat_interleave(2, dim=-1)
    expected_true = (t_thd * c_true) + (rotate_half_interleaved(t_thd) * s_true)
    assert _bitwise(out_true, expected_true)

    # 4D sbhd path (cu_seqlens=None)
    t_sbhd = t_thd.unsqueeze(1)
    out_sbhd_true = ls.apply_rotary_pos_emb_vision(t_sbhd, freqs, cfg_true, cu_seqlens=None)
    c4_true = freqs.cos().to(t_sbhd.dtype).repeat_interleave(2, dim=-1)
    s4_true = freqs.sin().to(t_sbhd.dtype).repeat_interleave(2, dim=-1)
    expected_sbhd = (t_sbhd * c4_true) + (rotate_half_interleaved(t_sbhd) * s4_true)
    assert _bitwise(out_sbhd_true, expected_sbhd)

    if torch.cuda.is_available():
        pytest.importorskip("triton")
        g = torch.randn_like(t_thd)

        # 3a. Dispatch through _fused_vit_rope_bf16
        monkeypatch.setattr(ls._fused_vit_rope_bf16, "ENABLED", True)
        ls._ROPE_CACHE.clear()
        out_bf16_false = ls.apply_rotary_pos_emb_vision(t_thd, freqs, cfg_false, cu_seqlens=cu)
        out_bf16_true = ls.apply_rotary_pos_emb_vision(t_thd, freqs, cfg_true, cu_seqlens=cu)
        assert _bitwise(out_bf16_false, out_false_default)
        assert _bitwise(out_bf16_true, expected_true)

        # 3b. Dispatch through FUSED_VISION_ROPE: False (with rotary_interleaved=True) -> True -> False + backward
        monkeypatch.setattr(ls._fused_vit_rope_bf16, "ENABLED", False)
        monkeypatch.setenv("OV2_OPT_FUSED_VISION_ROPE", "1")
        x_f = t_thd.detach().clone().requires_grad_()
        y_f = ls.apply_rotary_pos_emb_vision(x_f, freqs, cfg_false, cu_seqlens=cu, rotary_interleaved=True)
        y_f.backward(g)
        x_t = t_thd.detach().clone().requires_grad_()
        y_t = ls.apply_rotary_pos_emb_vision(x_t, freqs, cfg_true, cu_seqlens=cu)
        y_t.backward(g)
        y_f2 = ls.apply_rotary_pos_emb_vision(t_thd, freqs, cfg_false, cu_seqlens=cu)
        assert _bitwise(y_f2, y_f)

        c_fp32_f = f_thd.cos().float().repeat(1, 1, 2)
        s_fp32_f = f_thd.sin().float().repeat(1, 1, 2)
        xr_f = t_thd.detach().clone().requires_grad_()
        tf_f = xr_f.float()
        yr_f = ((tf_f * c_fp32_f) + (rotate_half_interleaved(tf_f) * s_fp32_f)).to(t_thd.dtype)
        yr_f.backward(g)
        assert _bitwise(y_f, yr_f) and _bitwise(x_f.grad, xr_f.grad)

        c_fp32_t = f_thd.cos().float().repeat_interleave(2, dim=-1)
        s_fp32_t = f_thd.sin().float().repeat_interleave(2, dim=-1)
        xr_t = t_thd.detach().clone().requires_grad_()
        tf_t = xr_t.float()
        yr_t = ((tf_t * c_fp32_t) + (rotate_half_interleaved(tf_t) * s_fp32_t)).to(t_thd.dtype)
        yr_t.backward(g)
        assert _bitwise(y_t, yr_t) and _bitwise(x_t.grad, xr_t.grad)

        # 3c. Exercise vit_local_tp.LocalTPVisionSelfAttention.forward (FUSED_QKV_ROPE + shared _ROPE_CACHE)
        monkeypatch.delenv("OV2_OPT_FUSED_VISION_ROPE", raising=False)
        monkeypatch.setattr(vltp, "FUSED_QKV_ROPE", True)
        mixed_qkv = torch.randn(T, 1, 3 * H * D, device=device, dtype=torch.bfloat16)
        hidden = torch.randn(T, 1, H * D, device=device, dtype=torch.bfloat16)
        psp = types.SimpleNamespace(qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu)

        for cfg_mode, interleave in ((cfg_false, False), (cfg_true, True)):
            captured = {}
            attn = vltp.LocalTPVisionSelfAttention.__new__(vltp.LocalTPVisionSelfAttention)
            torch.nn.Module.__init__(attn)
            attn.config = cfg_mode
            attn.q_layernorm = None
            attn.k_layernorm = None
            attn.hidden_size_per_attention_head = D
            attn.checkpoint_core_attention = False
            attn.training = False
            attn._local_num_heads = attn._tp_num_heads = H
            attn._local_num_groups = attn._tp_num_groups = H
            attn.linear_qkv = lambda _x: (mixed_qkv, None)

            def _capture_core(q, k, v, *_a, **_kw):
                captured["q"], captured["k"], captured["v"] = q, k, v
                return q.reshape(T, 1, H * D)

            attn._local_core_attention = attn._tp_core_attention = _capture_core
            attn.linear_proj = lambda x: (x, None)

            ls._ROPE_CACHE.clear()
            attn.forward(hidden, attention_mask=None, rotary_pos_emb=freqs, packed_seq_params=psp)
            expected_key = (freqs.data_ptr(), tuple(freqs.shape), True, torch.bfloat16, interleave)
            assert expected_key in ls._ROPE_CACHE

            q_raw, k_raw, _ = mixed_qkv.view(T, H, 3 * D).split(D, dim=-1)
            q_expected = ls.apply_rotary_pos_emb_vision(q_raw, freqs, cfg_mode, cu_seqlens=cu)
            k_expected = ls.apply_rotary_pos_emb_vision(k_raw, freqs, cfg_mode, cu_seqlens=cu)
            assert _bitwise(captured["q"], q_expected)
            assert _bitwise(captured["k"], k_expected)


def test_merge_ov2_and_export_scripts_rope_interleave_wiring(tmp_path):
    for sh in (
        "examples/llava_onevision2_5/convert/convert_4b_ov25_mcore_to_hf.sh",
        "examples/llava_onevision2_5/convert/convert_35b_a3b_ov25_mcore_to_hf.sh",
    ):
        res = subprocess.run(["bash", "-n", str(ROOT / sh)], capture_output=True, text=True)
        assert res.returncode == 0, f"bash -n failed for {sh}: {res.stderr}"

    # Extract and behaviorally execute the post-merge tail (STREAMING_EXPORT + TRAIN_ROPE_INTERLEAVE)
    # from convert_4b_ov25_mcore_to_hf.sh in their actual script order.
    sh_text = (ROOT / "examples/llava_onevision2_5/convert/convert_4b_ov25_mcore_to_hf.sh").read_text(encoding="utf-8")
    marker = 'if [[ "${TRAIN_ROPE_INTERLEAVE:-0}" == "1" && -f "$SAVE/config.json" ]]; then'
    streaming_marker = "if [[ $STREAMING_EXPORT == 1 ]]; then"
    start = sh_text.index(marker)
    streaming_start = sh_text.rindex(streaming_marker)
    streaming_end = sh_text.index("\nfi", sh_text.index("finalize_streaming_export.py", streaming_start)) + 3
    # Guard against regression: TRAIN_ROPE_INTERLEAVE must run AFTER the post-merge STREAMING_EXPORT block
    assert start > streaming_end
    tail_snippet = sh_text[min(start, streaming_start) :]

    save_dir = tmp_path / "save model dir"  # include spaces in path
    save_dir.mkdir()
    tok_src = tmp_path / "streaming_tok_full_hf_dir"
    tok_src.mkdir()
    orig_cfg_bytes = (
        json.dumps(
            {
                "auto_map": {
                    "AutoConfig": "configuration_llava_onevision2.LlavaOnevision2Config",
                    "AutoModelForCausalLM": "modeling_llava_onevision2.LlavaOnevision2ForConditionalGeneration",
                },
                "vision_config": {"hidden_size": 1024},
            }
        ).encode("utf-8")
    )
    (save_dir / "config.json").write_bytes(orig_cfg_bytes)
    (save_dir / "configuration_llava_onevision2.py").write_text("# stale reference config\n", encoding="utf-8")
    (save_dir / "modeling_llava_onevision2.py").write_text("# stale reference modeling\n", encoding="utf-8")
    (tok_src / "config.json").write_bytes(orig_cfg_bytes)  # full HF dir lacking rope_interleave_freqs
    (tok_src / "configuration_llava_onevision2.py").write_text("# stale tokenizer-dir config\n", encoding="utf-8")
    (tok_src / "modeling_llava_onevision2.py").write_text("# stale tokenizer-dir modeling\n", encoding="utf-8")

    def _run_export_tail(flag: str, streaming: str = "0"):
        env = {
            "PATH": "/usr/bin:/bin",
            "TRAIN_ROPE_INTERLEAVE": flag,
            "STREAMING_EXPORT": streaming,
            "STREAMING_TOKENIZER": str(tok_src),
            "SCRIPT_DIR": str(ROOT / "examples/llava_onevision2_5/convert"),
            "SAVE": str(save_dir),
            "REPO_ROOT": str(ROOT),
        }
        cmd = (
            'python() {\n'
            '  case "$1" in *finalize_streaming_export.py) return 0 ;; esac\n'
            f'  "{sys.executable}" "$@"\n'
            '}\n'
            f"{tail_snippet}"
        )
        return subprocess.run(["bash", "-c", cmd], env=env, capture_output=True, text=True)

    # (a) Default False ("0", non-streaming): byte-for-byte untouched
    r0 = _run_export_tail("0", streaming="0")
    assert r0.returncode == 0, r0.stderr
    assert (save_dir / "config.json").read_bytes() == orig_cfg_bytes
    assert "rope_interleave_freqs" not in (save_dir / "modeling_llava_onevision2.py").read_text(encoding="utf-8")

    # (b) Opt-in True ("1") WITH STREAMING_EXPORT="1": register_streaming_tokens.py runs first and copies
    # stale config.json / modeling_*.py from STREAMING_TOKENIZER, then TRAIN_ROPE_INTERLEAVE stamps & refreshes
    r1 = _run_export_tail("1", streaming="1")
    assert r1.returncode == 0, r1.stderr
    updated_cfg = json.loads((save_dir / "config.json").read_text(encoding="utf-8"))
    assert updated_cfg["vision_config"]["rope_interleave_freqs"] is True
    assert "rope_interleave_freqs" in (save_dir / "configuration_llava_onevision2.py").read_text(encoding="utf-8")
    assert "rope_interleave_freqs" in (save_dir / "modeling_llava_onevision2.py").read_text(encoding="utf-8")

    # (c) MoE copy + refresh block in convert_35b_a3b_ov25_mcore_to_hf.sh copies and refreshes *_moe.py
    moe_sh = (ROOT / "examples/llava_onevision2_5/convert/convert_35b_a3b_ov25_mcore_to_hf.sh").read_text(
        encoding="utf-8"
    )
    moe_start = moe_sh.index("for f in config.json")
    moe_end = moe_sh.index("\nfi\n", moe_start) + 4
    moe_snippet = moe_sh[moe_start:moe_end]
    ref_moe = tmp_path / "ref_moe"
    save_moe = tmp_path / "save_moe"
    ref_moe.mkdir()
    save_moe.mkdir()
    (ref_moe / "config.json").write_text(
        json.dumps(
            {
                "auto_map": {
                    "AutoConfig": "configuration_llava_onevision2_moe.LlavaOnevision2MoeConfig",
                    "AutoModelForCausalLM": "modeling_llava_onevision2_moe.LlavaOnevision2ForConditionalGeneration",
                },
                "vision_config": {},
            }
        ),
        encoding="utf-8",
    )
    (ref_moe / "configuration_llava_onevision2_moe.py").write_text("# stale moe cfg\n", encoding="utf-8")
    (ref_moe / "modeling_llava_onevision2_moe.py").write_text("# stale moe mod\n", encoding="utf-8")
    r_moe = subprocess.run(
        ["bash", "-c", f'python() {{ "{sys.executable}" "$@"; }}\n{moe_snippet}'],
        env={
            "PATH": "/usr/bin:/bin",
            "REFERENCE": str(ref_moe),
            "SAVE": str(save_moe),
            "REPO_ROOT": str(ROOT),
            "TRAIN_ROPE_INTERLEAVE": "1",
        },
        capture_output=True,
        text=True,
    )
    assert r_moe.returncode == 0, r_moe.stderr
    assert "rope_interleave_freqs" in (save_moe / "modeling_llava_onevision2_moe.py").read_text(encoding="utf-8")

    # (d) Opt-in True ("1") with unrefreshable stale *_2_5.py in auto_map MUST fail loudly
    (save_dir / "modeling_llava_onevision2_5.py").write_text("# external stale 2.5 file\n", encoding="utf-8")
    updated_cfg["auto_map"]["AutoModelForCausalLM"] = (
        "modeling_llava_onevision2_5.LlavaOnevision2_5ForConditionalGeneration"
    )
    (save_dir / "config.json").write_text(json.dumps(updated_cfg), encoding="utf-8")
    r_stale = _run_export_tail("1", streaming="0")
    assert r_stale.returncode != 0 and "lacks rope_interleave_freqs support" in r_stale.stderr

    for rel in (
        "transformers_impl/merge_ov2/variants/dense.py",
        "transformers_impl/merge_ov2/variants/moe.py",
        "transformers_impl/merge_ov2/validators/vit_layerwise.py",
    ):
        src = (ROOT / rel).read_text(encoding="utf-8")
        assert "rope_interleave_freqs" in src
