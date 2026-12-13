"""Encoder compartido en espejo (splatsim/policies/mirror_encoder.py)."""
import pytest
import torch

pytest.importorskip("lerobot")
from lerobot.configs import FeatureType, PolicyFeature  # noqa: E402
from lerobot.policies.diffusion import DiffusionConfig, DiffusionPolicy  # noqa: E402

from splatsim.policies.mirror_encoder import (  # noqa: E402
    Mirrored, checkpoint_mirror, untied_copy, use_mirror)

CAMS = ("base_left_rgb", "base_right_rgb", "wrist_rgb")
PAIR = ("base_left_rgb", "base_right_rgb")


def small_policy():
    feats = {f"observation.images.{c}": PolicyFeature(FeatureType.VISUAL, (3, 64, 96)) for c in CAMS}
    feats["observation.state"] = PolicyFeature(FeatureType.STATE, (6,))
    cfg = DiffusionConfig(input_features=feats,
                          output_features={"action": PolicyFeature(FeatureType.ACTION, (6,))},
                          n_obs_steps=2, horizon=16, n_action_steps=8, crop_shape=None,
                          pretrained_backbone_weights=None, use_group_norm=True, down_dims=(32, 64),
                          device="cpu")
    torch.manual_seed(0)
    return DiffusionPolicy(cfg).eval()


def features(policy, x):
    return [enc(x) for enc in policy.diffusion.rgb_encoder]


def test_tied_right_is_left_on_flipped_image():
    policy = small_policy()
    n = sum(p.numel() for p in policy.parameters())
    use_mirror(policy, PAIR)
    enc = policy.diffusion.rgb_encoder
    assert isinstance(enc[1], Mirrored) and enc[1].inner is enc[0]
    per_encoder = sum(p.numel() for p in enc[2].parameters())
    assert sum(p.numel() for p in policy.parameters()) == n - per_encoder
    x = torch.rand(4, 3, 64, 96)
    with torch.no_grad():
        assert torch.allclose(enc[1](x), enc[0](torch.flip(x, dims=[-1])))
        assert not torch.allclose(enc[1](x), enc[0](x))


def test_gradient_of_both_cameras_reaches_shared_weights():
    policy = small_policy().train()
    use_mirror(policy, PAIR)
    enc = policy.diffusion.rgb_encoder
    w = next(enc[0].parameters())
    enc[1](torch.rand(2, 3, 64, 96)).sum().backward()
    assert w.grad is not None and w.grad.abs().sum() > 0


def test_saved_model_is_plain_and_reload_reproduces(tmp_path):
    policy = small_policy()
    use_mirror(policy, PAIR)
    x = torch.rand(2, 3, 64, 96)
    with torch.no_grad():
        before = features(policy, x)
    untied_copy(policy).save_pretrained(tmp_path)
    (tmp_path / "train_config.yaml").write_text("mirror_cameras: [base_left_rgb, base_right_rgb]\n")
    assert not any(isinstance(e, Mirrored) for e in policy.diffusion.rgb_encoder[:1])
    loaded = DiffusionPolicy.from_pretrained(str(tmp_path)).eval()
    assert not any(isinstance(e, Mirrored) for e in loaded.diffusion.rgb_encoder)
    assert checkpoint_mirror(str(tmp_path)) == list(PAIR)
    use_mirror(loaded, checkpoint_mirror(str(tmp_path)), tie=False)
    with torch.no_grad():
        after = features(loaded, x)
    for a, b in zip(before, after):
        assert torch.allclose(a, b, atol=1e-6)


def test_rejects_unknown_camera():
    with pytest.raises(ValueError):
        use_mirror(small_policy(), ("base_left_rgb", "base_rgb"))


def two_cam_policy(cams=("base_right_rgb", "wrist_rgb")):
    feats = {f"observation.images.{c}": PolicyFeature(FeatureType.VISUAL, (3, 64, 96)) for c in cams}
    feats["observation.state"] = PolicyFeature(FeatureType.STATE, (6,))
    cfg = DiffusionConfig(input_features=feats,
                          output_features={"action": PolicyFeature(FeatureType.ACTION, (6,))},
                          n_obs_steps=2, horizon=16, n_action_steps=8, crop_shape=None,
                          pretrained_backbone_weights=None, use_group_norm=True, down_dims=(32, 64),
                          device="cpu")
    torch.manual_seed(1)
    return DiffusionPolicy(cfg).eval()


def test_init_encoders_and_flip_match_mirrored_source(tmp_path):
    """A2R desde C20-M: base_right con el encoder izquierdo de origen y la imagen volteada da las mismas
    features que la cámara derecha del modelo en espejo; tras guardar y cargar, igual."""
    from splatsim.policies.mirror_encoder import checkpoint_flip, flip_cameras, init_encoders
    src = small_policy()
    use_mirror(src, PAIR)
    untied_copy(src).save_pretrained(tmp_path / "src")
    dst = two_cam_policy()
    lines = init_encoders(dst, str(tmp_path / "src"), ["base_right_rgb=base_left_rgb", "wrist_rgb"])
    assert len(lines) == 2
    flip_cameras(dst, ["base_right_rgb"])
    x = torch.rand(2, 3, 64, 96)
    with torch.no_grad():
        assert torch.allclose(dst.diffusion.rgb_encoder[0](x), src.diffusion.rgb_encoder[1](x), atol=1e-6)
        assert torch.allclose(dst.diffusion.rgb_encoder[1](x), src.diffusion.rgb_encoder[2](x), atol=1e-6)
    untied_copy(dst).save_pretrained(tmp_path / "dst")
    (tmp_path / "dst" / "train_config.yaml").write_text("flip_cameras: [base_right_rgb]\n")
    loaded = DiffusionPolicy.from_pretrained(tmp_path / "dst").eval()
    flip_cameras(loaded, checkpoint_flip(str(tmp_path / "dst")))
    with torch.no_grad():
        assert torch.allclose(loaded.diffusion.rgb_encoder[0](x), dst.diffusion.rgb_encoder[0](x), atol=1e-6)


def test_init_encoders_rejects_unknown_camera(tmp_path):
    from splatsim.policies.mirror_encoder import init_encoders
    small_policy().save_pretrained(tmp_path / "src")
    with pytest.raises(ValueError):
        init_encoders(two_cam_policy(), str(tmp_path / "src"), ["base_right_rgb=base_rgb"])
