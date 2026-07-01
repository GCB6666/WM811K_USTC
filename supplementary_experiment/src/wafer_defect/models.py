"""Model factory for wafer-map classifiers."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import re
from typing import Any

import torch
import torch.nn.functional as F
import torch.nn as nn
from torchvision import models


_TORCHVISION_SWINS = {
    "swin_t": (models.swin_t, models.Swin_T_Weights),
    "swin_s": (models.swin_s, models.Swin_S_Weights),
    "swin_b": (models.swin_b, models.Swin_B_Weights),
    "swin_v2_t": (models.swin_v2_t, models.Swin_V2_T_Weights),
    "swin_v2_s": (models.swin_v2_s, models.Swin_V2_S_Weights),
    "swin_v2_b": (models.swin_v2_b, models.Swin_V2_B_Weights),
}

_CLASSIFIER_PREFIXES = ("head", "fc", "classifier", "last_linear")
_ROOT = Path(__file__).resolve().parents[2]
_OFFICIAL_SWINV2_SPECS = {
    "official_swinv2_huge": {
        "embed_dim": 352,
        "depths": [2, 2, 18, 2],
        "num_heads": [11, 22, 44, 88],
        "window_size": 14,
    },
    "official_swinv2_giant": {
        "embed_dim": 512,
        "depths": [2, 2, 42, 2],
        "num_heads": [16, 32, 64, 128],
        "window_size": 14,
    },
}


class ConvBnAct(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, drop: float = 0.0) -> None:
        super().__init__()
        hidden = max(16, channels // 4)
        self.conv1 = ConvBnAct(channels, channels)
        self.conv2 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.conv1(x)
        x = self.conv2(x)
        x = x * self.se(x)
        x = self.drop(x)
        return self.act(x + residual)


class WaferCNN(nn.Module):
    """A compact CNN with a different inductive bias from ImageNet backbones."""

    def __init__(
        self,
        num_classes: int,
        in_chans: int = 3,
        width: int = 64,
        dropout: float = 0.35,
        block_drop: float = 0.02,
    ) -> None:
        super().__init__()
        channels = [width, width * 2, width * 4, width * 6]
        self.stem = nn.Sequential(
            ConvBnAct(in_chans, channels[0]),
            ConvBnAct(channels[0], channels[0]),
        )
        self.stage1 = self._make_stage(channels[0], channels[0], blocks=2, stride=1, block_drop=block_drop)
        self.stage2 = self._make_stage(channels[0], channels[1], blocks=2, stride=2, block_drop=block_drop)
        self.stage3 = self._make_stage(channels[1], channels[2], blocks=3, stride=2, block_drop=block_drop)
        self.stage4 = self._make_stage(channels[2], channels[3], blocks=2, stride=2, block_drop=block_drop)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.LayerNorm(channels[3]),
            nn.Dropout(dropout),
            nn.Linear(channels[3], num_classes),
        )

    def _make_stage(
        self,
        in_channels: int,
        out_channels: int,
        blocks: int,
        stride: int,
        block_drop: float,
    ) -> nn.Sequential:
        layers: list[nn.Module] = []
        if in_channels != out_channels or stride != 1:
            layers.append(ConvBnAct(in_channels, out_channels, stride=stride))
        layers.extend(ResidualBlock(out_channels, drop=block_drop) for _ in range(blocks))
        return nn.Sequential(*layers)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.classifier[1](x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.forward_features(x)
        return self.classifier[2:](x)


class FeatureOnlyModel(nn.Module):
    """Wrap a classifier-style backbone and always return a flat feature vector."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self.model, "forward_features"):
            features = self.model.forward_features(x)
            if hasattr(self.model, "forward_head"):
                try:
                    features = self.model.forward_head(features, pre_logits=True)
                except TypeError:
                    pass
        else:
            features = self.model(x)
        return flatten_feature_tensor(features)


def flatten_feature_tensor(features) -> torch.Tensor:
    if isinstance(features, dict):
        for key in ("pre_logits", "features", "x"):
            if key in features:
                features = features[key]
                break
        else:
            features = next(reversed(features.values()))
    if isinstance(features, (list, tuple)):
        features = features[-1]
    if features.ndim == 4:
        if features.shape[-1] >= features.shape[1]:
            features = features.mean(dim=(1, 2))
        else:
            features = features.mean(dim=(-2, -1))
    elif features.ndim == 3:
        features = features.mean(dim=1)
    return torch.flatten(features, 1)


def is_classifier_parameter(name: str) -> bool:
    return any(name == prefix or name.startswith(f"{prefix}.") for prefix in _CLASSIFIER_PREFIXES)


def set_module_trainable(module: nn.Module, trainable: bool = True) -> None:
    for param in module.parameters():
        param.requires_grad = trainable


def freeze_model_backbone(model: nn.Module) -> None:
    trainable = 0
    for name, param in model.named_parameters():
        param.requires_grad = is_classifier_parameter(name)
        trainable += int(param.requires_grad)
    if trainable == 0:
        raise ValueError("freeze_backbone=True found no classifier parameters to train.")


def freeze_all_parameters(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad = False


def trainable_parameter_summary(model: nn.Module) -> dict[str, int | float]:
    total = sum(param.numel() for param in model.parameters())
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    return {
        "total": int(total),
        "trainable": int(trainable),
        "frozen": int(total - trainable),
        "trainable_pct": float(trainable / max(1, total) * 100.0),
    }


def _iter_indexed_children(model: nn.Module, attr_name: str) -> list[tuple[str, nn.Module]]:
    module = getattr(model, attr_name, None)
    if not isinstance(module, (nn.ModuleList, nn.Sequential)):
        return []
    return [(f"{attr_name}.{index}", child) for index, child in enumerate(module)]


def _unfreeze_last_children(model: nn.Module, attr_name: str, count: int) -> list[str]:
    if count <= 0:
        return []
    children = _iter_indexed_children(model, attr_name)
    selected = children[-int(count) :]
    for _, child in selected:
        set_module_trainable(child, True)
    return [name for name, _ in selected]


def _unfreeze_child_indices(model: nn.Module, attr_name: str, indices: list[int]) -> list[str]:
    children = _iter_indexed_children(model, attr_name)
    if not children:
        return []
    selected: list[str] = []
    for raw_index in indices:
        index = raw_index if raw_index >= 0 else len(children) + raw_index
        if 0 <= index < len(children):
            name, child = children[index]
            set_module_trainable(child, True)
            selected.append(name)
    return selected


def _unfreeze_by_patterns(model: nn.Module, patterns: list[str]) -> list[str]:
    if not patterns:
        return []
    compiled = [re.compile(pattern) for pattern in patterns]
    matched: set[str] = set()
    for name, param in model.named_parameters():
        if any(pattern.search(name) for pattern in compiled):
            param.requires_grad = True
            matched.add(name.rsplit(".", 1)[0] if "." in name else name)
    return sorted(matched)


def _unfreeze_norms(model: nn.Module) -> list[str]:
    norm_types = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.GroupNorm, nn.LayerNorm)
    selected = []
    for name, module in model.named_modules():
        if isinstance(module, norm_types):
            set_module_trainable(module, True)
            selected.append(name)
    return selected


def apply_partial_unfreeze(model: nn.Module, policy: dict[str, Any] | None) -> dict[str, Any]:
    """Unfreeze a controlled subset after a head-only freeze."""

    if not policy:
        return {}

    freeze_model_backbone(model)
    selected: dict[str, Any] = {}
    if bool(policy.get("train_classifier", True)):
        selected["classifier"] = True

    last_blocks = int(policy.get("last_blocks", 0) or 0)
    blocks = _unfreeze_last_children(model, "blocks", last_blocks)
    if blocks:
        selected["last_blocks"] = blocks

    last_layers = int(policy.get("last_layers", 0) or 0)
    layers = _unfreeze_last_children(model, "layers", last_layers)
    if layers:
        selected["last_layers"] = layers

    for attr_name in ("stages", "layers", "blocks"):
        key = f"{attr_name}_indices"
        indices = [int(index) for index in policy.get(key, [])]
        indexed = _unfreeze_child_indices(model, attr_name, indices)
        if indexed:
            selected[key] = indexed

    patterns = [str(pattern) for pattern in policy.get("patterns", [])]
    matched = _unfreeze_by_patterns(model, patterns)
    if matched:
        selected["patterns"] = matched[:50]
        selected["patterns_match_count"] = len(matched)

    if bool(policy.get("train_norm", False)):
        norms = _unfreeze_norms(model)
        selected["norms"] = norms[:50]
        selected["norm_count"] = len(norms)

    summary = trainable_parameter_summary(model)
    selected["summary"] = summary
    if summary["trainable"] <= 0:
        raise ValueError("partial_unfreeze produced no trainable parameters.")
    print(f"Partial unfreeze policy: {selected}")
    return selected


def enable_gradient_checkpointing(model: nn.Module) -> None:
    if hasattr(model, "set_grad_checkpointing"):
        model.set_grad_checkpointing(True)
    elif hasattr(model, "set_grad_checkpointing_enable"):
        model.set_grad_checkpointing_enable(True)


def _load_external_swinv2_class():
    source = _ROOT / "external" / "Swin-Transformer" / "models" / "swin_transformer_v2.py"
    if not source.exists():
        raise FileNotFoundError(
            "Official SwinV2 source not found. Clone microsoft/Swin-Transformer into "
            f"{source.parents[1]} before using official_swinv2_huge/giant."
        )
    spec = importlib.util.spec_from_file_location("official_swin_transformer_v2", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import official SwinV2 implementation from {source}.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SwinTransformerV2


def _resolve_official_checkpoint(checkpoint: str | dict[str, str]) -> Path:
    if isinstance(checkpoint, dict):
        if "path" in checkpoint:
            checkpoint = checkpoint["path"]
        else:
            try:
                from huggingface_hub import hf_hub_download
            except ImportError as exc:
                raise ImportError("Install huggingface_hub to download official SwinV2 checkpoints.") from exc
            repo_id = checkpoint.get("hf_repo_id", "zdaxie/SimMIM")
            filename = checkpoint["filename"]
            return Path(hf_hub_download(repo_id=repo_id, filename=filename))
    path = Path(str(checkpoint))
    return path if path.is_absolute() else _ROOT / path


def _prepare_official_state_dict(state_dict: dict[str, torch.Tensor], model: nn.Module) -> dict[str, torch.Tensor]:
    state_dict = dict(state_dict)
    for key in list(state_dict):
        if any(pattern in key for pattern in ("relative_position_index", "relative_coords_table", "attn_mask")):
            del state_dict[key]

    current = model.state_dict()
    for key in [key for key in state_dict if "relative_position_bias_table" in key and key in current]:
        pretrained = state_dict[key]
        target = current[key]
        if pretrained.shape == target.shape:
            continue
        if pretrained.ndim != 2 or target.ndim != 2 or pretrained.shape[1] != target.shape[1]:
            del state_dict[key]
            continue
        src = int(pretrained.shape[0] ** 0.5)
        dst = int(target.shape[0] ** 0.5)
        if src * src != pretrained.shape[0] or dst * dst != target.shape[0]:
            del state_dict[key]
            continue
        resized = F.interpolate(
            pretrained.permute(1, 0).view(1, pretrained.shape[1], src, src),
            size=(dst, dst),
            mode="bicubic",
            align_corners=False,
        )
        state_dict[key] = resized.view(pretrained.shape[1], target.shape[0]).permute(1, 0)

    for key in list(state_dict):
        if key in current and state_dict[key].shape != current[key].shape:
            del state_dict[key]
    return state_dict


def _load_official_checkpoint(model: nn.Module, checkpoint: str | dict[str, str]) -> None:
    path = _resolve_official_checkpoint(checkpoint)
    payload = torch.load(path, map_location="cpu")
    state_dict = payload.get("model", payload)
    state_dict = {key.removeprefix("module."): value for key, value in state_dict.items()}
    state_dict = _prepare_official_state_dict(state_dict, model)
    msg = model.load_state_dict(state_dict, strict=False)
    print(
        f"Loaded official SwinV2 checkpoint {path} "
        f"(missing={len(msg.missing_keys)}, unexpected={len(msg.unexpected_keys)})."
    )


def _create_official_swinv2(
    name: str,
    num_classes: int,
    pretrained: bool,
    freeze_backbone: bool,
    grad_checkpointing: bool,
    checkpoint: str | dict[str, str] | None = None,
    partial_unfreeze: dict[str, Any] | None = None,
    img_size: int = 224,
    drop_path_rate: float = 0.0,
    **kwargs: Any,
) -> nn.Module:
    spec = dict(_OFFICIAL_SWINV2_SPECS[name])
    spec.update(kwargs)
    swin_v2_cls = _load_external_swinv2_class()
    model = swin_v2_cls(
        img_size=img_size,
        num_classes=num_classes,
        drop_path_rate=drop_path_rate,
        use_checkpoint=grad_checkpointing,
        pretrained_window_sizes=[0, 0, 0, 0],
        **spec,
    )
    if pretrained and checkpoint:
        _load_official_checkpoint(model, checkpoint)
    if partial_unfreeze:
        apply_partial_unfreeze(model, partial_unfreeze)
    elif freeze_backbone:
        freeze_model_backbone(model)
    return model


def create_model(
    name: str,
    num_classes: int,
    pretrained: bool = True,
    head_dropout: float = 0.2,
    freeze_backbone: bool = False,
    grad_checkpointing: bool = False,
    **kwargs: Any,
) -> nn.Module:
    """Create a classifier from torchvision, timm, or a project-local model."""

    name = name.strip()
    partial_unfreeze = kwargs.pop("partial_unfreeze", None)
    if name in _OFFICIAL_SWINV2_SPECS:
        checkpoint = kwargs.pop("checkpoint", None)
        img_size = int(kwargs.pop("img_size", kwargs.pop("image_size", 224)))
        drop_path_rate = float(kwargs.pop("drop_path_rate", 0.0))
        return _create_official_swinv2(
            name,
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
            grad_checkpointing=grad_checkpointing,
            checkpoint=checkpoint,
            partial_unfreeze=partial_unfreeze,
            img_size=img_size,
            drop_path_rate=drop_path_rate,
            **kwargs,
        )

    if name == "wafer_cnn":
        model = WaferCNN(num_classes=num_classes, dropout=head_dropout, **kwargs)
        if partial_unfreeze:
            apply_partial_unfreeze(model, partial_unfreeze)
        elif freeze_backbone:
            freeze_model_backbone(model)
        return model

    if name in _TORCHVISION_SWINS:
        fn, weights_enum = _TORCHVISION_SWINS[name]
        weights = weights_enum.DEFAULT if pretrained else None
        model = fn(weights=weights, **kwargs)
        in_features = model.head.in_features
        model.head = nn.Sequential(nn.Dropout(head_dropout), nn.Linear(in_features, num_classes))
        if partial_unfreeze:
            apply_partial_unfreeze(model, partial_unfreeze)
        elif freeze_backbone:
            freeze_model_backbone(model)
        return model

    try:
        import timm
    except ImportError as exc:
        available = ", ".join(sorted([*_TORCHVISION_SWINS, "wafer_cnn"]))
        raise ValueError(
            f"Unknown model '{name}'. Install timm for custom names, or use one of: {available}."
        ) from exc

    model = timm.create_model(name, pretrained=pretrained, num_classes=num_classes, **kwargs)
    if head_dropout and hasattr(model, "head_drop"):
        model.head_drop.p = head_dropout
    if grad_checkpointing:
        enable_gradient_checkpointing(model)
    if partial_unfreeze:
        apply_partial_unfreeze(model, partial_unfreeze)
    elif freeze_backbone:
        freeze_model_backbone(model)
    return model


def create_feature_model(
    name: str,
    pretrained: bool = True,
    freeze_backbone: bool = True,
    grad_checkpointing: bool = False,
    **kwargs: Any,
) -> nn.Module:
    """Create a backbone that returns flat embeddings instead of class logits."""

    name = name.strip()
    if name in _OFFICIAL_SWINV2_SPECS:
        checkpoint = kwargs.pop("checkpoint", None)
        img_size = int(kwargs.pop("img_size", kwargs.pop("image_size", 224)))
        drop_path_rate = float(kwargs.pop("drop_path_rate", 0.0))
        model = _create_official_swinv2(
            name,
            num_classes=0,
            pretrained=pretrained,
            freeze_backbone=False,
            grad_checkpointing=grad_checkpointing,
            checkpoint=checkpoint,
            img_size=img_size,
            drop_path_rate=drop_path_rate,
            **kwargs,
        )
    elif name == "wafer_cnn":
        model = WaferCNN(num_classes=1, **kwargs)
    else:
        try:
            import timm
        except ImportError as exc:
            raise ValueError(f"Feature extraction for '{name}' requires timm or an official model.") from exc
        model = timm.create_model(name, pretrained=pretrained, num_classes=0, **kwargs)

    if grad_checkpointing:
        enable_gradient_checkpointing(model)
    if freeze_backbone:
        freeze_all_parameters(model)
    return FeatureOnlyModel(model)
