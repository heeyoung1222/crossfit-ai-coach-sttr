from __future__ import annotations

import torch
from torch import nn


class TemporalTransformerBaseline(nn.Module):
    """Small multi-task temporal transformer baseline.

    This model is intentionally simpler than the final ST-TR model. It verifies
    that preprocessed coordinates, angle features, labels, and training code are
    connected correctly before implementing spatial-temporal attention blocks.
    """

    def __init__(
        self,
        num_joints: int = 26,
        coord_dim: int = 3,
        angle_dim: int = 10,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
        max_frames: int = 128,
        num_exercise_classes: int = 9,
        num_phase_classes: int = 3,
        num_error_classes: int = 21,
    ) -> None:
        super().__init__()
        input_dim = num_joints * coord_dim + angle_dim
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, max_frames, hidden_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(hidden_dim)
        self.exercise_head = nn.Linear(hidden_dim, num_exercise_classes)
        self.phase_head = nn.Linear(hidden_dim, num_phase_classes)
        self.error_head = nn.Linear(hidden_dim, num_error_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor, angles: torch.Tensor) -> dict[str, torch.Tensor]:
        # x: [B, T, J, 3], angles: [B, T, A]
        batch_size, frames, joints, coord_dim = x.shape
        coords = x.reshape(batch_size, frames, joints * coord_dim)
        features = torch.cat([coords, angles], dim=-1)
        tokens = self.input_proj(features)
        if frames > self.pos_embed.shape[1]:
            raise ValueError(f"frames={frames} exceeds max_frames={self.pos_embed.shape[1]}")
        tokens = tokens + self.pos_embed[:, :frames]
        encoded = self.encoder(tokens)
        pooled = self.norm(encoded.mean(dim=1))
        return {
            "exercise": self.exercise_head(pooled),
            "phase": self.phase_head(pooled),
            "error": self.error_head(pooled),
        }


class STTRBlock(nn.Module):
    """Spatial-temporal transformer block for skeleton sequences."""

    def __init__(
        self,
        hidden_dim: int = 128,
        num_heads: int = 4,
        ffn_dim: int | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        ffn_dim = ffn_dim or hidden_dim * 4

        self.spatial_norm = nn.LayerNorm(hidden_dim)
        self.spatial_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.spatial_drop = nn.Dropout(dropout)

        self.temporal_norm = nn.LayerNorm(hidden_dim)
        self.temporal_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.temporal_drop = nn.Dropout(dropout)

        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, tokens: torch.Tensor, return_attention: bool = False):
        # tokens: [B, T, J, C]
        batch_size, frames, joints, hidden_dim = tokens.shape

        spatial_input = self.spatial_norm(tokens).reshape(batch_size * frames, joints, hidden_dim)
        spatial_out, spatial_weights = self.spatial_attn(
            spatial_input,
            spatial_input,
            spatial_input,
            need_weights=return_attention,
            average_attn_weights=False,
        )
        spatial_out = spatial_out.reshape(batch_size, frames, joints, hidden_dim)
        tokens = tokens + self.spatial_drop(spatial_out)

        temporal_input = (
            self.temporal_norm(tokens)
            .permute(0, 2, 1, 3)
            .reshape(batch_size * joints, frames, hidden_dim)
        )
        temporal_out, temporal_weights = self.temporal_attn(
            temporal_input,
            temporal_input,
            temporal_input,
            need_weights=return_attention,
            average_attn_weights=False,
        )
        temporal_out = temporal_out.reshape(batch_size, joints, frames, hidden_dim).permute(0, 2, 1, 3)
        tokens = tokens + self.temporal_drop(temporal_out)

        tokens = tokens + self.ffn(self.ffn_norm(tokens))
        if return_attention:
            return tokens, {
                "spatial": spatial_weights,
                "temporal": temporal_weights,
                "batch_size": batch_size,
                "frames": frames,
                "joints": joints,
            }
        return tokens


class STTRMultiTaskModel(nn.Module):
    """Spatial-Temporal Transformer multi-task model.

    Input:
        x: [B, T, J, 3]
        angles: [B, T, A]

    Output:
        exercise: [B, 9]
        phase: [B, 3]
        error: [B, N]
    """

    def __init__(
        self,
        num_joints: int = 26,
        coord_dim: int = 3,
        angle_dim: int = 10,
        hidden_dim: int = 128,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.1,
        max_frames: int = 128,
        num_exercise_classes: int = 9,
        num_phase_classes: int = 3,
        num_error_classes: int = 21,
    ) -> None:
        super().__init__()
        self.num_joints = num_joints
        self.coord_dim = coord_dim
        self.angle_dim = angle_dim
        self.hidden_dim = hidden_dim
        self.max_frames = max_frames

        self.joint_projection = nn.Sequential(
            nn.Linear(coord_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.angle_projection = nn.Sequential(
            nn.Linear(angle_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.joint_pos_embed = nn.Parameter(torch.zeros(1, 1, num_joints, hidden_dim))
        self.frame_pos_embed = nn.Parameter(torch.zeros(1, max_frames, 1, hidden_dim))

        self.blocks = nn.ModuleList(
            [
                STTRBlock(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    ffn_dim=hidden_dim * 4,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.exercise_head = nn.Linear(hidden_dim, num_exercise_classes)
        self.phase_head = nn.Linear(hidden_dim, num_phase_classes)
        self.error_head = nn.Linear(hidden_dim, num_error_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.joint_pos_embed, std=0.02)
        nn.init.trunc_normal_(self.frame_pos_embed, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        x: torch.Tensor,
        angles: torch.Tensor,
        return_attention: bool = False,
    ) -> dict[str, torch.Tensor]:
        batch_size, frames, joints, coord_dim = x.shape
        if joints != self.num_joints:
            raise ValueError(f"Expected {self.num_joints} joints, got {joints}")
        if coord_dim != self.coord_dim:
            raise ValueError(f"Expected coord_dim={self.coord_dim}, got {coord_dim}")
        if frames > self.max_frames:
            raise ValueError(f"frames={frames} exceeds max_frames={self.max_frames}")
        if angles.shape[-1] != self.angle_dim:
            raise ValueError(f"Expected angle_dim={self.angle_dim}, got {angles.shape[-1]}")

        tokens = self.joint_projection(x)
        angle_tokens = self.angle_projection(angles).unsqueeze(2)
        tokens = tokens + angle_tokens
        tokens = tokens + self.joint_pos_embed[:, :, :joints] + self.frame_pos_embed[:, :frames]

        attention_maps = []
        for block in self.blocks:
            if return_attention:
                tokens, block_attention = block(tokens, return_attention=True)
                attention_maps.append(block_attention)
            else:
                tokens = block(tokens)

        pooled = self.final_norm(tokens.mean(dim=(1, 2)))
        outputs = {
            "exercise": self.exercise_head(pooled),
            "phase": self.phase_head(pooled),
            "error": self.error_head(pooled),
        }
        if return_attention:
            outputs["attention"] = attention_maps
        return outputs


class STTRHierarchicalMultiTaskModel(nn.Module):
    """ST-TR model with an additional normal/error binary head.

    The binary head regularizes the difficult 21-class error type task by first
    learning the broader normal-vs-error distinction.
    """

    def __init__(
        self,
        num_joints: int = 26,
        coord_dim: int = 3,
        angle_dim: int = 10,
        hidden_dim: int = 160,
        num_layers: int = 4,
        num_heads: int = 4,
        dropout: float = 0.3,
        max_frames: int = 128,
        num_exercise_classes: int = 9,
        num_phase_classes: int = 3,
        num_error_classes: int = 21,
    ) -> None:
        super().__init__()
        self.num_joints = num_joints
        self.coord_dim = coord_dim
        self.angle_dim = angle_dim
        self.hidden_dim = hidden_dim
        self.max_frames = max_frames

        self.joint_projection = nn.Sequential(
            nn.Linear(coord_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.angle_projection = nn.Sequential(
            nn.Linear(angle_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.joint_pos_embed = nn.Parameter(torch.zeros(1, 1, num_joints, hidden_dim))
        self.frame_pos_embed = nn.Parameter(torch.zeros(1, max_frames, 1, hidden_dim))
        self.blocks = nn.ModuleList(
            [
                STTRBlock(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    ffn_dim=hidden_dim * 4,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.shared_dropout = nn.Dropout(dropout)
        self.exercise_head = nn.Linear(hidden_dim, num_exercise_classes)
        self.phase_head = nn.Linear(hidden_dim, num_phase_classes)
        self.error_binary_head = nn.Linear(hidden_dim, 2)
        self.error_head = nn.Linear(hidden_dim, num_error_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.joint_pos_embed, std=0.02)
        nn.init.trunc_normal_(self.frame_pos_embed, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        x: torch.Tensor,
        angles: torch.Tensor,
        return_attention: bool = False,
    ) -> dict[str, torch.Tensor]:
        batch_size, frames, joints, coord_dim = x.shape
        if joints != self.num_joints:
            raise ValueError(f"Expected {self.num_joints} joints, got {joints}")
        if coord_dim != self.coord_dim:
            raise ValueError(f"Expected coord_dim={self.coord_dim}, got {coord_dim}")
        if frames > self.max_frames:
            raise ValueError(f"frames={frames} exceeds max_frames={self.max_frames}")
        if angles.shape[-1] != self.angle_dim:
            raise ValueError(f"Expected angle_dim={self.angle_dim}, got {angles.shape[-1]}")

        tokens = self.joint_projection(x)
        angle_tokens = self.angle_projection(angles).unsqueeze(2)
        tokens = tokens + angle_tokens
        tokens = tokens + self.joint_pos_embed[:, :, :joints] + self.frame_pos_embed[:, :frames]

        attention_maps = []
        for block in self.blocks:
            if return_attention:
                tokens, block_attention = block(tokens, return_attention=True)
                attention_maps.append(block_attention)
            else:
                tokens = block(tokens)

        pooled = self.shared_dropout(self.final_norm(tokens.mean(dim=(1, 2))))
        outputs = {
            "exercise": self.exercise_head(pooled),
            "phase": self.phase_head(pooled),
            "error_binary": self.error_binary_head(pooled),
            "error": self.error_head(pooled),
        }
        if return_attention:
            outputs["attention"] = attention_maps
        return outputs


class STTRExerciseConditionedMultiTaskModel(nn.Module):
    """ST-TR model with motion features and exercise-conditioned error heads.

    The model keeps the shared ST-TR encoder, then predicts exercise, phase,
    normal/error, and error type. Error type is estimated with both a global
    head and per-exercise heads, so the difficult 21-class task can use the
    predicted exercise context.
    """

    def __init__(
        self,
        num_joints: int = 26,
        coord_dim: int = 3,
        angle_dim: int = 10,
        hidden_dim: int = 160,
        num_layers: int = 4,
        num_heads: int = 4,
        dropout: float = 0.33,
        max_frames: int = 128,
        num_exercise_classes: int = 9,
        num_phase_classes: int = 3,
        num_error_classes: int = 21,
        exercise_error_mask: list[list[bool]] | None = None,
        conditioned_error_weight: float = 0.7,
    ) -> None:
        super().__init__()
        self.num_joints = num_joints
        self.coord_dim = coord_dim
        self.angle_dim = angle_dim
        self.hidden_dim = hidden_dim
        self.max_frames = max_frames
        self.num_exercise_classes = num_exercise_classes
        self.num_error_classes = num_error_classes
        self.conditioned_error_weight = conditioned_error_weight

        self.joint_projection = nn.Sequential(
            nn.Linear(coord_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.motion_projection = nn.Sequential(
            nn.Linear(coord_dim + 1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.angle_projection = nn.Sequential(
            nn.Linear(angle_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.joint_pos_embed = nn.Parameter(torch.zeros(1, 1, num_joints, hidden_dim))
        self.frame_pos_embed = nn.Parameter(torch.zeros(1, max_frames, 1, hidden_dim))
        self.blocks = nn.ModuleList(
            [
                STTRBlock(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    ffn_dim=hidden_dim * 4,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.shared_dropout = nn.Dropout(dropout)
        self.exercise_head = nn.Linear(hidden_dim, num_exercise_classes)
        self.phase_head = nn.Linear(hidden_dim, num_phase_classes)
        self.error_binary_head = nn.Linear(hidden_dim, 2)
        self.error_global_head = nn.Linear(hidden_dim, num_error_classes)
        self.error_by_exercise_heads = nn.ModuleList(
            [nn.Linear(hidden_dim, num_error_classes) for _ in range(num_exercise_classes)]
        )

        if exercise_error_mask is None:
            mask = torch.ones(num_exercise_classes, num_error_classes, dtype=torch.bool)
        else:
            mask = torch.tensor(exercise_error_mask, dtype=torch.bool)
            if mask.shape != (num_exercise_classes, num_error_classes):
                raise ValueError(
                    "exercise_error_mask must have shape "
                    f"({num_exercise_classes}, {num_error_classes}), got {tuple(mask.shape)}"
                )
        self.register_buffer("exercise_error_mask", mask, persistent=False)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.joint_pos_embed, std=0.02)
        nn.init.trunc_normal_(self.frame_pos_embed, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _motion_features(self, x: torch.Tensor) -> torch.Tensor:
        velocity = torch.zeros_like(x)
        velocity[:, 1:] = x[:, 1:] - x[:, :-1]
        speed = torch.linalg.norm(velocity, dim=-1, keepdim=True)
        return torch.cat([velocity, speed], dim=-1)

    def _masked_error_by_exercise(self, logits: torch.Tensor) -> torch.Tensor:
        mask = self.exercise_error_mask.to(logits.device).unsqueeze(0)
        return logits.masked_fill(~mask, -1e4)

    def forward(
        self,
        x: torch.Tensor,
        angles: torch.Tensor,
        return_attention: bool = False,
    ) -> dict[str, torch.Tensor]:
        batch_size, frames, joints, coord_dim = x.shape
        if joints != self.num_joints:
            raise ValueError(f"Expected {self.num_joints} joints, got {joints}")
        if coord_dim != self.coord_dim:
            raise ValueError(f"Expected coord_dim={self.coord_dim}, got {coord_dim}")
        if frames > self.max_frames:
            raise ValueError(f"frames={frames} exceeds max_frames={self.max_frames}")
        if angles.shape[-1] != self.angle_dim:
            raise ValueError(f"Expected angle_dim={self.angle_dim}, got {angles.shape[-1]}")

        tokens = self.joint_projection(x)
        tokens = tokens + self.motion_projection(self._motion_features(x))
        tokens = tokens + self.angle_projection(angles).unsqueeze(2)
        tokens = tokens + self.joint_pos_embed[:, :, :joints] + self.frame_pos_embed[:, :frames]

        attention_maps = []
        for block in self.blocks:
            if return_attention:
                tokens, block_attention = block(tokens, return_attention=True)
                attention_maps.append(block_attention)
            else:
                tokens = block(tokens)

        pooled = self.shared_dropout(self.final_norm(tokens.mean(dim=(1, 2))))
        exercise_logits = self.exercise_head(pooled)
        error_global = self.error_global_head(pooled)
        error_by_exercise = torch.stack(
            [head(pooled) for head in self.error_by_exercise_heads],
            dim=1,
        )
        error_by_exercise = self._masked_error_by_exercise(error_by_exercise)
        exercise_prob = torch.softmax(exercise_logits, dim=1)
        conditioned_error = torch.einsum("be,bec->bc", exercise_prob, error_by_exercise)
        error_logits = (
            (1.0 - self.conditioned_error_weight) * error_global
            + self.conditioned_error_weight * conditioned_error
        )

        outputs = {
            "exercise": exercise_logits,
            "phase": self.phase_head(pooled),
            "error_binary": self.error_binary_head(pooled),
            "error_global": error_global,
            "error_by_exercise": error_by_exercise,
            "error": error_logits,
        }
        if return_attention:
            outputs["attention"] = attention_maps
        return outputs


class STTRGroupAuxMultiTaskModel(STTRHierarchicalMultiTaskModel):
    """ST-TR model with an auxiliary error-group head.

    This keeps the stable trainer-grade structure and adds a broad body-region
    error group task. The model still predicts the original 21 error classes,
    but the auxiliary task encourages features that separate hip, arm, elbow,
    shoulder, foot, and normal patterns.
    """

    def __init__(
        self,
        num_joints: int = 26,
        coord_dim: int = 3,
        angle_dim: int = 10,
        hidden_dim: int = 160,
        num_layers: int = 4,
        num_heads: int = 4,
        dropout: float = 0.3,
        max_frames: int = 128,
        num_exercise_classes: int = 9,
        num_phase_classes: int = 3,
        num_error_classes: int = 21,
        num_error_groups: int = 8,
    ) -> None:
        super().__init__(
            num_joints=num_joints,
            coord_dim=coord_dim,
            angle_dim=angle_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
            max_frames=max_frames,
            num_exercise_classes=num_exercise_classes,
            num_phase_classes=num_phase_classes,
            num_error_classes=num_error_classes,
        )
        self.num_error_groups = num_error_groups
        self.error_group_head = nn.Linear(hidden_dim, num_error_groups)
        nn.init.trunc_normal_(self.error_group_head.weight, std=0.02)
        nn.init.zeros_(self.error_group_head.bias)

    def forward(
        self,
        x: torch.Tensor,
        angles: torch.Tensor,
        return_attention: bool = False,
    ) -> dict[str, torch.Tensor]:
        batch_size, frames, joints, coord_dim = x.shape
        if joints != self.num_joints:
            raise ValueError(f"Expected {self.num_joints} joints, got {joints}")
        if coord_dim != self.coord_dim:
            raise ValueError(f"Expected coord_dim={self.coord_dim}, got {coord_dim}")
        if frames > self.max_frames:
            raise ValueError(f"frames={frames} exceeds max_frames={self.max_frames}")
        if angles.shape[-1] != self.angle_dim:
            raise ValueError(f"Expected angle_dim={self.angle_dim}, got {angles.shape[-1]}")

        tokens = self.joint_projection(x)
        angle_tokens = self.angle_projection(angles).unsqueeze(2)
        tokens = tokens + angle_tokens
        tokens = tokens + self.joint_pos_embed[:, :, :joints] + self.frame_pos_embed[:, :frames]

        attention_maps = []
        for block in self.blocks:
            if return_attention:
                tokens, block_attention = block(tokens, return_attention=True)
                attention_maps.append(block_attention)
            else:
                tokens = block(tokens)

        pooled = self.shared_dropout(self.final_norm(tokens.mean(dim=(1, 2))))
        outputs = {
            "exercise": self.exercise_head(pooled),
            "phase": self.phase_head(pooled),
            "error_binary": self.error_binary_head(pooled),
            "error_group": self.error_group_head(pooled),
            "error": self.error_head(pooled),
        }
        if return_attention:
            outputs["attention"] = attention_maps
        return outputs
