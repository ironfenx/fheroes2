"""Single shared deep candidate policy for the unchanged 9768-value VT2 schema.

Legacy policies keep their own class/archives. Expensive context layers run once
per state, rather than once per candidate. No teacher or action-type prior.
"""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from candidate_policy import CandidateActorCriticPolicy
from vt2_observation import (GLOBAL_OFFSET, BOARD_OFFSET, RELATION_OFFSET,
                            SPELL_OFFSET, ACTION_OFFSET, OBS_DIM, MAX_ACTIONS)


# Set by build_large_model before constructing the policy.  SB3 rebuilds the policy during
# load() without passing arguments, so the flag has to live at module scope.
_ACTION_ATTENTION = False


def mlp(*widths):
    layers = []
    for a, b in zip(widths, widths[1:]):
        layers.extend((nn.Linear(a, b), nn.ReLU()))
    return nn.Sequential(*layers)


class LargeCandidateNetworks(nn.Module):
    latent_dim_pi, latent_dim_vf = MAX_ACTIONS, 64
    # Compatibility attributes only; this architecture has no expert routing.
    rank_enabled = attack_enabled = spell_enabled = hero_enabled = False

    def __init__(self, action_attention=False, width=1024):
        super().__init__()
        self.action_attention = action_attention
        self.unit_encoder = mlp(96, 256, 256)
        self.slot_embedding = nn.Parameter(torch.zeros(40, 256))
        self.relation_encoder = mlp(12, 64)
        self.spell_encoder = mlp(4, 64, 64)
        self.board_encoder = nn.Sequential(nn.Conv2d(8, 32, 3, padding=1), nn.ReLU(),
                                           nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
                                           nn.Flatten(), nn.Linear(64 * 99, 256), nn.ReLU())
        self.global_encoder = mlp(48, 128)
        # Four friendly/enemy pools, current unit, relations, spells, board, globals.
        # width 由 checkpoint 决定：1024 → 7.62M，2048 → 21.01M。
        # 两种结构都保留，因为 21M 那次实验只是「流程不对齐导致结论无效」，
        # 不等于「21M 结构无用」——那些 checkpoint 还在磁盘上。
        w = int(width)
        # 1024 保持原 7.62M 结构（已验证 0.510）；2048 是 21M 扩容版（结论无效但保留）
        self.context_net = mlp(1920, w, w, w, w)
        self.context_projection = nn.Linear(w, 256 if w == 1024 else w // 4)
        self.row_projection = nn.Linear(16 + 256 + 64 + 8 + 64, 256 if w == 1024 else w // 4)
        self.scorer = (nn.Sequential(nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                                     nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1))
                       if w == 1024 else
                       nn.Sequential(nn.ReLU(), nn.Linear(w // 4, w // 4), nn.ReLU(),
                                     nn.Linear(w // 4, w // 8), nn.ReLU(), nn.Linear(w // 8, 1)))
        self.critic = mlp(w, 256 if w == 1024 else w // 4, 64)
        # 动作间注意力：打分前让候选动作互相看一眼，才能表达「狼去牵制、给弓手争取时间」
        # 这类配套关系。逐动作独立打分永远看不到别的动作得了多少分。
        if action_attention:
            self.action_attn = nn.MultiheadAttention(256, 4, batch_first=True, dropout=0.0)
            # 标量门控：初始为 0 时注意力分支完全不起作用，模型与原版逐位等价。
            # 不用 LayerNorm——它即便在残差为零时也会重新缩放，续训起点会偏离 0.510。
            self.action_gate = nn.Parameter(torch.zeros(1))
            # 零初始化输出投影：起始时注意力分支贡献为 0，模型行为与原版逐位相同。
            # 否则随机注意力会立刻打乱已经训好的打分，从 0.510 的存档续训就失去意义。
            nn.init.zeros_(self.action_attn.out_proj.weight)
            nn.init.zeros_(self.action_attn.out_proj.bias)

    @staticmethod
    def pool(values, mask):
        mean = (values * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        maximum = values.masked_fill(~mask[..., None], -torch.inf).amax(1)
        maximum = torch.where(mask.any(1, keepdim=True), maximum, torch.zeros_like(maximum))
        return torch.cat((mean, maximum), dim=1)

    @staticmethod
    def gather(values, indices, present):
        selected = values.gather(1, indices[..., None].expand(-1, -1, values.shape[-1]))
        return selected * present[..., None]

    def features(self, obs):
        units = obs[:, :GLOBAL_OFFSET].reshape(-1, 40, 96)
        board = obs[:, BOARD_OFFSET:RELATION_OFFSET].reshape(-1, 8, 9, 11)
        relations = obs[:, RELATION_OFFSET:SPELL_OFFSET].reshape(-1, 40, 12)
        spells = obs[:, SPELL_OFFSET:ACTION_OFFSET].reshape(-1, 128, 4)
        actions = obs[:, ACTION_OFFSET:].reshape(-1, MAX_ACTIONS, 16)
        encoded_units = self.unit_encoder(units) + self.slot_embedding
        encoded_rel = self.relation_encoder(relations)
        encoded_spells = self.spell_encoder(spells)
        alive = (units[:, :, 0] > 0) & (units[:, :, 1] > 0)
        current = (encoded_units * units[:, :, 3:4]).sum(1)
        context = torch.cat((self.pool(encoded_units, alive & (units[:, :, 2] > 0)),
                             self.pool(encoded_units, alive & (units[:, :, 2] < 0)), current,
                             self.pool(encoded_rel, relations[:, :, 0] > 0),
                             self.pool(encoded_spells, spells.abs().sum(-1) > 0),
                             self.board_encoder(board),
                             self.global_encoder(obs[:, GLOBAL_OFFSET:BOARD_OFFSET])), dim=1)
        slots = (actions[:, :, 10] * 40).round().long() - 1
        target = self.gather(encoded_units, slots.clamp(0, 39), slots >= 0)
        relation = self.gather(encoded_rel, slots.clamp(0, 39), slots >= 0)
        cells = (actions[:, :, 8] * 99).round().long() - 1
        cells = torch.where(cells >= 0, cells, (actions[:, :, 7] * 99).round().long() - 1)
        local = self.gather(board.flatten(2).transpose(1, 2), cells.clamp(0, 98), cells >= 0)
        spell_ids = (actions[:, :, 11] * 128).round().long()
        spell = self.gather(encoded_spells, spell_ids.clamp(0, 127), actions[:, :, 4] > 0)
        return self.context_net(context), torch.cat((actions, target, relation, local, spell), dim=2)

    def route_mask(self, obs):
        return torch.ones(len(obs), dtype=torch.bool, device=obs.device)

    def forward(self, obs):
        context, rows = self.features(obs)
        present = obs[:, ACTION_OFFSET:].reshape(-1, MAX_ACTIONS, 16)[:, :, 0] > 0
        # Only evaluate actual candidates. Identity action_net preserves candidate permutation.
        batch, slot = present.nonzero(as_tuple=True)
        hidden = self.context_projection(context)[batch] + self.row_projection(rows[batch, slot])
        if self.action_attention:
            # 还原成 (B, MAX_ACTIONS, 256)，让同一局面内的候选动作互相注意；
            # 不存在的候选用 key_padding_mask 屏蔽，残差保留原始打分依据。
            padded = hidden.new_zeros((len(obs), MAX_ACTIONS, hidden.shape[-1]))
            padded[batch, slot] = hidden
            attended, _ = self.action_attn(padded, padded, padded,
                                           key_padding_mask=~present, need_weights=False)
            hidden = padded[batch, slot] + self.action_gate * attended[batch, slot]
        scores = self.scorer(hidden).squeeze(-1)
        logits = obs.new_zeros((len(obs), MAX_ACTIONS)).index_put((batch, slot), scores)
        return logits, self.critic(context)

    def forward_actor(self, obs):
        return self.forward(obs)[0]

    def forward_critic(self, obs):
        return self.forward(obs)[1]


_MODEL_WIDTH = 1024


class LargeCandidatePolicy(CandidateActorCriticPolicy):
    network_class = LargeCandidateNetworks

    def _build(self, lr_schedule):
        # Kaiming initialization avoids costly square QR decompositions on CPU.
        self.mlp_extractor = self.network_class(action_attention=_ACTION_ATTENTION, width=_MODEL_WIDTH)
        self.action_net = nn.Identity()
        self.value_net = nn.Linear(64, 1)
        for module in self.mlp_extractor.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)
        nn.init.normal_(self.mlp_extractor.scorer[-1].weight, std=0.01)
        nn.init.orthogonal_(self.value_net.weight, gain=1)
        nn.init.zeros_(self.value_net.bias)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)


def build_large_model(source=None, lr=1e-4, *, fresh=False, seed=42, action_attention=False, spatial=False):
    """*action_attention* adds cross-candidate attention; old archives still load without it."""
    global _ACTION_ATTENTION
    _ACTION_ATTENTION = action_attention
    """Explicit new-architecture choice; incompatible legacy sources never masquerade as inherited weights."""
    from gymnasium import spaces, Env
    from stable_baselines3.common.save_util import load_from_zip_file
    from train_ppo import BattleBatchMaskablePPO

    # New architectures are opt-in and self-identifying on resume. The entire
    # original construction/loading branch below stays unchanged.
    from spatial_candidate_policy import SpatialLargeCandidatePolicy, build_spatial_model
    if spatial:
        return build_spatial_model(source, lr, fresh=fresh, seed=seed, action_attention=action_attention)
    if source is not None:
        saved, _, _ = load_from_zip_file(Path(source), device="cpu")
        if saved["policy_class"] is SpatialLargeCandidatePolicy:
            return build_spatial_model(source, lr, fresh=fresh, seed=seed, action_attention=action_attention)

    class SpaceEnv(Env):
        observation_space = spaces.Box(-1, 1, (OBS_DIM,), np.float32)
        action_space = spaces.Discrete(MAX_ACTIONS)

    inherited = None
    if source is not None:
        source = Path(source)
        if not source.is_file():
            raise FileNotFoundError(source)
        data, params, _ = load_from_zip_file(source, device="cpu")
        # 从 context_net.0.weight 的形状推断宽度：(width, 1920)
        detected_width = 1024
        for k, v in params.get("policy", {}).items():
            if k.endswith("context_net.0.weight") and hasattr(v, "shape") and len(v.shape) == 2:
                detected_width = int(v.shape[0])
                break
        global _MODEL_WIDTH
        _MODEL_WIDTH = detected_width
        if detected_width != 1024:
            print("[模型] 检测到 %d 宽度 (%s)" % (detected_width, source.name), flush=True)
        if data["policy_class"] is LargeCandidatePolicy and not fresh:
            if not action_attention:
                model = BattleBatchMaskablePPO.load(source, device="cpu")
                model.initialization_reason = "resume_large_candidate_v1"
                return model
            # 加了注意力层后结构变了，整体 load 会因缺少 action_attn.* 而失败。
            # 先按新结构新建，再把旧权重非严格载入：旧层原样继承，注意力层保持初始化。
            inherited = params["policy"]
        if data["policy_class"] is not LargeCandidatePolicy:
            print("[模型] 旧权重与 large_candidate_v1 不兼容；从头训练，不继承旧权重。", flush=True)
    else:
        print("[模型] large_candidate_v1 从头训练。", flush=True)
    model = BattleBatchMaskablePPO(LargeCandidatePolicy, SpaceEnv(), learning_rate=lr,
                                  n_steps=128, batch_size=32, n_epochs=4, gamma=0.99,
                                  ent_coef=0.01, target_kl=0.03, seed=seed, device="cpu")
    model.architecture = "large_candidate_v1"
    if inherited is not None:
        missing, unexpected = model.policy.load_state_dict(inherited, strict=False)
        fresh_layers = [k for k in missing if "action_attn" in k]
        print("[模型] 继承旧权重；新增注意力层 %d 个参数未载入（随机初始化）。" % len(fresh_layers),
              flush=True)
        model.initialization_reason = "resume_large_candidate_v1_plus_attention"
    else:
        model.initialization_reason = ("explicit_fresh" if fresh or source is None
                                       else "legacy_architecture_incompatible")
    return model
