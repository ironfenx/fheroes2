"""Two-headed candidate network: a frozen base head plus a mixed-army expert.

Routing is by creature identity, not by stack count.  The eleven curriculum
families only ever use peasant/archer/pikeman/swordsman/cavalry/wolf, so a battle
made of those runs through the untouched base scorer and is unchanged *by
construction*.  Anything introducing an unseen creature goes to the expert head.

The head is initialised as a copy of the base scorer, then trained alone; the
context network, critic and base scorer stay frozen.
"""
import gymnasium as gym
import numpy as np
import torch
from torch import nn

from candidate_policy import CandidateActorCriticPolicy, CandidateNetworks

MAX_UNITS, UNIT_FEATURES, GLOBAL_OFFSET = 40, 96, 3840
MONSTER_SCALE = 72

# The expert heads are trained on specific line-ups, and routing asks for exactly
# those line-ups.  Routing by creature alone broke a solo vampire (1.000 -> 0.000);
# routing by "unknown creature" broke every untrained creature.  A line-up is the
# only unit of coverage that keeps both failures away.
#
# Two heads, because one head covering six line-ups interfered with itself: learning
# the new three dragged skeleton+vampire attack from 0.680 down to 0.308.
EXPERT_LINEUPS_A = (
    (48, 53),   # skeleton + vampire
    (35, 2),    # hydra + archer
    (4, 36),    # pikeman + green dragon
)
EXPERT_LINEUPS_B = (
    (4, 31),    # pikeman + gargoyle
    (49, 2),    # zombie + archer
    (51, 53),   # mummy + vampire
)
# Head C exists because a three-creature line-up of *already trained* creatures can
# still be weak: wolf + cavalry + swordsman attacks at 0.530 against the engine's 0.670.
# The army mixes three very different speeds, and that coordination was never learned.
EXPERT_LINEUPS_C = (
    (15, 8, 6),   # wolf + cavalry + swordsman
)
# Head D: line-ups whose units differ wildly in speed.  v009 attacks these at
# 0.317-0.410 against the engine's 0.587-0.693 — moving fast units and slow ones
# together is a distinct skill, not something the existing heads cover.
EXPERT_LINEUPS_D = (
    (31, 8, 6),    # gargoyle + cavalry + swordsman
    (43, 15, 12),  # roc + wolf + goblin
    (35, 15, 2),   # hydra + wolf + archer
)
# wolf+swordsman+dragon gets a deep head: the shallow heads left its attack at 0.54
# against the engine's 0.71, and 3,328 games of solo training moved nothing, which
# points at the frozen shared latent rather than at the scorer on top of it.
EXPERT_LINEUPS_DEEP = (
    (15, 6, 36),   # wolf + swordsman + green dragon
)
# Head E exists because a line-up the eleven curriculum families never covered was falling
# through to the frozen base scorer.  Swordsman + archer + pikeman is the first pure mirror
# that reaches three stacks, and it matched no existing family, so it had no trainable path
# at all: adding a global attacker head let that head overfit to it and cost wolves 80 points.
EXPERT_LINEUPS_E = (
    (6, 2, 4),     # swordsman + archer + pikeman
)
# Attribute-based routing.  The id whitelists above cannot be extended to 66 creatures: the
# number of five-slot line-ups is in the millions, so every new line-up would need its own
# entry, be trained by hand, and still fall through if someone forgot.  These groups key on
# how many stacks the side fields instead, which every line-up has.
RANK_HEADS = ("solo", "multi", "wide")
# (name, minimum stacks, maximum stacks) — one squad, two to three, four to five
RANK_GROUPS = (("solo", 1, 1), ("multi", 2, 3), ("wide", 4, 5))
EXPERT_LINEUPS = (EXPERT_LINEUPS_A + EXPERT_LINEUPS_B + EXPERT_LINEUPS_C
                  + EXPERT_LINEUPS_D + EXPERT_LINEUPS_DEEP + EXPERT_LINEUPS_E)
EXPERT_CREATURES = tuple(sorted({c for line in EXPERT_LINEUPS for c in line}))
# names must stay in sync with the checkpoints: scorer_mixed / _b / _c / _d
EXPERT_HEADS = ("mixed", "mixed_b", "mixed_c", "mixed_d", "mixed_e")

CONTEXT_DIM, ROW_DIM = 117, 68
# spellcast_disabled sits at index 23 of the global block (see vt2_observation
# GLOBAL_NAMES).  With heroes enabled and a spell available it reads 0.
SPELLCAST_FLAG = GLOBAL_OFFSET + 23
# index 2 of the global block is perspective_side_is_attacker
SIDE_FLAG = GLOBAL_OFFSET + 2
# The global block is 24 base fields, then 11 hero fields per side, then two tail fields.
# So friendly_present = 24 and enemy_present = 24 + 11 = 35.  Measured on a real power-20
# observation: those two read 1.000 with heroes and 0.000 without.  A design note once
# guessed 26/38, which are friendly_defense / enemy_defense (both ~0.02) and would have
# made the hero gate never fire.
FRIENDLY_PRESENT = GLOBAL_OFFSET + 24
ENEMY_PRESENT = GLOBAL_OFFSET + 35
# rows[:, :, 11] is the normalised spell id (ACTION_NAMES index 11).  It used to be
# hard-coded to 0, which is why one shared bonus could not tell a heal from a fireball:
# the model literally could not see which spell a slot was.
SPELL_ID_COLUMN = 11
MAX_SPELL_IDS = 128

# Splitting the three spell families that need different judgement.
SPELL_AREA = (1, 2, 4)      # fireball, fireblast, chain lightning
SPELL_HEAL = (6, 7)         # cure, mass cure


class DeepExpertHead(nn.Module):
    """An expert head with its own context stack instead of the frozen shared one.

    The shallow heads all read the latent produced by a context network trained for
    the eleven curriculum families.  If that latent simply does not separate the
    situations a line-up needs, no amount of scoring on top of it helps — which is
    exactly what wolf+swordsman+dragon looked like: 3,328 games moved nothing.
    This head builds its own representation from the raw context vector.
    """

    def __init__(self, width=256):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(CONTEXT_DIM, width), nn.Tanh(),
                                     nn.Linear(width, 128), nn.Tanh())
        self.scorer = nn.Sequential(nn.Linear(128 + ROW_DIM, width), nn.Tanh(),
                                    nn.Linear(width, 128), nn.Tanh(),
                                    nn.Linear(128, 1))

    def forward(self, context, rows):
        latent = self.context(context)[:, None, :].expand(-1, rows.shape[1], -1)
        return self.scorer(torch.cat([latent, rows], dim=2)).squeeze(-1)


class MixedExpertNetworks(CandidateNetworks):
    def __init__(self):
        super().__init__()
        for name in EXPERT_HEADS:
            setattr(self, "scorer_" + name,
                    nn.Sequential(nn.Linear(100, 64), nn.Tanh(),
                                  nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 1)))
        self.deep = DeepExpertHead()
        # One head per spell family.  A single head scoring every cast slot could only
        # answer "cast or not"; it spent mana on heals while damage spells went unused,
        # and 22 rounds of training never moved it off 0.093.
        self.scorer_spell = DeepExpertHead()
        self.scorer_spell_area = DeepExpertHead()
        self.scorer_spell_heal = DeepExpertHead()
        # The attacker seat lags the engine by 38-87 points while the defender seat is fine,
        # and 32 rounds of attacker-only training plateaued after 15.  A shared trunk has to
        # represent both "hold the line" and "press the attack", which pull in opposite
        # directions, so the attacker gets its own scorer on top.
        self.scorer_attack = DeepExpertHead()
        # Last resort for line-ups no family claims.  Without it such a line-up falls through
        # to the frozen base scorer, which is why ten creatures probed at 0.06-0.44 against an
        # engine that scores 0.50 on the same scenes.
        self.scorer_fallback = nn.Sequential(nn.Linear(100, 64), nn.Tanh(),
                                             nn.Linear(64, 32), nn.Tanh(),
                                             nn.Linear(32, 1))
        # One head per stack-count band, so an unseen line-up is still routed to something
        # that can learn.  These only fire when no id whitelist matched.
        for name in RANK_HEADS:
            setattr(self, "scorer_rank_" + name,
                    nn.Sequential(nn.Linear(100, 64), nn.Tanh(),
                                  nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 1)))

        # Hero battles get their own defender scorer.  Three runs made the case:
        # cloning hero teacher data into `scorer_rank_multi` scored 0.28 defence at power 20
        # but dragged the no-hero families from 0.503 to 0.463 (P81); doing the same with
        # DAgger aggregation and a no-hero "protection" slice scored 0.30 and dragged them to
        # 0.460, with pike+archer defence collapsing 0.69 -> 0.06 (P82).  Feeding teacher
        # labels where the model already beats the teacher is a downgrade, so the two
        # distributions cannot share one head at all.  This head is separate by construction.
        self.scorer_hero = nn.Sequential(nn.Linear(100, 64), nn.Tanh(),
                                         nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 1))

    def head(self, name):
        return getattr(self, "scorer_" + name)

    def route_spell(self, obs):
        """True where a spell is castable this turn.

        `spell_enabled = False` restores the pre-spell behaviour for older checkpoints.
        """
        if not getattr(self, "spell_enabled", True):
            return torch.zeros(len(obs), dtype=torch.bool, device=obs.device)
        return obs[:, SPELLCAST_FLAG] < 0.5

    def route_masks(self, obs):
        """One mask per expert head, plus a final one for the deep head."""
        units = obs[:, :GLOBAL_OFFSET].reshape(-1, MAX_UNITS, UNIT_FEATURES)
        alive = (units[:, :, 1] > 0) & (units[:, :, 2] != 0)
        # vt2 stores scale_id(id) = (id + 1) / monster_count, so undo the shift.
        ids = torch.round(units[:, :, 4] * MONSTER_SCALE).long() - 1
        ids = torch.clamp(ids, 0, MONSTER_SCALE + 1)
        present = torch.zeros(len(obs), MONSTER_SCALE + 2, dtype=torch.bool, device=obs.device)
        # "add" on bool behaves as OR, so a dead stack cannot mask a living one
        present.scatter_(1, ids, alive, reduce="add")
        # Five shallow heads pair with EXPERT_HEADS; the deep head and the fallback are
        # appended after, in that order.  E must stay in the shallow list: putting it after
        # DEEP silently swapped the two, so the swordsman/archer/pikeman line-up was scored
        # by the deep head while wolf/swordsman/dragon used the shallow E head.
        groups = (EXPERT_LINEUPS_A, EXPERT_LINEUPS_B, EXPERT_LINEUPS_C,
                  EXPERT_LINEUPS_D, EXPERT_LINEUPS_E)
        masks = []
        for group in groups:
            matched = torch.zeros(len(obs), dtype=torch.bool, device=obs.device)
            for lineup in group:
                matched |= present[:, list(lineup)].all(dim=1)
            masks.append(matched)
        deep_matched = torch.zeros(len(obs), dtype=torch.bool, device=obs.device)
        for lineup in EXPERT_LINEUPS_DEEP:
            deep_matched |= present[:, list(lineup)].all(dim=1)
        masks.append(deep_matched)
        # Attribute bands, keyed on how many living stacks this side fields.  Emitted as a
        # pair of tensors: the band mask, and only the part no id whitelist already claimed,
        # so an existing line-up keeps its own head.
        stacks = ((units[:, :, 1] > 0) & (units[:, :, 2] > 0)).sum(dim=1)
        is_attacker = obs[:, SIDE_FLAG] > 0.5
        claimed_so_far = deep_matched.clone()
        for mask in masks[:-1]:
            claimed_so_far |= mask
        # Hero battles are claimed before the bands, so the band heads keep the no-hero
        # distribution they were trained on.  Defender seat only: the attacker seat already
        # wins 0.94 across the no-hero families and 0.14 at power 20 (engine 0.18), so a head
        # trained on defender labels has nothing to offer there and would only substitute
        # its own weights for the base scorer's.
        #
        # The gate only exists when hero_enabled is set, so with the switch off every mask
        # below is exactly what older checkpoints saw: bands still cover hero rows and the
        # recorded baselines (0.27 defence at power 20, 0.503 across the eleven families)
        # stay directly comparable.
        if getattr(self, "hero_enabled", False):
            hero_present = (obs[:, FRIENDLY_PRESENT] > 0.5) | (obs[:, ENEMY_PRESENT] > 0.5)
        else:
            hero_present = torch.zeros(len(obs), dtype=torch.bool, device=obs.device)
        hero_unclaimed = hero_present & ~claimed_so_far & ~is_attacker
        masks.append(hero_unclaimed)
        for _name, low, high in RANK_GROUPS:
            in_band = (stacks >= low) & (stacks <= high)
            # Attacker rows are left to the attacker scorer, which has been trained on this
            # side already; a zero-initialised band head in front of it wipes that out.
            band_unclaimed = in_band & ~claimed_so_far & ~is_attacker & ~hero_present
            masks.append(band_unclaimed)
            claimed_so_far = claimed_so_far | in_band
        # Whatever is left over still needs a trainable path.  Hero rows are excluded: the
        # fallback head is applied last, so leaving them in would let it overwrite the hero
        # head's scores with a net whose output layer is zeroed.
        masks.append(~claimed_so_far & ~hero_present)
        return masks

    def route_mask(self, obs):
        out = self.route_masks(obs)[0]
        for m in self.route_masks(obs)[1:]:
            out = out | m
        return out

    def forward(self, obs):
        context, rows = self.features(obs)
        latent = self.context_net(context)[:, None, :].expand(-1, self.latent_dim_pi, -1)
        present = rows[:, :, 0] > 0
        masks = self.route_masks(obs)

        # Out-of-place assembly: writing into obs.new_zeros() would drop the graph
        # and leave the policy loss without a grad_fn.
        row_index, col_index = present.nonzero(as_tuple=True)
        flat_in = torch.cat([latent[present], rows[present]], dim=1)
        picked = self.scorer(flat_in).squeeze(-1)
        # masks: 5 shallow id heads, deep, hero, 3 rank bands, fallback
        shallow = len(EXPERT_HEADS)
        for name, mask in zip(EXPERT_HEADS, masks[:shallow]):
            head_out = self.head(name)(flat_in).squeeze(-1)
            rows_mask = mask[:, None].expand(-1, self.latent_dim_pi)
            picked = torch.where(rows_mask[present], head_out, picked)
        deep_rows = masks[shallow][:, None].expand(-1, self.latent_dim_pi)
        if deep_rows.any():
            deep_out = self.deep(context, rows)
            picked = torch.where(deep_rows[present], deep_out[present], picked)
        # hero_enabled is False by default so every existing checkpoint stays bit-identical:
        # route_masks already emits the mask, but without this switch the scores are unchanged.
        hero_rows = masks[shallow + 1][:, None].expand(-1, self.latent_dim_pi)
        if getattr(self, "hero_enabled", False) and hero_rows.any():
            hero_out = self.scorer_hero(flat_in).squeeze(-1)
            picked = torch.where(hero_rows[present], hero_out, picked)
        for name, mask in zip(RANK_HEADS, masks[shallow + 2:shallow + 2 + len(RANK_HEADS)]):
            if not mask.any() or not getattr(self, "rank_enabled", False):
                continue
            # Replace, not add: the band head now starts as a full copy of head A, so its
            # output is on the same scale as the base scorer.  Adding them would simply
            # double every score.  (An earlier version zeroed the output and added, which
            # left the band unable to change any argmax.)
            band_out = getattr(self, "scorer_rank_" + name)(flat_in).squeeze(-1)
            rows_mask = mask[:, None].expand(-1, self.latent_dim_pi)
            picked = torch.where(rows_mask[present], band_out, picked)
        fallback_rows = masks[-1][:, None].expand(-1, self.latent_dim_pi)
        if fallback_rows.any() and getattr(self, "fallback_enabled", True):
            fallback_out = self.scorer_fallback(flat_in).squeeze(-1)
            picked = torch.where(fallback_rows[present], fallback_out, picked)
        spell_rows = self.route_spell(obs)[:, None].expand(-1, self.latent_dim_pi)
        cast_slots = rows[:, :, 4] > 0.5
        if (spell_rows & cast_slots).any():
            spell_ids = (rows[:, :, SPELL_ID_COLUMN] * MAX_SPELL_IDS).round().long()
            is_area = torch.zeros_like(cast_slots)
            is_heal = torch.zeros_like(cast_slots)
            for spell in SPELL_AREA:
                is_area |= spell_ids == spell
            for spell in SPELL_HEAL:
                is_heal |= spell_ids == spell
            is_damage = cast_slots & ~is_area & ~is_heal
            for net, slots in ((self.scorer_spell, is_damage),
                               (self.scorer_spell_area, is_area),
                               (self.scorer_spell_heal, is_heal)):
                apply = spell_rows & slots
                if not apply.any():
                    continue
                bonus = net(context, rows)
                picked = torch.where(apply[present], picked + bonus[present], picked)
        # Attacker-only adjustment, applied to every legal action so it can reorder rather
        # than merely raise one option.  Zero-initialised, so an untrained model behaves
        # exactly like its source checkpoint.
        # Off by default.  Measured over eleven no-hero line-ups, letting this head add its
        # bonus scored 0.457 while the base scorer alone scored 0.503 — and zeroing just its
        # output layer restored every line-up to exactly the base-scorer number (16 battles
        # each, two seats).  The base scorer already wins 0.69-1.00 on the attacker seat, so
        # a learned offset there can only pull it down.  Keep the switch for a future retrain
        # from a proper distribution, but do not ship with it on.
        if getattr(self, "attack_enabled", False):
            side_rows = (obs[:, SIDE_FLAG] > 0.5)[:, None].expand(-1, self.latent_dim_pi)
            if side_rows[present].any():
                bonus = self.scorer_attack(context, rows)
                picked = torch.where(side_rows[present], picked + bonus[present], picked)
        logits = torch.full((len(obs), self.latent_dim_pi), -1e9,
                            dtype=obs.dtype, device=obs.device).index_put(
                                (row_index, col_index), picked)
        values = self.critic(context).squeeze(-1)
        return logits, values

    def forward_critic(self, obs):
        return self.forward(obs)[1]


class MixedExpertPolicy(CandidateActorCriticPolicy):
    network_class = MixedExpertNetworks


class SpaceEnv(gym.Env):
    """Tiny stand-in env so SB3 can be constructed from spaces alone."""

    metadata = {"render_modes": []}

    def __init__(self, obs_space, act_space):
        self.observation_space = obs_space
        self.action_space = act_space
        self.render_mode = None

    def reset(self, **_):
        return np.zeros(self.observation_space.shape, dtype=np.float32), {}

    def step(self, action):
        return np.zeros(self.observation_space.shape, dtype=np.float32), 0.0, True, False, {}

    def close(self):
        pass


def build_model(base_path, lr, seed_head_b_from_a=True, *, architecture="legacy", fresh=False, seed=42):
    """Build the two-head model from a checkpoint.

    A checkpoint saved by an older class cannot go through BattleBatchMaskablePPO.load
    (it enforces exact_match and also restores the optimizer, whose parameter groups
    no longer line up).  So the weights are read straight from the zip and loaded
    loosely; the optimizer is rebuilt from scratch either way.
    """
    if architecture == "large_candidate_v1":
        from large_candidate_policy import build_large_model
        return build_large_model(base_path, lr, fresh=fresh, seed=seed), [], []
    if architecture != "legacy" or fresh:
        raise ValueError("Use explicit large_candidate_v1 for fresh architecture selection")
    import io
    import zipfile

    from gymnasium import spaces
    from train_curriculum import BattleBatchMaskablePPO

    model = BattleBatchMaskablePPO(
        MixedExpertPolicy,
        SpaceEnv(spaces.Box(-1.0, 1.0, (9768,), dtype=np.float32), spaces.Discrete(256)),
        device="cpu")

    with zipfile.ZipFile(base_path) as z:
        state = torch.load(io.BytesIO(z.read("policy.pth")), map_location="cpu")
    missing, unexpected = model.policy.load_state_dict(state, strict=False)

    # If the checkpoint predates the expert head, start it from the base scorer.
    # The test must be an exact prefix match: "scorer_mixed" is a substring of
    # "scorer_mixed_b", and a loose check silently overwrites a trained head A.
    if not any(k.startswith("mlp_extractor.scorer_mixed.") for k in state):
        model.policy.mlp_extractor.scorer_mixed.load_state_dict(
            model.policy.mlp_extractor.scorer.state_dict())
    if seed_head_b_from_a:
        for name in EXPERT_HEADS[1:]:
            getattr(model.policy.mlp_extractor, "scorer_" + name).load_state_dict(
                model.policy.mlp_extractor.scorer_mixed.state_dict())
    else:
        # keep whichever heads the checkpoint already had; seed only the new ones
        for name in EXPERT_HEADS[1:]:
            if not any(("scorer_" + name + ".") in k for k in state):
                getattr(model.policy.mlp_extractor, "scorer_" + name).load_state_dict(
                    model.policy.mlp_extractor.scorer_mixed.state_dict())
    # Each spell head starts with a mild positive bias: from zero the gradient was too weak
    # to discover that casting pays at all.  The area and heal heads start at zero instead —
    # they must earn their bonus, since casting those blindly wastes the mana that the
    # damage spell needs.
    if not any(k.startswith("mlp_extractor.scorer_spell") for k in state):
        for name, bias in (("scorer_spell", 30.0), ("scorer_spell_area", 0.0),
                           ("scorer_spell_heal", 0.0)):
            head = getattr(model.policy.mlp_extractor, name)
            with torch.no_grad():
                nn.init.zeros_(head.scorer[-1].weight)
                nn.init.constant_(head.scorer[-1].bias, bias)
    if not any(k.startswith("mlp_extractor.scorer_attack.") for k in state):
        head = model.policy.mlp_extractor.scorer_attack
        with torch.no_grad():
            nn.init.zeros_(head.scorer[-1].weight)
            nn.init.zeros_(head.scorer[-1].bias)
    # The fallback starts as a structural copy of head A with its output zeroed, so an
    # untrained fallback is exactly the frozen base scorer — the same behaviour these
    # line-ups had before — while the inner layers are a real representation rather than
    # noise.  Zeroing only the output layer of a randomly initialised net was enough to
    # perturb 5 of 16 battles on an earlier attempt.
    if not any(k.startswith("mlp_extractor.scorer_fallback.") for k in state):
        fallback = model.policy.mlp_extractor.scorer_fallback
        fallback.load_state_dict(model.policy.mlp_extractor.scorer_mixed.state_dict())
        with torch.no_grad():
            nn.init.zeros_(fallback[-1].weight)
            nn.init.zeros_(fallback[-1].bias)
    for name in RANK_HEADS:
        if not any(("scorer_rank_" + name + ".") in k for k in state):
            # Copy head A outright instead of zeroing the output.  A zero-initialised band
            # head emits ~0.1 while the base scorer's top candidates differ by ~36, so it
            # could never change an argmax: thirty rounds of training moved the logits from
            # 48.98 to 54.78 and the chosen action stayed identical.  Starting from head A
            # puts the band on the same scale as the base, so training is a small adjustment
            # on top of existing behaviour rather than a climb from zero.
            band = getattr(model.policy.mlp_extractor, "scorer_rank_" + name)
            band.load_state_dict(model.policy.mlp_extractor.scorer_mixed.state_dict())
    # The hero head inherits the multi band head outright, so an untrained hero head is a
    # no-op relative to what those battles score today.  This must come after the band
    # seeding above: on an old checkpoint rank_multi itself is seeded from head A, and
    # copying before that would duplicate a random initialisation.
    if not any(k.startswith("mlp_extractor.scorer_hero.") for k in state):
        model.policy.mlp_extractor.scorer_hero.load_state_dict(
            model.policy.mlp_extractor.scorer_rank_multi.state_dict())
    model.policy.optimizer = torch.optim.Adam(
        model.policy.parameters(), lr=lr, eps=1e-5)

    # A hand-built model has no logger yet; train_update closes it in a finally block,
    # and without one the real error gets masked by an AttributeError.
    from stable_baselines3.common.logger import Logger
    if getattr(model, "_logger", None) is None:
        model._logger = Logger(folder=None, output_formats=[])
    return model, missing, unexpected


def freeze_base(model, head="b"):
    """Freeze everything except the chosen expert head.

    head: a, b, c, d, deep, or spell / spell_area / spell_heal.
    """
    names = {"a": "mixed", "b": "mixed_b", "c": "mixed_c", "d": "mixed_d", "e": "mixed_e"}
    for p in model.policy.parameters():
        p.requires_grad = False
    if head == "deep":
        net = model.policy.mlp_extractor.deep
    elif head == "attack":
        net = model.policy.mlp_extractor.scorer_attack
    elif head == "hero":
        net = model.policy.mlp_extractor.scorer_hero
    elif head in ("spell", "spell_area", "spell_heal"):
        suffix = {"spell": "", "spell_area": "_area", "spell_heal": "_heal"}[head]
        net = getattr(model.policy.mlp_extractor, "scorer_spell" + suffix)
    else:
        net = getattr(model.policy.mlp_extractor, "scorer_" + names[head])
    for p in net.parameters():
        p.requires_grad = True
    return sum(p.numel() for p in model.policy.parameters() if p.requires_grad)


def freeze_spells(model):
    """Unfreeze all three spell heads together — they compete for the same mana."""
    for p in model.policy.parameters():
        p.requires_grad = False
    total = 0
    for name in ("scorer_spell", "scorer_spell_area", "scorer_spell_heal"):
        for p in getattr(model.policy.mlp_extractor, name).parameters():
            p.requires_grad = True
            total += p.numel()
    return total


def freeze_attack(model):
    """Unfreeze the attacker scorer plus the spell heads, which it also relies on."""
    for p in model.policy.parameters():
        p.requires_grad = False
    total = 0
    for name in ("scorer_attack", "scorer_spell", "scorer_spell_area",
                 "scorer_spell_heal"):
        for p in getattr(model.policy.mlp_extractor, name).parameters():
            p.requires_grad = True
            total += p.numel()
    return total
