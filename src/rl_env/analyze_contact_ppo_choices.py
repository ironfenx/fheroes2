"""Read-only counterfactual policy comparison on saved PPO decision states."""
import gzip
import json
from collections import Counter, defaultdict

import numpy as np
import torch

from audit_contact_ppo import ROOT as RUN_ROOT
from train_contact_ppo import HEADS
from train_value_ppo import ROOT as VALUE_ROOT
from train_curriculum import BattleBatchMaskablePPO, sha256, write_json
from swordsman_contact_policy import SwordsmanContactPolicy
from vt2_observation import action_masks, encode_observation


def rebuild_contact_optimizer(self, lr_schedule):
    super(SwordsmanContactPolicy, self)._build(lr_schedule)
    for name, parameter in self.named_parameters():
        parameter.requires_grad_("contact_context" in name or "contact_scorer" in name
                                or "critic" in name or name.startswith("value_net."))
    self.optimizer = self.optimizer_class([p for p in self.parameters() if p.requires_grad],
                                          lr=lr_schedule(1), **self.optimizer_kwargs)


def main():
    torch.set_num_threads(1)
    # Recreate the same 14-parameter trainable group recorded by the experiment.
    SwordsmanContactPolicy._build = rebuild_contact_optimizer
    result = {"states": {}, "model_sha256": {}}
    for head in HEADS:
        models = {
            "source": BattleBatchMaskablePPO.load(VALUE_ROOT / f"seed{head}/value_warm.zip", device="cpu"),
            "shared": BattleBatchMaskablePPO.load(RUN_ROOT / f"shared{head}/round2.zip", device="cpu"),
            "isolated": BattleBatchMaskablePPO.load(RUN_ROOT / f"isolated{head}/round2.zip", device="cpu"),
        }
        result["model_sha256"].update({f"{name}{head}": sha256(
            VALUE_ROOT / f"seed{head}/value_warm.zip" if name == "source" else
            RUN_ROOT / f"{name}{head}/round2.zip") for name in models})
        for trace_arm in ("shared", "isolated"):
            directory = RUN_ROOT / f"{trace_arm}{head}"
            stats = defaultdict(lambda: {"states": 0, "top": Counter(), "mass": Counter(),
                                         "flips_vs_source": 0})
            selected = []
            for update in ("round1_attacker", "round1_defender", "round2_defender", "round2_attacker"):
                with gzip.open(directory / f"{update}_states.jsonl.gz", "rt", encoding="utf-8") as stream:
                    selected.extend(json.loads(line) for line in stream)
            for start in range(0, len(selected), 64):
                batch = selected[start:start + 64]
                states = [row["state"] for row in batch]
                obs = torch.as_tensor(np.stack([encode_observation(s) for s in states]))
                masks = torch.as_tensor(np.stack([action_masks(s) for s in states]))
                actions = [s["valid_actions"] for s in states]
                with torch.no_grad():
                    isolated_net = models["isolated"].policy.mlp_extractor
                    context, candidates = isolated_net.features(obs)
                    in_scope = isolated_net.scope(context, candidates).cpu().numpy()
                    distributions = {name: model.policy.get_distribution(obs, action_masks=masks).distribution.probs.cpu().numpy()
                                     for name, model in models.items()}
                for i, (state, legal, scope) in enumerate(zip(states, actions, in_scope)):
                    if state["units"][0]["monster_id"] != 6:
                        continue
                    contact = bool(in_scope[i])
                    key = f"{head}/{trace_arm}/contact={contact}"
                    for name, probs in distributions.items():
                        row_stats = stats[(contact, name)]
                        p = probs[i]
                        top = legal[int(p.argmax())]["type"]
                        row_stats["states"] += 1
                        row_stats["top"][top] += 1
                        for kind in ("SKIP", "MOVE", "ATTACK"):
                            row_stats["mass"][kind] += float(sum(p[j] for j, a in enumerate(legal) if a["type"] == kind))
                    source_top = int(distributions["source"][i].argmax())
                    for name in ("shared", "isolated"):
                        stats[(contact, name)]["flips_vs_source"] += int(int(distributions[name][i].argmax()) != source_top)
            for (contact, name), values in stats.items():
                n = values["states"]
                result["states"][f"{head}/{trace_arm}/contact={contact}/{name}"] = dict(
                    states=n, top=dict(values["top"]),
                    mean_action_mass={k: v / max(1, n) for k, v in values["mass"].items()},
                    argmax_flip_vs_source=values["flips_vs_source"] / max(1, n))
    write_json(RUN_ROOT / "decision_audit.json", result)
    print(json.dumps(result["states"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
