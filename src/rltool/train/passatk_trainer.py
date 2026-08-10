"""GRPOTrainer variant that applies pass@k reward reweighting.

Kept separate from grpo.py so the reweight math (rltool.train.reweight) stays
TRL-free and unit-testable. This is the only TRL-coupled file besides grpo.py and
rollout_adapter.py, and grpo.py imports it lazily -- only when pass@k is enabled.

The factor is applied to the ADVANTAGE, not the logged reward: `_calculate_rewards`
returns the raw per-function rewards unchanged (so `rewards/<func>/mean`,
`reward`, `frac_reward_zero_std` stay true pass-rate diagnostics) and only stashes
the per-group factor; `_generate_and_score_completions` then scales the advantages
it produced. Mathematically identical to reweighting the reward
(c * (R - mean) == c * A), but it keeps the reward curves honest.

Both override points were verified against TRL 1.8.0's source:
  * `_calculate_rewards(...)` returns `rewards_per_func` (N_gathered, n_funcs),
    already gathered across processes, NaN where a function did not apply.
  * `_generate_and_score_completions(...)` returns a dict whose "advantages" are
    already sliced to the local process (`process_slice`), contiguous in groups
    of `num_generations`.
"""

from __future__ import annotations

import torch
from trl import GRPOTrainer

from rltool.train.reweight import grouped_pass_at_k_factor


class PassAtKGRPOTrainer(GRPOTrainer):
    def __init__(self, *args, pass_at_k_max: int = 4, **kwargs):
        super().__init__(*args, **kwargs)
        self.pass_at_k_max = int(pass_at_k_max)
        # Guard the silent no-op: a per-group scalar cancels group-std
        # normalisation (see rltool.train.reweight). Fail loudly at construction
        # rather than train a run whose reweight quietly does nothing.
        if self.scale_rewards != "none":
            raise ValueError(
                "PassAtKGRPOTrainer requires scale_rewards='none'; got "
                f"{self.scale_rewards!r}. With per-group std normalisation the "
                "per-prompt factor cancels ((c*R - c*mean)/(c*std) = A) and the "
                "reweight is a silent no-op."
            )
        self._pak_factor: torch.Tensor | None = None

    def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
        # Raw per-function rewards, gathered across processes. Return UNCHANGED so
        # the logged reward means stay true pass rates; only stash the factor.
        rewards_per_func = super()._calculate_rewards(
            inputs, prompts, completions, completion_ids_list
        )
        weights = self.reward_weights.to(rewards_per_func.device)
        combined = (rewards_per_func * weights.unsqueeze(0)).nansum(dim=1)
        # A row where every function returned NaN is unscorable: exclude it from
        # pass@1 (nansum would otherwise read it as a 0 = a failure).
        combined[torch.isnan(rewards_per_func).all(dim=1)] = torch.nan
        self._pak_factor = grouped_pass_at_k_factor(
            combined, self.num_generations, self.pass_at_k_max
        )
        return rewards_per_func

    def _generate_and_score_completions(self, inputs):
        # Capture mode BEFORE super() runs generation (which may toggle model mode);
        # reweighting is a training-only transform of the advantage.
        is_train = self.model.training
        output = super()._generate_and_score_completions(inputs)
        factor = self._pak_factor
        self._pak_factor = None
        if is_train and factor is not None and "advantages" in output:
            adv = output["advantages"]
            n = adv.shape[0]
            start = self.accelerator.process_index * n
            local = factor[start:start + n].to(adv.device, adv.dtype)
            if local.shape[0] == n:  # matches the local slice
                output["advantages"] = adv * local
                # Instrument the applied factor so the curve shows the reweight is
                # live and how hard it is pushing (mean drifts as difficulty shifts).
                # Best-effort: instrumentation is never load-bearing.
                try:
                    self._metrics["train"]["pass_at_k/factor_mean"].append(
                        local.mean().item()
                    )
                except Exception:  # noqa: BLE001
                    pass
        return output
