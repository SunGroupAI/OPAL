"""Independent rank-supervised diffusion-DPO pipeline for formation energy."""

import logging
import json
import os
import time

import numpy as np
import torch

from pipeline.dpo_base import DPOBase
from pipeline.utils.formation_rank_pairs import (
    build_mirrored_rank_pairs,
    target_distance_rank_scores,
)
from pipeline.utils.dpo_monitor import FixedDPOEvaluator
from models.mattergen.dpo_utils import param_drift_relative, param_kl
from pipeline.utils.save import save_structures


class DPOFormationEnergy(DPOBase):
    """Use ALIGNN ordering, not scalar values, to finetune MatterGen with DPO."""

    def __init__(
        self,
        preference_beta: float = 0.05,
        prior_penalty_coef: float = 0.05,
        rank_property: str = "formation_energy",
        target_formation_energy: float = -3.5,
        pair_max_count: int | None = 16,
        pair_tie_tolerance: float = 0.0,
        min_preference_samples: int = 4,
        preference_batch_size: int | None = 32,
        max_sampling_rounds: int = 4,
        eval_cfg=None,
        param_kl=None,
        **kwargs,
    ):
        if preference_beta <= 0:
            raise ValueError("preference_beta must be positive")
        if prior_penalty_coef < 0:
            raise ValueError("prior_penalty_coef must be non-negative")
        if not np.isfinite(target_formation_energy):
            raise ValueError("target_formation_energy must be finite")
        super().__init__(**kwargs)
        if min_preference_samples < 2:
            raise ValueError("min_preference_samples must be at least 2")
        if (
            preference_batch_size is not None
            and preference_batch_size < min_preference_samples
        ):
            raise ValueError(
                "preference_batch_size must be at least min_preference_samples"
            )
        if max_sampling_rounds < 1:
            raise ValueError("max_sampling_rounds must be positive")

        self.preference_beta = preference_beta
        self.prior_penalty_coef = prior_penalty_coef
        self.rank_property = rank_property
        self.target_formation_energy = target_formation_energy
        self.pair_max_count = pair_max_count
        self.pair_tie_tolerance = pair_tie_tolerance
        self.min_preference_samples = min_preference_samples
        self.preference_batch_size = preference_batch_size
        self.max_sampling_rounds = max_sampling_rounds
        self.eval_cfg = eval_cfg
        self.dpo_evaluator = None

        # Parameter-space (timestep-free) KL anchor with a per-loop adaptive
        # coefficient. Replaces the old output-space prior penalty.
        kl_cfg = param_kl or {}
        self.kl_enabled = bool(kl_cfg.get("enabled", False))
        self.kl_target = float(kl_cfg.get("target", 50.0))
        self.kl_adapt_rate = float(kl_cfg.get("adapt_rate", 0.7))
        self.kl_min_coef = float(kl_cfg.get("min_coef", 1e-6))
        self.kl_max_coef = float(kl_cfg.get("max_coef", 1.0))
        self.kl_init_coef = float(kl_cfg.get("init_coef", 1e-3))
        self.kl_coef = self.kl_init_coef
        cfg_batch = None
        try:
            cfg_batch = self.sample_cfg.get("batch_size")
        except Exception:  # noqa: BLE001
            cfg_batch = None
        self.sample_batch_size = int(cfg_batch or 0)
        self.kl_floor_ratio = float(kl_cfg.get("floor_ratio", 0.3))
        self.kl_floor = max(self.kl_min_coef, self.kl_floor_ratio * self.kl_init_coef)
        self.collapse_yield = float(kl_cfg.get("collapse_yield", 0.3))
        self.collapse_patience = int(kl_cfg.get("collapse_patience", 2))
        self.collapse_boost = float(kl_cfg.get("collapse_boost", 3.0))
        self.low_yield_streak = 0
        self.skip_update_requested = False
        self.kl_state_path = os.path.join(self.save_dir, "param_kl_state.json")
        if self.kl_enabled and os.path.isfile(self.kl_state_path):
            with open(self.kl_state_path) as f:
                state = json.load(f)
            self.kl_coef = float(state.get("coef", self.kl_coef))
            logging.info(
                "Resumed parameter-KL coefficient %.6g from %s",
                self.kl_coef,
                self.kl_state_path,
            )
        if eval_cfg is not None and bool(eval_cfg.get("enabled", False)):
            self.dpo_evaluator = FixedDPOEvaluator(
                model_suite=self.model_suite,
                eval_cfg=eval_cfg,
                device=self.device,
                beta=self.preference_beta,
            )

    def sample_step(self):
        """Accumulate post-filter samples without enlarging one GPU batch."""
        pooled_data = []
        pooled_structures = []
        metric_values = {}
        rounds_used = 0
        zero_result_retry_count = 0

        for round_index in range(self.max_sampling_rounds):
            rounds_used = round_index + 1
            data, structures, _, metrics = super().sample_step()
            if self.preference_batch_size is None:
                pooled_data = list(data)
                pooled_structures = list(structures)
                metric_values = {
                    key: [float(value)] for key, value in metrics.items()
                }
            else:
                remaining = self.preference_batch_size - len(pooled_data)
                pooled_data.extend(data[:remaining])
                pooled_structures.extend(structures[:remaining])
                for key, value in metrics.items():
                    metric_values.setdefault(key, []).append(float(value))
            logging.info(
                "Preference pool: round=%d/%d, collected=%d, target=%s",
                rounds_used,
                self.max_sampling_rounds,
                len(pooled_data),
                str(self.preference_batch_size),
            )
            if self.preference_batch_size is None:
                if pooled_structures:
                    break
                if rounds_used < self.max_sampling_rounds:
                    zero_result_retry_count += 1
                    logging.warning(
                        "Preference pool empty; retrying generation (%d/%d).",
                        zero_result_retry_count,
                        self.max_sampling_rounds - 1,
                    )
                else:
                    logging.warning(
                        "Preference pool remained empty after %d generation attempts.",
                        rounds_used,
                    )
                continue
            if (
                self.preference_batch_size is not None
                and len(pooled_data) >= self.preference_batch_size
            ):
                break

        pooled_metrics = {
            key: float(np.mean(values)) for key, values in metric_values.items()
        }
        batch_target = int(getattr(self, "sample_batch_size", 0) or 0)
        if batch_target > 0:
            yield_frac = len(pooled_data) / batch_target
            if yield_frac < self.collapse_yield:
                self.low_yield_streak += 1
                logging.warning(
                    "Low filter yield: %d/%d (%.0f%% of batch), streak=%d/%d",
                    len(pooled_data),
                    batch_target,
                    100 * yield_frac,
                    self.low_yield_streak,
                    self.collapse_patience,
                )
            else:
                self.low_yield_streak = 0
            if self.low_yield_streak >= self.collapse_patience:
                self.skip_update_requested = True
                self.kl_coef = float(
                    min(self.kl_coef * self.collapse_boost, self.kl_max_coef)
                )
                self.low_yield_streak = 0
                logging.warning(
                    "Collapse guardrail: skipping this DPO update and raising the "
                    "parameter-KL coefficient to %.3e",
                    self.kl_coef,
                )

        pooled_metrics["preference_pool_count"] = len(pooled_data)
        pooled_metrics["sampling_rounds_used"] = rounds_used
        pooled_metrics["zero_result_retry_count"] = zero_result_retry_count
        if pooled_structures:
            xyz_path = save_structures(
                structures=pooled_structures,
                save_dir=self.sample_dir,
                filename=f"step_{self.step:0>4d}_eval.extxyz",
            )
        else:
            xyz_path = None
        return pooled_data, pooled_structures, xyz_path, pooled_metrics

    def reward_step(self, sample_data, sample_struc, xyz_path, label="tmp"):
        sample_data, sample_struc, scalar_rewards, prop_dict = super().reward_step(
            sample_data,
            sample_struc,
            xyz_path,
            label,
        )
        if self.rank_property not in prop_dict:
            raise KeyError(f"Missing rank property: {self.rank_property}")

        formation_energy = np.asarray(prop_dict[self.rank_property], dtype=float)
        rank_scores, target_distances = target_distance_rank_scores(
            formation_energy,
            target=self.target_formation_energy,
        )
        self._last_scalar_rewards = np.asarray(scalar_rewards, dtype=float)
        closest_index = int(np.argmin(target_distances)) if len(target_distances) else None
        logging.info(
            "Formation target rank signal: count=%d, target_eform=%.6f, "
            "closest_eform=%.6f, closest_distance=%.6f, farthest_distance=%.6f",
            len(formation_energy),
            self.target_formation_energy,
            float(formation_energy[closest_index])
            if closest_index is not None
            else float("nan"),
            float(target_distances.min())
            if len(target_distances)
            else float("nan"),
            float(target_distances.max())
            if len(target_distances)
            else float("nan"),
        )
        return sample_data, sample_struc, rank_scores, prop_dict

    def rl_step(self):
        logging.info(f"*****   LOOP {self.step} START   *****")
        start_time = time.time()

        logging.info("SAMPLE:")
        sample_list, sample_struc, xyz_path, sample_metrics = self.sample_step()
        log_dict = dict(sample_metrics)
        log_dict.update(
            {
                "preference sample count": len(sample_list),
                "cost": self.cost,
            }
        )
        if len(sample_list) == 0:
            logging.warning("No structures passed generation filters; skipping DPO update.")
            self._finish_loop(log_dict, update_applied=False, start_time=start_time)
            return

        logging.info("SCORE AND RANK:")
        sample_list, sample_struc, rank_scores, prop_dict = self.reward_step(
            sample_list,
            sample_struc,
            xyz_path,
            f"step_{self.step:0>4d}",
        )
        if len(rank_scores) == 0:
            logging.warning("No structures received ALIGNN labels; skipping DPO update.")
            self._finish_loop(log_dict, update_applied=False, start_time=start_time)
            return

        log_dict.update({f"{key} mean": values.mean() for key, values in prop_dict.items()})
        log_dict.update({f"{key} std": values.std() for key, values in prop_dict.items()})
        log_dict.update(
            {
                "rank score mean": rank_scores.mean(),
                "rank score std": rank_scores.std(),
                "preference sample count": len(rank_scores),
                "cost": self.cost,
            }
        )
        self.ltm.extend(sample_struc, rank_scores, self.step)
        self.ltm.save(os.path.join(self.sample_dir, "long_term_memory.csv"))
        if len(rank_scores) < self.min_preference_samples:
            logging.warning(
                "Only %d preference samples; need at least %d. Skipping DPO update.",
                len(rank_scores),
                self.min_preference_samples,
            )
            self._finish_loop(log_dict, update_applied=False, start_time=start_time)
            return

        logging.info("FORMATION DPO FINETUNE:")
        training_metrics = self.ft_step(sample_list, rank_scores)
        log_dict.update(training_metrics)
        self._finish_loop(
            log_dict,
            update_applied=bool(training_metrics),
            start_time=start_time,
        )

    def _finish_loop(self, log_dict, *, update_applied: bool, start_time: float):
        log_dict["update_applied"] = int(update_applied)
        evaluator = getattr(self, "dpo_evaluator", None)
        eval_cfg = getattr(self, "eval_cfg", None)
        every_n_loops = int(eval_cfg.get("every_n_loops", 1)) if eval_cfg else 1
        if evaluator is not None and self.step % every_n_loops == 0:
            logging.info("POST-UPDATE FIXED DPO EVAL:")
            eval_metrics, pair_rows = evaluator.evaluate(
                agent=self.agent,
                prior=self.prior,
                loop=self.step,
            )
            evaluator.write_loop_result(
                save_dir=self.save_dir,
                loop=self.step,
                summary=eval_metrics,
                pair_rows=pair_rows,
            )
            log_dict.update(eval_metrics)
        if self.logger is not None:
            self.logger.log(log_dict, step=self.step)
        total_time = (time.time() - start_time) / 60
        logging.info(f"*****   LOOP {self.step} FINISH   *****")
        logging.info(f"Total time taken: {total_time:.2f} min.\n\n")

    def _apply_param_kl(self) -> float:
        """Backward the parameter-space KL anchor and return its detached value."""
        if not self.kl_enabled or self.kl_coef <= 0:
            return 0.0
        kl_value = param_kl(self.agent, self.prior)
        (self.kl_coef * kl_value).backward()
        return float(kl_value.detach())

    def ft_step(self, data_list, rank_scores):
        if getattr(self, "skip_update_requested", False):
            self.skip_update_requested = False
            logging.warning("Collapse guardrail active: DPO update skipped for this loop.")
            return {}
        torch.set_float32_matmul_precision("high")
        winner_idx, loser_idx, pair_weights = build_mirrored_rank_pairs(
            rank_scores,
            max_pairs=self.pair_max_count,
            tie_tolerance=self.pair_tie_tolerance,
        )
        pair_count = len(pair_weights)
        if pair_count == 0:
            logging.warning("No non-tied formation-energy pairs; skipping DPO update.")
            return {}

        data_list = [item.cpu() if hasattr(item, "cpu") else item for item in data_list]
        winner_data = [data_list[index] for index in winner_idx]
        loser_data = [data_list[index] for index in loser_idx]
        winner_loader = self.model_suite.get_dataloader(
            winner_data,
            rewards=None,
            batch_size=pair_count,
            shuffle=False,
        )
        loser_loader = self.model_suite.get_dataloader(
            loser_data,
            rewards=None,
            batch_size=pair_count,
            shuffle=False,
        )
        pair_rank_gaps = (
            np.asarray(rank_scores)[winner_idx] - np.asarray(rank_scores)[loser_idx]
        )
        pair_weights_tensor = torch.as_tensor(
            pair_weights,
            dtype=torch.float32,
            device=self.device,
        )

        cfg = self.finetune_cfg
        optimizer = torch.optim.Adam(self.agent.parameters(), lr=cfg.lr)
        accum_steps = int(cfg.accum_steps)
        num_sampled_timesteps = min(
            int(cfg.get("num_sampled_timesteps", cfg.timesteps)),
            int(cfg.timesteps),
        )
        max_grad_norm = float(cfg.get("max_grad_norm", 1.0))
        loss_names = (
            "preference_loss",
            "prior_deviation",
            "prior_penalty",
            "total_loss",
        )
        loop_sums = {name: 0.0 for name in loss_names}
        loop_timestep_count = 0
        pair_metric_sums = {
            "chosen_reward": 0.0,
            "rejected_reward": 0.0,
            "raw_margin": 0.0,
            "reward_margin": 0.0,
            "correct": 0.0,
        }
        pair_observation_count = 0

        self.prior.eval()
        kl_values = []
        for epoch in range(int(cfg.epochs)):
            self.agent.train()
            epoch_sums = {name: 0.0 for name in loss_names}
            epoch_kl_values = []
            timestep_count = 0
            for winner_batch, loser_batch in zip(winner_loader, loser_loader):
                winner_batch = winner_batch.to(self.device)
                loser_batch = loser_batch.to(self.device)
                sampled_timesteps = torch.randperm(int(cfg.timesteps))[
                    :num_sampled_timesteps
                ].sort().values
                optimizer.zero_grad(set_to_none=True)

                for step_index, timestep in enumerate(sampled_timesteps):
                    noised_winner = self.agent.add_noise(winner_batch, timestep.item())
                    noised_loser = self.agent.add_noise(loser_batch, timestep.item())
                    losses = self.agent.calc_dpo_loss(
                        noised_winner,
                        noised_loser,
                        self.prior,
                        beta=self.preference_beta,
                        prior_penalty_coef=self.prior_penalty_coef,
                        pair_weights=pair_weights_tensor,
                        return_pair_metrics=True,
                    )
                    non_finite = [
                        name for name in loss_names if not torch.isfinite(losses[name])
                    ]
                    if non_finite:
                        raise FloatingPointError(
                            "Non-finite formation-energy DPO components: "
                            + ", ".join(non_finite)
                        )
                    (losses["total_loss"] / accum_steps).backward()
                    for name in loss_names:
                        value = losses[name].detach().item()
                        epoch_sums[name] += value
                        loop_sums[name] += value
                    pair_metrics = losses["pair_metrics"]
                    observation_count = int(pair_metrics["reward_margin"].numel())
                    for name in pair_metric_sums:
                        pair_metric_sums[name] += float(
                            pair_metrics[name].float().sum().item()
                        )
                    pair_observation_count += observation_count
                    timestep_count += 1
                    loop_timestep_count += 1

                    if (step_index + 1) % accum_steps == 0:
                        kl_now = self._apply_param_kl()
                        if kl_now:
                            epoch_kl_values.append(kl_now)
                            kl_values.append(kl_now)
                        torch.nn.utils.clip_grad_norm_(
                            self.agent.parameters(),
                            max_grad_norm,
                        )
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)

                if timestep_count % accum_steps != 0:
                    kl_now = self._apply_param_kl()
                    if kl_now:
                        epoch_kl_values.append(kl_now)
                        kl_values.append(kl_now)
                    torch.nn.utils.clip_grad_norm_(self.agent.parameters(), max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

            logging.info(
                "Formation DPO epoch %d: preference_loss=%.6f "
                "prior_deviation=%.6f prior_penalty=%.6f total_loss=%.6f "
                "param_kl=%.4f param_kl_coef=%.3e "
                "pairs=%d timesteps=%d preference_beta=%.4f",
                epoch,
                epoch_sums["preference_loss"] / max(timestep_count, 1),
                epoch_sums["prior_deviation"] / max(timestep_count, 1),
                epoch_sums["prior_penalty"] / max(timestep_count, 1),
                epoch_sums["total_loss"] / max(timestep_count, 1),
                float(np.mean(epoch_kl_values)) if epoch_kl_values else 0.0,
                self.kl_coef,
                pair_count,
                timestep_count,
                self.preference_beta,
            )
            if self.kl_enabled and epoch_kl_values and self.kl_target > 0:
                epoch_kl = float(np.mean(epoch_kl_values))
                proposed = self.kl_coef * np.exp(
                    self.kl_adapt_rate * (epoch_kl / self.kl_target - 1.0)
                )
                # Asymmetric: tightening is free, loosening is bounded by the
                # floor so the anchor can never ratchet itself out of existence.
                if proposed < self.kl_coef:
                    proposed = max(proposed, self.kl_floor)
                self.kl_coef = float(
                    np.clip(proposed, self.kl_floor, self.kl_max_coef)
                )
                logging.debug(
                    "param_kl per-epoch: observed=%.3f target=%.3f coef=%.3e",
                    epoch_kl,
                    self.kl_target,
                    self.kl_coef,
                )

        kl_observed = float(np.mean(kl_values)) if kl_values else 0.0
        kl_coef_before = self.kl_coef
        weight_drift = param_drift_relative(self.agent, self.prior)
        if self.kl_enabled and kl_values and self.kl_target > 0:
            logging.info(
                "param_kl_adaptive: observed=%.4f target=%.4f coef %.3e -> %.3e "
                "relative_weight_drift=%.4f",
                kl_observed,
                self.kl_target,
                kl_coef_before,
                self.kl_coef,
                weight_drift,
            )
            with open(self.kl_state_path, "w") as f:
                json.dump(
                    {
                        "coef": self.kl_coef,
                        "kl_observed": kl_observed,
                        "target": self.kl_target,
                        "loop": int(getattr(self, "step", -1)),
                    },
                    f,
                    indent=2,
                )

        denominator = max(loop_timestep_count, 1)
        pair_denominator = max(pair_observation_count, 1)
        return {
            **{name: loop_sums[name] / denominator for name in loss_names},
            "preference_beta": self.preference_beta,
            "prior_penalty_coef": self.prior_penalty_coef,
            "param_kl": kl_observed,
            "param_kl_coef": kl_coef_before,
            "param_kl_coef_after": self.kl_coef,
            "param_kl_target": self.kl_target,
            "param_weight_drift": weight_drift,
            "dpo_pair_count": pair_count,
            "dpo_unused_structure_count": len(rank_scores) - 2 * pair_count,
            "dpo_pair_rank_gap_min": float(pair_rank_gaps.min()),
            "dpo_pair_rank_gap_mean": float(pair_rank_gaps.mean()),
            "dpo_pair_rank_gap_max": float(pair_rank_gaps.max()),
            "dpo_timestep_count": loop_timestep_count,
            "train_online_chosen_reward_mean": (
                pair_metric_sums["chosen_reward"] / pair_denominator
            ),
            "train_online_rejected_reward_mean": (
                pair_metric_sums["rejected_reward"] / pair_denominator
            ),
            "train_online_raw_margin_mean": (
                pair_metric_sums["raw_margin"] / pair_denominator
            ),
            "train_online_reward_margin_mean": (
                pair_metric_sums["reward_margin"] / pair_denominator
            ),
            "train_online_dpo_accuracy": (
                pair_metric_sums["correct"] / pair_denominator
            ),
        }
