from typing import Optional, TypeVar
from hydra.utils import instantiate
from omegaconf import DictConfig
import torch
from torch_scatter import scatter

from mattergen.diffusion.data.batched_data import BatchedData
from mattergen.diffusion.lightning_module import DiffusionLightningModule

from models.mattergen.dpo_utils import dpo_pair_loss
from models.mattergen.loss import SampleLoss

T = TypeVar("T", bound=BatchedData)


class MatterGenModule(DiffusionLightningModule):
    """LightningModule for instantiating and training a MatterGen."""

    def __init__(
        self,
        diffusion_module,
        optimizer_partial=None,
        scheduler_partials=None,
    ):
        """_summary_

        Args:
            diffusion_module: The diffusion module to use.
            optimizer_partial: Used to instantiate optimizer.
            scheduler_partials: used to instantiate learning rate schedulers
        """
        super().__init__(
            diffusion_module=diffusion_module,
            optimizer_partial=optimizer_partial,
            scheduler_partials=scheduler_partials,
        )
        self.sample_loss_fn = SampleLoss()

    def ft_step(self, batch: T):
        batch = self.diffusion_module.pre_corruption_fn(batch)
        noisy_batch, t = self.diffusion_module._corrupt_batch(batch)
        score_model_output = self.diffusion_module.model(noisy_batch, t)

        loss, metrics = self.diffusion_module.loss_fn(
            multi_corruption=self.diffusion_module.corruption,
            batch=batch,
            noisy_batch=noisy_batch,
            score_model_output=score_model_output,
            t=t,
        )
        assert loss.numel() == 1
        return loss, metrics

    def add_noise(self, batch: T, timestep: int):
        batch = self.diffusion_module.pre_corruption_fn(batch)
        max_t = self.diffusion_module.corruption.T
        device = self.diffusion_module._get_device(batch)
        N = 1000
        time_list = torch.linspace(
            max_t, 1 / N, N, device=device,
        )
        t = torch.full(
            (batch.get_batch_size(),),
            time_list[timestep],
            device=device,
        )
        noisy_batch = self.diffusion_module.corruption.sample_marginal(batch, t)
        return noisy_batch, batch , t

    def calc_kl_reg(self, agent_pred, prior_pred, batch):
        (pred_x, pred_l, pred_t) = (
            agent_pred["pos"],
            agent_pred["cell"],
            agent_pred["atomic_numbers"],
        )
        (pred_x_p, pred_l_p, pred_t_p) = (
            prior_pred["pos"].detach(),
            prior_pred["cell"].detach(),
            prior_pred["atomic_numbers"].detach(),
        )
        batch_idx = batch.get_batch_idx("pos")

        kl_term0 = torch.pow((pred_l - pred_l_p), 2).mean(dim=(1,2))
        x_ap = torch.pow((pred_x - pred_x_p), 2).mean(dim=1)
        kl_term1 = scatter(x_ap, batch_idx, dim=0, reduce='mean')
        t_ap = torch.pow((pred_t - pred_t_p), 2).mean(dim=1)
        kl_term2 = scatter(t_ap, batch_idx, dim=0, reduce='mean')
        kl_term = kl_term0 + kl_term1 + kl_term2
        return kl_term

    def calc_dpo_loss(
        self,
        noised_input_winner,
        noised_input_loser,
        prior_model,
        beta: float = 0.05,
        prior_penalty_coef: float = 0.05,
        pair_weights=None,
        return_pair_metrics: bool = False,
    ):
        """Compute preference and explicit prior-deviation loss components."""
        if prior_penalty_coef < 0:
            raise ValueError("prior_penalty_coef must be non-negative")

        noisy_w, batch_w, timestep_w = noised_input_winner
        noisy_l, batch_l, timestep_l = noised_input_loser

        agent_w = self.diffusion_module.model(noisy_w, timestep_w)
        agent_l = self.diffusion_module.model(noisy_l, timestep_l)
        with torch.no_grad():
            prior_w = prior_model.diffusion_module.model(noisy_w, timestep_w)
            prior_l = prior_model.diffusion_module.model(noisy_l, timestep_l)

        def loss_per_sample(prediction, noisy_batch, clean_batch, timestep):
            loss, _ = self.sample_loss_fn(
                multi_corruption=self.diffusion_module.corruption,
                batch=clean_batch,
                noisy_batch=noisy_batch,
                score_model_output=prediction,
                t=timestep,
            )
            return loss

        agent_loss_w = loss_per_sample(agent_w, noisy_w, batch_w, timestep_w)
        agent_loss_l = loss_per_sample(agent_l, noisy_l, batch_l, timestep_l)
        with torch.no_grad():
            prior_loss_w = loss_per_sample(prior_w, noisy_w, batch_w, timestep_w)
            prior_loss_l = loss_per_sample(prior_l, noisy_l, batch_l, timestep_l)

        implicit_winner = prior_loss_w - agent_loss_w
        implicit_loser = prior_loss_l - agent_loss_l
        preference_loss = dpo_pair_loss(
            implicit_winner,
            implicit_loser,
            beta=beta,
            pair_weights=pair_weights,
        )
        winner_deviation = self.calc_kl_reg(agent_w, prior_w, batch_w).mean()
        loser_deviation = self.calc_kl_reg(agent_l, prior_l, batch_l).mean()
        prior_deviation = 0.5 * (winner_deviation + loser_deviation)
        if prior_penalty_coef > 0:
            prior_penalty = prior_penalty_coef * prior_deviation
        else:
            # Monitor only: keep the output-space deviation in the logs without
            # letting it backpropagate (the anchor now lives in parameter space).
            prior_deviation = prior_deviation.detach()
            prior_penalty = prior_deviation * 0.0
        total_loss = preference_loss + prior_penalty
        result = {
            "total_loss": total_loss,
            "preference_loss": preference_loss,
            "prior_deviation": prior_deviation,
            "prior_penalty": prior_penalty,
        }
        if return_pair_metrics:
            chosen_reward = beta * implicit_winner.detach()
            rejected_reward = beta * implicit_loser.detach()
            reward_margin = chosen_reward - rejected_reward
            result["pair_metrics"] = {
                "chosen_reward": chosen_reward,
                "rejected_reward": rejected_reward,
                "raw_margin": (implicit_winner - implicit_loser).detach(),
                "reward_margin": reward_margin,
                "correct": (reward_margin > 0).detach(),
            }
        return result

    @classmethod
    def load_from_checkpoint_and_config(
        cls,
        checkpoint_path: str,
        config: DictConfig,
        map_location: Optional[str] = None,
        strict: bool = True,
    ) -> tuple[DiffusionLightningModule, torch.nn.modules.module._IncompatibleKeys]:
        """Load model from checkpoint, but instead of using the config stored in the checkpoint,
        use the config passed in as an argument. This is useful when, e.g., an unused argument was
        removed in the code but is still present in the checkpoint config."""
        checkpoint = torch.load(checkpoint_path, map_location=map_location)
        config._target_ = "models.mattergen.pl_module.MatterGenModule"

        lightning_module = instantiate(config)
        lightning_module.config = config
        # assert isinstance(lightning_module, cls)

        # Restore state of the DiffusionLightningModule.
        result = lightning_module.load_state_dict(checkpoint["state_dict"], strict=strict)

        return lightning_module, result
