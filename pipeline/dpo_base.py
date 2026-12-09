"""Sampling / saving helpers shared by the diffusion-DPO pipeline.

This is the trimmed down common part of the original MatInvent pipeline: only
the pieces the formation-energy DPO trainer needs (agent + frozen prior,
generate -> validity filter -> MLIP filter -> save) are kept. The policy
gradient objectives of MatInvent are intentionally not part of this repository.
"""

import logging
import os
import time

from omegaconf import DictConfig

from pipeline.base import ReinL
from pipeline.filters import invalid_filter, CompositionFilter
from pipeline.utils.save import save_structures
from pipeline.utils.logger import Logger
from rewards.reward import Reward
from models.suite.base import ModelSuite


class DPOBase(ReinL):
    def __init__(
        self,
        rl_epoch: int,
        model_suite: ModelSuite,
        reward: Reward,
        sample_cfg: DictConfig,
        finetune_cfg: DictConfig,
        save_dir: str,
        save_freq: int = 20,
        start_loop: int = 0,
        device: str = None,
        logger: Logger = None,
        **kwargs,
    ) -> None:
        super().__init__(
            rl_epoch=rl_epoch,
            model_suite=model_suite,
            reward=reward,
            sample_cfg=sample_cfg,
            finetune_cfg=finetune_cfg,
            save_dir=save_dir,
            save_freq=save_freq,
            start_loop=start_loop,
            device=device,
            logger=logger,
            **kwargs,
        )

        # optional composition constraint (required / excluded elements)
        if self.sample_cfg.get('comp_filter'):
            self.comp_filter = CompositionFilter(**self.sample_cfg.comp_filter)
        else:
            self.comp_filter = None

        self.load_model()

    def load_model(self):
        """Load the trainable agent and the frozen reference (prior) policy."""
        self.agent = self.model_suite.load_model()
        self.prior = self.model_suite.load_prior_model()

        for param in self.agent.parameters():
            param.requires_grad = True
        for param in self.prior.parameters():
            param.requires_grad = False
        self.agent.to(self.device)
        self.prior.to(self.device)

    def sample_step(self):
        """Generate one chunk of crystals and apply all pre-scoring filters."""
        sample_data, sample_struc = self.sampler.generate(
            model=self.agent, **self.sample_cfg,
        )
        sample_metrics = {'sample_raw_count': len(sample_struc)}
        logging.info(f'Sample counts: raw={len(sample_struc)}')

        # chemical validity (SMACT + lattice size)
        sample_data, sample_struc = invalid_filter(sample_data, sample_struc)
        sample_metrics['sample_invalid_filter_count'] = len(sample_struc)
        logging.info(f'Sample counts: invalid_filter={len(sample_struc)}')

        if self.comp_filter is not None:
            sample_data, sample_struc = self.comp_filter(
                sample_data, sample_struc,
            )
        sample_metrics['sample_comp_filter_count'] = len(sample_struc)
        logging.info(f'Sample counts: comp_filter={len(sample_struc)}')

        if len(sample_struc) == 0:
            sample_metrics['sample_filter_count'] = 0
            sample_metrics['sample_eval_count'] = 0
            return sample_data, sample_struc, None, sample_metrics

        valid_xyz_path = save_structures(
            structures=sample_struc,
            save_dir=self.sample_dir,
            filename=f'step_{self.step:0>4d}_valid.extxyz',
        )

        # MLIP relaxation, if requested by the sample config
        if self.sample_cfg.get('mlip_opt'):
            mlip_opt = self.sample_cfg.mlip_opt
            sample_struc, energies = mlip_opt(sample_struc, valid_xyz_path)
        else:
            energies = None

        # validity / novelty / uniqueness / stability filter
        metrics = {}
        if self.sample_cfg.get('filter'):
            filter_fn = self.sample_cfg.filter
            sample_data, sample_struc, metrics = filter_fn(
                sample_data, sample_struc, energies,
            )
            logging.info(f'Number of filtered samples: {len(sample_struc)}')
        sample_metrics.update(metrics)
        sample_metrics['sample_filter_count'] = len(sample_struc)
        logging.info(f'Sample counts: opt_filter={len(sample_struc)}')

        if metrics:
            log_str = [f'{k}: {v:.6f}' for k, v in metrics.items()]
            logging.info(', '.join(log_str))

        # cap the number of structures that get scored
        if self.sample_cfg.get('max_num'):
            max_num = self.sample_cfg.max_num
            if len(sample_struc) > max_num:
                sample_data = sample_data[:max_num]
                sample_struc = sample_struc[:max_num]
        sample_metrics['sample_eval_count'] = len(sample_struc)
        logging.info(f'Sample counts: eval={len(sample_struc)}')

        eval_xyz_path = save_structures(
            structures=sample_struc,
            save_dir=self.sample_dir,
            filename=f'step_{self.step:0>4d}_eval.extxyz',
        )

        return sample_data, sample_struc, eval_xyz_path, sample_metrics

    def run_rl(self):
        logging.info('*****   DPO LOOP START   *****')
        start_time = time.time()

        for step in range(self.start_loop, self.rl_epoch):
            self.step = step
            self.rl_step()
            if (step + 1) % self.save_freq == 0:
                ckpt_dir = os.path.join(self.models_dir, f'loop_{step:0>4d}')
                self.model_suite.save_model(self.agent, ckpt_dir)
                logging.info(f'Checkpoint saved: {ckpt_dir}')

        ckpt_dir = os.path.join(self.models_dir, 'final')
        self.model_suite.save_model(self.agent, ckpt_dir)

        logging.info('*****   DPO LOOP END   *****')
        logging.info(
            'Total time taken: {} s.'.format(int(time.time() - start_time))
        )
