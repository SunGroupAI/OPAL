# Usage & Implementation Notes

Environment setup, launch commands, code layout and hyper-parameter reference
for the formation-energy Online Diffusion-DPO pipeline. The project overview is
in the repository [README](../README.md).

This release contains the core of that work: the rank-supervised DPO pipeline,
the MatterGen model wrapper, the ALIGNN formation-energy reward, the configs and
the launch scripts. It intentionally omits the inherited policy-gradient RL
pipeline, alternative reward calculators and ablations.

## Method

**1. Rank, not value.** ALIGNN predicts `formation_energy` for every filtered
crystal. Scalar values are not used as rewards; each loop converts the batch into
batch-local rank scores by distance to a target energy,

```
score_i = 1 - rank(|E_i - E_target|) / (N - 1)      in [0, 1]
```

and pairs the best half against the worst half (`pair_max_count`, `pair_tie_tolerance`).
Pair weights are the rank gaps normalized to mean 1.

**2. DPO on the denoising loss.** For every pair and every sampled diffusion
timestep, the mattergen `SampleLoss` (which correctly handles the mixed targets
`score_times_std` for pos/cell and `logits` for atomic numbers) acts as the
implicit log-probability:

```
L_pref = -log sigmoid( beta * [ (L_ref(x_w) - L_theta(x_w)) - (L_ref(x_l) - L_theta(x_l)) ] )
```

weighted by the rank gaps, computed against a frozen copy of the pretrained model.

**3. Two anchors against reward hacking.**
- *Output-space* anchor: `prior_penalty_coef * ||pred_theta - pred_prior||^2` on
  the same batch (can be set to `0` for monitor-only).
- *Parameter-space* anchor (`param_kl`): a timestep-free KL between agent and
  prior weights, with a coefficient adapted per epoch against a target KL and a
  non-ratcheting floor. Two consecutive loops with a filter yield below
  `collapse_yield` skip the update and boost the coefficient (collapse guardrail).

**4. Timestep subsampling.** `num_sampled_timesteps` of `timesteps` are drawn per
update, making one DPO epoch ~5x cheaper than using the full chain.

**5. Optional fixed-pool evaluation.** `FixedDPOEvaluator` repeatedly measures
DPO accuracy / reward margin on one immutable, structure-disjoint pair pool with
stratified timesteps and fixed noise seeds, and reports Wilson / bootstrap
confidence intervals stratified by pair difficulty.

## Layout

```
main.py                          # hydra entrypoint
configs/
  base.yaml                      # global paths, sampling defaults, defaults list
  model/mattergen.yaml           # MatterGenSuite: model / prior checkpoint paths
  reward/formation_energy.yaml   # ALIGNN formation-energy reward
  pipeline/dpo_formation_energy.yaml                      # base DPO loop
  pipeline/dpo_formation_energy_online_eval.yaml          # DPO + fixed-pool eval
  pipeline/dpo_formation_energy_online_eval_retry3.yaml   # resume + param_kl variant
  logger/csv.yaml
models/
  mattergen/pl_module.py         # add_noise, calc_dpo_loss, calc_kl_reg
  mattergen/dpo_utils.py         # dpo_pair_loss, weighted_pair_mean, param_kl, drift
  mattergen/loss.py              # SampleLoss (mixed prediction targets)
  mattergen/sample.py            # MatterGenSampler (DDIM / PC sampler wrapper)
  mattergen/dataset.py           # ChemGraph -> torch dataset for finetuning
  suite/mattergen.py             # load / sample / dataloader / save
pipeline/
  base.py                        # ReinL: run-loop scaffolding + reward_step
  dpo_base.py                    # agent+prior loading, generate -> filter -> save
  dpo_formation_energy.py        # DPOFormationEnergy: rank pairs, DPO ft_step, KL control
  filters/opt_filter.py          # validity / novel / unique / stable filter
  filters/comp_filter.py         # required / excluded element filter
  utils/formation_rank_pairs.py  # target-distance ranks + mirrored pair construction
  utils/dpo_monitor.py           # fixed-pool DPO evaluation
  utils/logger.py, utils/save.py
memory/ltm.py                    # long-term memory of generated crystals
rewards/reward.py                # property scaling / reduce
rewards/calculators/alignn/      # ALIGNN formation-energy predictor
scripts/                         # SLURM + local launch scripts
```

## Setup

```bash
# 1. python environment
conda env create -f env.yml && conda activate opal
#    or: python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt

# 2. MatterGen (pinned commit used by this work)
git clone https://github.com/microsoft/mattergen.git
cd mattergen && git checkout 5bb2b397a36de85a8dc9583b7d1d6353989de72c
pip install -e . && cd ..
```

Data / weights needed at runtime:

| what | how |
| --- | --- |
| `mattergen_base` checkpoint | downloaded from the HuggingFace Hub when `model.model_path: null` |
| `MatterSim-v1.0.0-5M.pth` | `potential_load_path`, used by the relaxation filter |
| `reference_MP2020correction.gz` | `reference_path`, used by the stability filter (`null` -> HF download) |
| ALIGNN `mp_e_form_alignn` weights | fetched automatically by `rewards/calculators/alignn/prediction.py` |

## Running

```bash
# SLURM
sbatch scripts/slurm_dpo_formation_energy.sh

# local, background
bash scripts/run_dpo_formation_energy.sh

# manual
python -u main.py \
    expname=dpo_eform \
    pipeline=dpo_formation_energy \
    model=mattergen \
    model.model_path=/path/to/checkpoints/loop_0029 \
    model.prior_model_path=/path/to/checkpoints/mattergen_base \
    reward=formation_energy \
    logger=csv \
    device=cuda \
    potential_load_path=/path/to/MatterSim-v1.0.0-5M.pth
```

Outputs land in `${results_dir}/${expname}` (Hydra run dir): `samples/*.extxyz`,
`samples/long_term_memory.csv`, `metrics.csv`, `models/loop_XXXX/{last.ckpt,config.yaml}`,
and — for the `online_eval` pipelines — `eval_metrics/loop_XXXX_*.{json,csv}`.
`param_kl_state.json` persists the adaptive KL coefficient across resumes.

Key knobs:

| parameter | meaning |
| --- | --- |
| `preference_beta` | DPO temperature on the implicit reward |
| `target_formation_energy` | centre of the rank score; moving it changes what "better" means |
| `prior_penalty_coef` | output-space anchor weight (`0` = monitor only) |
| `param_kl.*` | parameter-space anchor: target KL, adaptation rate, floor, collapse guardrail |
| `finetune_cfg.num_sampled_timesteps` | diffusion timesteps used per DPO epoch |
| `pair_max_count` | pairs per loop (`null` = N/2) |

## License

MIT — see `LICENSE`. OPAL (the DPO pipeline, evaluation harness, configs and
scripts) is Copyright (c) 2026 SunGroupAI; the scaffolding it builds on is
derived from [MatInvent](https://arxiv.org/abs/2511.03112),
Copyright (c) 2025 Junwu Chen, LIAC, EPFL.

Third-party attribution is collected in `NOTICE`:

- `models/mattergen/{dataset,loss}.py` are adapted from
  [Microsoft MatterGen](https://github.com/microsoft/mattergen) (MIT).
  `models/mattergen/sample.py` imports MatterGen's sampler internals instead of
  copying them.
- `mattergen`, `alignn`, `mattersim`, `pymatgen`, `SMACT`, PyG/DGL and the
  pretrained weights are runtime dependencies, not distributed here; each is
  governed by its own upstream license.
