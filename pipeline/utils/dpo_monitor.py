"""Fixed-pool monitoring utilities for diffusion DPO."""

from __future__ import annotations

from contextlib import contextmanager
import csv
import hashlib
import json
from math import sqrt
import os
from pathlib import Path
import random
import time

import ase.io
import numpy as np
import torch

from mattergen.common.data.chemgraph import ChemGraph


def stratified_timesteps(*, total_timesteps: int, count: int, seed: int) -> np.ndarray:
    if total_timesteps <= 0:
        raise ValueError("total_timesteps must be positive")
    if count <= 0 or count > total_timesteps:
        raise ValueError("count must lie in [1, total_timesteps]")
    edges = np.linspace(0, total_timesteps, count + 1, dtype=int)
    rng = np.random.default_rng(seed)
    selected = np.asarray(
        [rng.integers(edges[index], edges[index + 1]) for index in range(count)],
        dtype=int,
    )
    selected.sort()
    if np.unique(selected).size != count:
        raise RuntimeError("Stratified timestep selection produced duplicates")
    return selected


@contextmanager
def preserve_rng_state():
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atoms_to_chemgraph(atoms) -> ChemGraph:
    count = len(atoms)
    return ChemGraph(
        atomic_numbers=torch.as_tensor(atoms.numbers, dtype=torch.long),
        pos=torch.as_tensor(
            atoms.get_scaled_positions(wrap=True), dtype=torch.float32
        ),
        cell=torch.as_tensor(atoms.cell.array, dtype=torch.float32).unsqueeze(0),
        num_atoms=torch.tensor(count, dtype=torch.long),
        num_nodes=count,
    )


def validate_pair_rows(
    rows: list[dict[str, object]],
    *,
    expected_pair_count: int,
    structure_count: int,
) -> list[dict[str, object]]:
    if len(rows) != expected_pair_count:
        raise ValueError(
            f"Expected {expected_pair_count} eval pairs, found {len(rows)}"
        )
    pair_ids = [int(row["pair_id"]) for row in rows]
    if len(set(pair_ids)) != len(pair_ids):
        raise ValueError("Pair IDs are not unique")
    frames = [
        int(row[key])
        for row in rows
        for key in ("winner_frame", "loser_frame")
    ]
    if len(set(frames)) != len(frames):
        raise ValueError("Pair manifest is not structure-disjoint")
    if min(frames, default=0) < 0 or max(frames, default=-1) >= structure_count:
        raise ValueError("Pair manifest references a missing structure frame")
    if any(float(row["score_gap"]) <= 0 for row in rows):
        raise ValueError("Pair manifest contains a non-positive score gap")
    if any(float(row["weight"]) <= 0 for row in rows):
        raise ValueError("Pair manifest contains a non-positive weight")
    return rows


def _wilson_interval(successes: int, total: int) -> tuple[float, float]:
    z = 1.959963984540054
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    half_width = (
        z
        * sqrt(
            proportion * (1.0 - proportion) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return max(0.0, center - half_width), min(1.0, center + half_width)


def _bootstrap_interval(
    values: np.ndarray, *, seed: int, resamples: int
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(resamples, len(values)))
    means = values[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def summarize_observations(
    chosen_rewards: np.ndarray,
    rejected_rewards: np.ndarray,
    *,
    pair_metadata: list[dict[str, object]],
    bootstrap_seed: int,
    bootstrap_resamples: int,
    beta: float = 1.0,
) -> tuple[dict[str, float | int], list[dict[str, object]]]:
    chosen = np.asarray(chosen_rewards, dtype=float)
    rejected = np.asarray(rejected_rewards, dtype=float)
    if chosen.shape != rejected.shape or chosen.ndim != 2:
        raise ValueError("chosen and rejected rewards must share [pair, observation] shape")
    if chosen.shape[0] != len(pair_metadata) or chosen.shape[1] == 0:
        raise ValueError("Observation shape does not match pair metadata")
    if not np.isfinite(chosen).all() or not np.isfinite(rejected).all():
        raise ValueError("DPO observations must be finite")

    if not np.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and positive")
    reward_margin = chosen - rejected
    raw_margin = reward_margin / beta
    chosen_mean = chosen.mean(axis=1)
    rejected_mean = rejected.mean(axis=1)
    raw_margin_mean = raw_margin.mean(axis=1)
    reward_margin_mean = reward_margin.mean(axis=1)
    correct = reward_margin_mean > 0
    ties = reward_margin_mean == 0
    weights = np.asarray([float(row["weight"]) for row in pair_metadata])
    weight_sum = weights.sum()
    accuracy_low, accuracy_high = _wilson_interval(int(correct.sum()), len(correct))
    margin_low, margin_high = _bootstrap_interval(
        reward_margin_mean,
        seed=bootstrap_seed,
        resamples=bootstrap_resamples,
    )

    summary: dict[str, float | int] = {
        "eval_pair_count": len(pair_metadata),
        "eval_observations_per_pair": chosen.shape[1],
        "eval_total_pair_observations": int(chosen.size),
        "eval_chosen_reward_mean": float(chosen_mean.mean()),
        "eval_rejected_reward_mean": float(rejected_mean.mean()),
        "eval_raw_margin_mean": float(raw_margin_mean.mean()),
        "eval_reward_margin_mean": float(reward_margin_mean.mean()),
        "eval_reward_margin_median": float(np.median(reward_margin_mean)),
        "eval_reward_margin_std": float(reward_margin_mean.std(ddof=1)),
        "eval_reward_margin_p10": float(np.quantile(reward_margin_mean, 0.10)),
        "eval_reward_margin_p90": float(np.quantile(reward_margin_mean, 0.90)),
        "eval_reward_margin_ci95_low": margin_low,
        "eval_reward_margin_ci95_high": margin_high,
        "eval_dpo_accuracy": float(correct.mean()),
        "eval_dpo_accuracy_ci95_low": accuracy_low,
        "eval_dpo_accuracy_ci95_high": accuracy_high,
        "eval_observation_accuracy": float((reward_margin > 0).mean()),
        "eval_tie_rate": float(ties.mean()),
        "eval_weighted_dpo_accuracy": float((weights * correct).sum() / weight_sum),
        "eval_weighted_reward_margin_mean": float(
            (weights * reward_margin_mean).sum() / weight_sum
        ),
        "eval_objective_compatible_loss": float(
            np.logaddexp(0.0, -reward_margin_mean).mean()
        ),
    }
    difficulties = np.asarray([str(row["difficulty"]) for row in pair_metadata])
    for difficulty in ("hard", "medium", "easy"):
        mask = difficulties == difficulty
        summary[f"eval_{difficulty}_accuracy"] = (
            float(correct[mask].mean()) if mask.any() else float("nan")
        )
        summary[f"eval_{difficulty}_reward_margin_mean"] = (
            float(reward_margin_mean[mask].mean()) if mask.any() else float("nan")
        )

    pair_rows = []
    for index, metadata in enumerate(pair_metadata):
        row = dict(metadata)
        row.update(
            observation_count=chosen.shape[1],
            chosen_reward_mean=float(chosen_mean[index]),
            rejected_reward_mean=float(rejected_mean[index]),
            raw_margin_mean=float(raw_margin_mean[index]),
            raw_margin_std=float(raw_margin[index].std(ddof=1))
            if chosen.shape[1] > 1
            else 0.0,
            reward_margin_mean=float(reward_margin_mean[index]),
            observation_accuracy=float((reward_margin[index] > 0).mean()),
            observation_tie_rate=float((reward_margin[index] == 0).mean()),
            pair_correct=bool(correct[index]),
        )
        pair_rows.append(row)
    return summary, pair_rows


def write_loop_result(
    *,
    save_dir: str | Path,
    output_subdir: str,
    loop: int,
    summary: dict[str, object],
    pair_rows: list[dict[str, object]],
) -> tuple[Path, Path]:
    output_dir = Path(save_dir) / output_subdir
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / f"loop_{loop:04d}_summary.json"
    pairs_path = output_dir / f"loop_{loop:04d}_pairs.csv"
    summary_tmp = summary_path.with_suffix(".json.tmp")
    pairs_tmp = pairs_path.with_suffix(".csv.tmp")
    summary_tmp.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    with pairs_tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pair_rows[0]))
        writer.writeheader()
        writer.writerows(pair_rows)
    os.replace(summary_tmp, summary_path)
    os.replace(pairs_tmp, pairs_path)
    return summary_path, pairs_path


class FixedDPOEvaluator:
    """Evaluate an in-memory policy on one immutable, disjoint pair pool."""

    def __init__(self, *, model_suite, eval_cfg, device, beta: float):
        self.model_suite = model_suite
        self.eval_cfg = eval_cfg
        self.device = torch.device(device)
        self.beta = float(beta)
        manifest_path = Path(eval_cfg.pair_manifest)
        structures_path = Path(eval_cfg.structures)
        with manifest_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        atoms = ase.io.read(str(structures_path), index=":", format="extxyz")
        self.rows = validate_pair_rows(
            rows,
            expected_pair_count=int(eval_cfg.expected_pair_count),
            structure_count=len(atoms),
        )
        self.winners = [
            _atoms_to_chemgraph(atoms[int(row["winner_frame"])]) for row in self.rows
        ]
        self.losers = [
            _atoms_to_chemgraph(atoms[int(row["loser_frame"])]) for row in self.rows
        ]
        self.timesteps = stratified_timesteps(
            total_timesteps=int(eval_cfg.total_timesteps),
            count=int(eval_cfg.timestep_count),
            seed=int(eval_cfg.timestep_seed),
        )
        self.noise_seed_count = int(eval_cfg.noise_seed_count)
        self.noise_seed_base = int(eval_cfg.noise_seed_base)
        self.batch_pairs = int(eval_cfg.batch_pairs)
        if self.noise_seed_count <= 0 or self.batch_pairs <= 0:
            raise ValueError("noise_seed_count and batch_pairs must be positive")
        self.manifest_sha256 = _sha256(manifest_path)
        self.structures_sha256 = _sha256(structures_path)

    @staticmethod
    def _set_seed(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def evaluate(self, *, agent, prior, loop: int):
        started = time.time()
        observation_count = len(self.timesteps) * self.noise_seed_count
        chosen = np.empty((len(self.rows), observation_count), dtype=float)
        rejected = np.empty_like(chosen)
        agent_was_training = agent.training
        prior_was_training = prior.training
        try:
            with preserve_rng_state(), torch.inference_mode():
                agent.eval()
                prior.eval()
                for start in range(0, len(self.rows), self.batch_pairs):
                    stop = min(start + self.batch_pairs, len(self.rows))
                    winner_batch = next(
                        iter(
                            self.model_suite.get_dataloader(
                                self.winners[start:stop],
                                rewards=None,
                                batch_size=stop - start,
                                shuffle=False,
                            )
                        )
                    ).to(self.device)
                    loser_batch = next(
                        iter(
                            self.model_suite.get_dataloader(
                                self.losers[start:stop],
                                rewards=None,
                                batch_size=stop - start,
                                shuffle=False,
                            )
                        )
                    ).to(self.device)
                    column = 0
                    for timestep in self.timesteps:
                        for noise_index in range(self.noise_seed_count):
                            seed = (
                                self.noise_seed_base
                                + int(timestep) * 10_007
                                + noise_index
                                + start * 1_000_003
                            )
                            self._set_seed(seed)
                            output = agent.calc_dpo_loss(
                                agent.add_noise(winner_batch, int(timestep)),
                                agent.add_noise(loser_batch, int(timestep)),
                                prior,
                                beta=self.beta,
                                prior_penalty_coef=0.0,
                                pair_weights=None,
                                return_pair_metrics=True,
                            )
                            metrics = output["pair_metrics"]
                            chosen[start:stop, column] = (
                                metrics["chosen_reward"].float().cpu().numpy()
                            )
                            rejected[start:stop, column] = (
                                metrics["rejected_reward"].float().cpu().numpy()
                            )
                            column += 1
        finally:
            agent.train(agent_was_training)
            prior.train(prior_was_training)

        summary, pair_rows = summarize_observations(
            chosen,
            rejected,
            pair_metadata=self.rows,
            bootstrap_seed=int(self.eval_cfg.bootstrap_seed),
            bootstrap_resamples=int(self.eval_cfg.bootstrap_resamples),
            beta=self.beta,
        )
        summary.update(
            eval_timestep_count=len(self.timesteps),
            eval_noise_seed_count=self.noise_seed_count,
            eval_manifest_sha256=self.manifest_sha256,
            eval_structures_sha256=self.structures_sha256,
            eval_seconds=float(time.time() - started),
        )
        return summary, pair_rows

    def write_loop_result(self, *, save_dir, loop, summary, pair_rows):
        return write_loop_result(
            save_dir=save_dir,
            output_subdir=str(self.eval_cfg.output_subdir),
            loop=loop,
            summary=summary,
            pair_rows=pair_rows,
        )
