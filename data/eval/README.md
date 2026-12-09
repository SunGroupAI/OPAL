# Fixed evaluation pool for diffusion DPO

The `dpo_formation_energy_online_eval*` pipelines evaluate every `every_n_loops`
loops on an immutable, structure-disjoint pair pool. Two files are required
(override their paths with `pipeline.eval_cfg.structures` and
`pipeline.eval_cfg.pair_manifest`):

## `generated_crystals.extxyz`

A plain `extxyz` trajectory of generated crystals. Frame indices are referenced
by the manifest and must stay stable across runs.

## `pair_manifest.csv`

One row per evaluation pair:

| column | meaning |
| --- | --- |
| `pair_id` | unique integer pair identifier |
| `winner_frame` | 0-based frame index in `generated_crystals.extxyz` |
| `loser_frame` | 0-based frame index, must not be used by any other pair |
| `score_gap` | strictly positive formation-energy gap of the pair |
| `weight` | strictly positive importance weight of the pair |
| `difficulty` | `hard`, `medium` or `easy` (used for the per-stratum metrics) |

The number of rows must equal `pipeline.eval_cfg.expected_pair_count` (256 by
default), winner and loser frames must be disjoint across the whole manifest,
and `score_gap`/`weight` must be strictly positive. Both file hashes are written
into each loop summary so a run can be checked against the exact pool it used.

Evaluation writes `eval_metrics/loop_XXXX_summary.json` and
`eval_metrics/loop_XXXX_pairs.csv` into the Hydra run directory.
