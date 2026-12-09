from typing import List
import numpy as np
import pandas as pd
from pymatgen.core.structure import Structure


class LongTimeMem:
    """Long-term memory holding every crystal generated so far.

    Stores, per generated structure: the pymatgen Structure, its reduced
    composition, the element combination, the loop reward/rank score and the
    RL step. It is dumped to CSV at every loop so a run can be audited offline.
    """

    def __init__(self) -> None:
        self.memory = pd.DataFrame(
            columns=["struc", "comp", "ele_comb", "reward", "RL_step"]
        )
        self.unique_comps = []

    def extend(
        self, strucs: List[Structure], rewards: np.ndarray, step: int
    ) -> None:
        comps = [s.composition.reduced_formula for s in strucs]
        steps = [step for _ in strucs]
        ele_comb = []
        for s in strucs:
            elements = set(str(e) for e in s.species)
            ele_comb.append(tuple(sorted(elements)))

        df_sample = pd.DataFrame.from_dict({
            "struc": strucs,
            "comp": comps,
            "ele_comb": ele_comb,
            "reward": rewards,
            "RL_step": steps,
        })
        if len(self.memory) > 0:
            self.memory = pd.concat([self.memory, df_sample])
        else:
            self.memory = df_sample
        self.unique_comps = self.memory["comp"].unique()

    def save(self, save_path: str) -> None:
        df = self.memory.copy()
        df["cif"] = [s.to(fmt="cif") for s in df["struc"].values]
        df.to_csv(save_path, index=False, quoting=1)

    def __len__(self) -> int:
        return len(self.memory)
