import io
import contextlib
import logging
import multiprocessing as mp
import signal
from typing import List, Literal
import numpy as np
from numpy.typing import NDArray
from pymatgen.core.structure import Structure
from omegaconf import OmegaConf
from huggingface_hub import hf_hub_download
import torch


from mattergen.evaluation.reference.reference_dataset_serializer import LMDBGZSerializer
from mattergen.evaluation.metrics.evaluator import MetricsEvaluator
from mattergen.evaluation.metrics.structure import structure_validity, is_smact_valid
from mattergen.evaluation.utils.structure_matcher import (
    DefaultDisorderedStructureMatcher,
    DefaultOrderedStructureMatcher,
)

METRIC_LIST = [
    "validity", "novel", "unique", "stable", "synthesizable",
]

logger = logging.getLogger(__name__)


class RelaxationTimeout(RuntimeError):
    """Raised when MatterSim batch relaxation does not converge in time."""


def _relax_inprocess(structures, device, potential_load_path, fmax):
    from mattergen.evaluation.utils.relaxation import relax_structures as _relax

    return _relax(
        structures,
        device=device,
        potential_load_path=potential_load_path,
        fmax=fmax,
    )


class _RelaxTimeout(Exception):
    pass


def _alarm_handler(signum, frame):  # noqa: ARG001
    raise _RelaxTimeout()


@contextlib.contextmanager
def time_limit(seconds: float):
    """SIGALRM-based wall-clock limit for the in-process relaxation loop."""
    previous = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, max(float(seconds), 1.0))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def relax_with_timeout(
    structures,
    device,
    potential_load_path,
    timeout_s: float = 240.0,
    fmax: float = 0.1,
):
    """Relax with a wall-clock cap.

    ``BatchRelaxer`` loops until every structure reaches ``fmax`` and has no step
    cap, so one pathological sample can stall a loop for hours.  We keep the
    relaxation *in process* (a spawn child re-initialises CUDA and rebuilds the
    MatterSim graph, which was slower than the timeout itself) and interrupt it
    with SIGALRM: on timeout the batch is dropped for this loop.
    """
    for attempt, attempt_fmax in enumerate((fmax, max(fmax, 0.2))):
        try:
            with time_limit(timeout_s):
                return _relax_inprocess(
                    structures,
                    device=device,
                    potential_load_path=potential_load_path,
                    fmax=attempt_fmax,
                )
        except _RelaxTimeout:
            logger.warning(
                "MatterSim relaxation exceeded %.0fs (attempt %d, fmax=%.2f)",
                timeout_s,
                attempt + 1,
                attempt_fmax,
            )
            try:
                import torch

                torch.cuda.synchronize()
            except Exception:  # noqa: BLE001
                pass
    return None, None


_reference_cache = {}


def _load_reference(path: str | None = None):
    """Load reference dataset with caching to avoid repeated LMDB opens."""
    if path is None:
        path = hf_hub_download(
            repo_id="jwchen25/MatInvent",
            filename="reference_MP2020correction.gz",
        )
    if path not in _reference_cache:
        _reference_cache[path] = LMDBGZSerializer().deserialize(path)
    return _reference_cache[path]


def get_device(device: str | None = None):
    if device is None:
        if torch.cuda.is_available():
            device = 'cuda'
        elif torch.backends.mps.is_available():
            device = 'mps'
        else:
            device = 'cpu'
    return torch.device(device)


def parallel_run(func, args_list, num_workers: int = None):
    if num_workers is None:
        num_workers = mp.cpu_count()
    with mp.Pool(processes=num_workers) as pool:
        if isinstance(args_list[0], tuple):
            results = pool.starmap(func, args_list)
        else:
            results = pool.map(func, args_list)

    return results


def invalid_filter(sample_data, sample_struc, return_mask=False):
    valid_comp = parallel_run(structure_validity, sample_struc)
    valid_struc = parallel_run(is_smact_valid, sample_struc)
    valid_cell = [
        max(list(s.lattice.abc)) < 25 for s in sample_struc
    ]
    mask = np.array(valid_comp) & np.array(valid_struc) & np.array(valid_cell)
    filtered_data = [x for x, m in zip(sample_data, mask) if m]
    filtered_struc = [x for x, m in zip(sample_struc, mask) if m]

    if return_mask:
        return mask

    return filtered_data, filtered_struc


class OptFilter:
    def __init__(
        self,
        metrics: List[str],
        relax: bool = True,
        silent: bool = True,
        device: str | None = None,
        reference_path: str | None = None,
        potential_load_path: str = "mattersim-v1.0.0-5M.pth",
        structure_matcher: Literal["ordered", "disordered"] = "disordered",
        **kwargs,
    ) -> None:
        assert all(m in METRIC_LIST for m in metrics)
        self.metrics = metrics
        self.relax = relax
        self.silent = silent
        self.device = get_device(device)
        self.potential_load_path = potential_load_path
        self.structure_matcher = (
            DefaultDisorderedStructureMatcher()
            if structure_matcher == "disordered"
            else DefaultOrderedStructureMatcher()
        )
        self.cfg = OmegaConf.create(kwargs)
        self.relax_timeout = float(kwargs.get("relax_timeout", 240.0))
        self.relax_fmax = float(kwargs.get("relax_fmax", 0.1))
        self.reference = _load_reference(reference_path)

    def __call__(
        self,
        data_list: list,
        structures: list[Structure],
        energies: list[float] | None = None,
    ):
        data_list, structures = self.pre_filter_ehull(data_list, structures)
        if not structures:
            return [], [], {}

        if self.silent:
            buffer = io.StringIO()
            try:
                with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
                    mask, relaxed_struc, metrics = self.relax_and_filter(
                        structures, energies,
                    )
            except RelaxationTimeout as exc:
                logger.warning("%s; dropping this batch (%d structures)", exc, len(structures))
                return [], [], {"relax_timeout": 1.0, "n_structures": len(structures)}
        else:
            try:
                mask, relaxed_struc, metrics = self.relax_and_filter(
                    structures, energies,
                )
            except RelaxationTimeout as exc:
                logger.warning("%s; dropping this batch (%d structures)", exc, len(structures))
                return [], [], {"relax_timeout": 1.0, "n_structures": len(structures)}

        filtered_data = [x for x, m in zip(data_list, mask) if m]
        filtered_struc = [x for x, m in zip(relaxed_struc, mask) if m]
        return filtered_data, filtered_struc, metrics

    def pre_filter_ehull(
        self,
        data_list: list,
        structures: list[Structure],
    ):
        uni_element_set = set()
        for s in structures:
            uni_element_set.update([str(el) for el in s.composition.elements])
        terminal_systems = uni_element_set
        ref_set = set(self.reference.entries_by_chemsys.keys())
        missing_terminals = list(terminal_systems - ref_set)
        terminals_in_reference = terminal_systems & ref_set
        missing_energy = [
            chemsys
            for chemsys in terminals_in_reference
            if all([np.isnan(e.energy) for e in self.reference.entries_by_chemsys[chemsys]])
        ]

        mask = []
        bad_elements = set(missing_terminals + missing_energy)
        for struc in structures:
            struc_element_set = set([str(e) for e in struc.composition.elements])
            if len(struc_element_set & bad_elements) > 0:
                mask.append(False)
            else:
                mask.append(True)

        filtered_data = [x for x, m in zip(data_list, mask) if m]
        filtered_struc = [x for x, m in zip(structures, mask) if m]
        return filtered_data, filtered_struc

    def relax_and_filter(
        self,
        structures: list[Structure],
        energies: list[float] | None = None,
    ):
        if self.relax and energies is None:
            relaxed_structures, energies = relax_with_timeout(
                structures,
                device=self.device,
                potential_load_path=self.potential_load_path,
                timeout_s=getattr(self, "relax_timeout", 240.0),
                fmax=getattr(self, "relax_fmax", 0.1),
            )
            if relaxed_structures is None:
                raise RelaxationTimeout(
                    "MatterSim relaxation did not converge within "
                    f"{getattr(self, 'relax_timeout', 240.0):.0f}s"
                )
        else:
            relaxed_structures = structures

        evaluator = MetricsEvaluator.from_structures_and_energies(
            structures=relaxed_structures,
            energies=energies,
            original_structures=structures,
            reference=self.reference,
            structure_matcher=self.structure_matcher,
        )

        metric_dict = evaluator.compute_metrics(
            metrics=evaluator.available_metrics,
        )

        mask_list = []
        if "validity" in self.metrics:
            valid_struc = parallel_run(structure_validity, relaxed_structures)
            valid_comp = parallel_run(is_smact_valid, relaxed_structures)
            valid_mask = np.array(valid_comp) & np.array(valid_struc)
            mask_list.append(valid_mask)

        if "novel" in self.metrics:
            mask_list.append(evaluator.is_novel)

        if "unique" in self.metrics:
            mask_list.append(evaluator.is_unique)

        if "stable" in self.metrics:
            mask_list.append(evaluator.is_stable)

        if "synthesizable" in self.metrics:
            pass

        mask_all = np.logical_and.reduce(mask_list)
        return mask_all, relaxed_structures, metric_dict

    @staticmethod
    def get_slice(data: list, mask: NDArray) -> list:
        """Filters a list of data points based on a boolean mask."""
        assert len(data) == len(mask), "Data and mask must have the same length."
        return [x for x, m in zip(data, mask) if m]
