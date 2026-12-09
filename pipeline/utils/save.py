import os

import ase.io
from pymatgen.io.ase import AseAtomsAdaptor


def save_structures(structures, save_dir, filename):
    """Save pymatgen structures to an extxyz file and return its path."""
    ase_atoms = [AseAtomsAdaptor.get_atoms(s) for s in structures]
    save_path = os.path.join(save_dir, filename)
    try:
        ase.io.write(save_path, ase_atoms, format="extxyz")
        return save_path
    except IOError as e:
        print(f"Got error {e} writing the generated structures to disk.")
