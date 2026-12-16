"""A MANUALIS eval-set definicioja a HITELES `corrected_slices` regiszterbol.

Csak azok a szeletek szamitanak megbizhato ground truthnak, amelyeket kezzel javitottak/reviewoltak.
A `corrected_slices` az EREDETI straightened-z koordinataban van (a segmentation.nii.gz z-indexe),
ugyanabban, mint a reviewed cache `valid_slice_indices.npy`-je. A manualis eval-set = a reviewed cache
tarolt szeletei METSZVE ezekkel a tartomanyokkal. Az auto (nem javitott) szeleteken NEM szamolunk
ground-truth alapu metrikat (azokon csak vizualis QC keszul).
"""
from __future__ import annotations
import numpy as np

# patient-kulcs (= evallib.patient_of kimenete) -> kezzel javitott EREDETI z-k (inkluziv tartomanyok/listak)
_R = {
    "P03":     [(0, 34), (43, 109)],
    "P07":        [(12, 15), (46, 53), (70, 72), (84, 87), (362, 364)],
    "P05":      [(0, 24)],
    "P09":[(0, 437)],
    "P11":      [(21, 24), (38, 60), (135, 154), (189, 212)],
    "P08":    [(0, 298), (374, 435)],
    "P04":         [(265, 636)],
    "P01":                       [(0, 184)],
}


def manual_z_set(patient):
    """A patient kezzel javitott EREDETI z-inek halmaza (vagy None, ha nincs regisztralva -> teljes kizaras)."""
    if patient not in _R:
        return None
    zs = set()
    for lo, hi in _R[patient]:
        zs.update(range(lo, hi + 1))
    return zs


def manual_mask_for(patient, vsi):
    """Boolean maszk a tarolt szeletsorrendre: True = az adott szelet EREDETI z-je kezzel javitott."""
    zset = manual_z_set(patient)
    if zset is None:
        return np.zeros(len(vsi), bool)
    return np.array([int(z) in zset for z in vsi], bool)


def has_manual(patient):
    return patient in _R
