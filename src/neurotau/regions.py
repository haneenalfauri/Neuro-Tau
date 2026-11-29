"""Brain regions used as model inputs and targets.

The UC Berkeley ADNI PET tables report SUVRs for FreeSurfer Desikan-Killiany
cortical regions (``CTX_LH_<REGION>_SUVR``) and subcortical structures
(``LEFT_<REGION>_SUVR``). We keep 34 cortical and 6 subcortical regions per
hemisphere, i.e. 80 regions in total.
"""

from __future__ import annotations

import re
from typing import Iterable

CORTICAL_REGIONS: tuple[str, ...] = (
    "BANKSSTS", "CAUDALANTERIORCINGULATE", "CAUDALMIDDLEFRONTAL", "CUNEUS",
    "ENTORHINAL", "FRONTALPOLE", "FUSIFORM", "INFERIORPARIETAL",
    "INFERIORTEMPORAL", "INSULA", "ISTHMUSCINGULATE", "LATERALOCCIPITAL",
    "LATERALORBITOFRONTAL", "LINGUAL", "MEDIALORBITOFRONTAL", "MIDDLETEMPORAL",
    "PARACENTRAL", "PARAHIPPOCAMPAL", "PARSOPERCULARIS", "PARSORBITALIS",
    "PARSTRIANGULARIS", "PERICALCARINE", "POSTCENTRAL", "POSTERIORCINGULATE",
    "PRECENTRAL", "PRECUNEUS", "ROSTRALANTERIORCINGULATE",
    "ROSTRALMIDDLEFRONTAL", "SUPERIORFRONTAL", "SUPERIORPARIETAL",
    "SUPERIORTEMPORAL", "SUPRAMARGINAL", "TEMPORALPOLE", "TRANSVERSETEMPORAL",
)

SUBCORTICAL_REGIONS: tuple[str, ...] = (
    "AMYGDALA", "CAUDATE", "HIPPOCAMPUS", "PALLIDUM", "PUTAMEN", "THALAMUS",
)

N_REGIONS = 2 * (len(CORTICAL_REGIONS) + len(SUBCORTICAL_REGIONS))


def find_region_columns(columns: Iterable[str]) -> list[str]:
    """Return the SUVR columns for all 80 regions, in a fixed order.

    Raises ``KeyError`` if a region is missing, so schema changes in a new
    ADNI release fail loudly instead of silently dropping features.
    """
    columns = list(columns)
    found: list[str] = []
    missing: list[str] = []

    for hemi in ("LH", "RH"):
        for region in CORTICAL_REGIONS:
            name = f"CTX_{hemi}_{region}_SUVR"
            (found if name in columns else missing).append(name)

    for side in ("LEFT", "RIGHT"):
        for region in SUBCORTICAL_REGIONS:
            pattern = re.compile(rf"^{side}_{region}(_PROPER)?_SUVR$")
            matches = [c for c in columns if pattern.match(c)]
            if matches:
                found.append(matches[0])
            else:
                missing.append(f"{side}_{region}_SUVR")

    if missing:
        raise KeyError(f"Missing region columns: {missing}")
    return found


def ggseg_label(column: str) -> str:
    """Map an ADNI SUVR column name to the label used by ``ggseg``.

    ``CTX_LH_ENTORHINAL_SUVR`` -> ``entorhinal_left``
    ``LEFT_HIPPOCAMPUS_SUVR``  -> ``Left-Hippocampus``
    """
    name = column.removesuffix("_AMY").removesuffix("_SUVR")
    if name.startswith("CTX_"):
        _, hemi, region = name.split("_", 2)
        side = "left" if hemi == "LH" else "right"
        return f"{region.lower()}_{side}"
    side, region = name.split("_", 1)
    region = region.removesuffix("_PROPER")
    return f"{side.capitalize()}-{region.capitalize()}"
