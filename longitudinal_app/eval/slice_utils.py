"""Szeletindex-segedfuggvenyek a 2,5D bemenet osszeallitasahoz (a tanitokod nem resze a repositorynak)."""


def _slice_offsets(in_ch):
    left = int(in_ch) // 2
    return list(range(-left, int(in_ch) - left))


def _runs(zidx):
    """Folytonos (egymast koveto) szeletszakaszok: [(start_pos, end_pos), ...], inkluziv."""
    if len(zidx) == 0:
        return []
    runs, s = [], 0
    for i in range(1, len(zidx)):
        if zidx[i] - zidx[i - 1] != 1:
            runs.append((s, i - 1))
            s = i
    runs.append((s, len(zidx) - 1))
    return runs
