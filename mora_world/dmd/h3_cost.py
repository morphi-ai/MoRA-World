"""H3 main-block MFU estimate. One MAC is two FLOPs. No checkpoint recomputes."""

VERSION = "h3_56x128_balanced_v4"
PEAK = 312e12  # A100 SXM dense BF16, FLOP/s


def block_flops(n, pairs, *, backward=False):
    # Verified in the H3 base and native rank-384 adapter tensors.
    d, a, f, r = 5376, 56 * 128, 14336, 384
    frozen = 2 * n * (4 * d * a + 3 * d * f)
    learned = 2 * n * r * ((6 * d + 4 * a) + 3 * f)
    attention = 4 * a * pairs
    return 2 * frozen + 3 * (learned + attention) if backward else frozen + learned + attention
