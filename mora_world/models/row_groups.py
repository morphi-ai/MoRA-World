"""Coalesce runs of repeated AdaLN table indices, preserving time and modality keys."""

import torch


def plan(keys):
    if keys.numel() == 0:
        return keys
    ids, counts = torch.unique_consecutive(keys, return_counts=True)
    groups = []
    for n in counts.tolist():
        if groups and groups[-1][1] == n:
            groups[-1] = (groups[-1][0] + 1, n)
        else:
            groups.append((1, n))
    return (ids, tuple(groups))


def apply(values, positions, indices, first, second, *, gate):
    ids, groups = indices
    a = first.index_select(0, ids)
    b = None if gate else second.index_select(0, ids)
    data = values.index_select(0, positions)
    other = second.index_select(0, positions) if gate else None
    offset = start = 0
    pieces = []
    for count, width in groups:
        end = start + count * width
        h = data[start:end].view(count, width, -1)
        v = a[offset : offset + count, None, :]
        if gate:
            y = h + v * other[start:end].view(count, width, -1)
        else:
            y = h * (1.0 + b[offset : offset + count, None, :]) + v
        pieces.append(y.flatten(0, 1).to(values.dtype))
        start = end
        offset += count
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces)
