def restore_trainable_checkpoint(src, dst):
    """ZeRO saves exclude frozen base tensors; validate all trainable state."""
    params = dict(dst.named_parameters(remove_duplicate=False))
    frozen = {n for n, p in params.items() if not p.requires_grad}
    learned = {n for n, p in params.items() if p.requires_grad}
    expected = set(dst.state_dict())
    if learned - set(src) or set(src) - expected or (expected - set(src)) - frozen:
        raise RuntimeError("Resume checkpoint missing trainable or buffer state")
    result = dst.load_state_dict(src, strict=False)
    if set(result.missing_keys) - frozen or result.unexpected_keys:
        raise RuntimeError("Resume mismatch outside frozen base")
