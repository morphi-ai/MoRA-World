"""ZeRO-3 with CPU parameter offload for BI and GPU shards for AR."""


def deepspeed_config(cfg, world_size, steps_per_print):
    result = dict(
        train_micro_batch_size_per_gpu=1,
        gradient_accumulation_steps=1,
        train_batch_size=world_size,
        bf16={"enabled": True},
        gradient_clipping=1.0,
        zero_allow_untested_optimizer=True,
        steps_per_print=steps_per_print,
        zero_optimization=dict(
            stage=3,
            overlap_comm=False,
            contiguous_gradients=True,
            reduce_bucket_size=25_000_000,
            stage3_prefetch_bucket_size=25_000_000,
            stage3_param_persistence_threshold=100_000,
            stage3_max_live_parameters=300_000_000,
            stage3_max_reuse_distance=300_000_000,
            stage3_gather_16bit_weights_on_model_save=False,
        ),
    )
    if cfg["training"].get("offload_optimizer", False):
        result["zero_optimization"]["offload_optimizer"] = dict(device="cpu", pin_memory=True)
        result["zero_force_ds_cpu_optimizer"] = False
    if cfg["training"].get("offload_param", True):
        result["zero_optimization"]["offload_param"] = dict(device="cpu", pin_memory=True)
    return result
