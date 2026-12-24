"""H3 metadata and window cache preparation."""

__all__ = [
    "H3_ASSET_CACHE_SCHEMA",
    "H3_METADATA_SCHEMA",
    "h3_boundary_latent_index",
    "h3_cache_frame_count",
    "h3_group_spans",
    "h3_window_latent_slice",
    "metadata_window_latent_slice",
    "parse_terminal",
    "terminal_contains_window",
]


def __getattr__(name):
    # Lazy exports avoid importing h3_temporal before ``python -m`` executes a
    # sibling module (which otherwise emits runpy's module-already-loaded
    # warning).
    if name in __all__:
        from mora_world.data.preparation import h3_temporal

        return getattr(h3_temporal, name)
    raise AttributeError(name)
