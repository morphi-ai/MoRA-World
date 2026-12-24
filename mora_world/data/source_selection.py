"""Select clips by source from a finalized metadata file."""

import argparse
import hashlib
import json
import os
import struct
import tempfile
from collections import Counter
from pathlib import Path

SCHEMA = "mobact_h3_source_selector_v1"
SOURCE_ALIASES = {"behavior1k_2026": "behavior1k_2026_challenge_demos"}


def normalize_sources(value):
    if value is None:
        return None
    raw = value.split(",") if isinstance(value, str) else list(value)
    raw = [str(item).strip() for item in raw]
    if not raw or any(not item for item in raw):
        raise ValueError("Sources must be a nonempty comma-separated list, or all")
    if len(raw) == 1 and raw[0].lower() == "all":
        return None
    if any(item.lower() in ("all", "none") for item in raw):
        raise ValueError("Use all alone, or list explicit source names")
    return sorted({SOURCE_ALIASES.get(item, item) for item in raw})


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def selector_path(metadata, metadata_sha256, num_frames, sources):
    label = ",".join(sources) if sources is not None else "all"
    tag = hashlib.sha256(label.encode()).hexdigest()[:16]
    return metadata.with_name(f"{metadata.name}.{metadata_sha256[:16]}.frames-{num_frames}.sources-{tag}.i64")


def prepare_source_selector(metadata, num_frames, sources):
    """Called once by global rank zero, before any distributed data reader."""
    sources = normalize_sources(sources)
    if sources is None:
        raise ValueError("Source preparation requires explicit sources")
    metadata = Path(metadata).expanduser().resolve()
    ready = json.loads(metadata.with_suffix(".window_conditions_ready.json").read_text())
    stat = metadata.stat()
    if (
        ready.get("status") != "ready"
        or ready.get("metadata") != str(metadata)
        or ready.get("metadata_size") != stat.st_size
        or ready.get("metadata_mtime_ns") != stat.st_mtime_ns
    ):
        raise ValueError("Source selection requires unchanged finalized window-condition metadata")
    available = {str(key): int(value) for key, value in ready["source_counts"].items()}
    unknown = set(sources) - set(available)
    if unknown:
        raise ValueError(f"Unknown sources: {sorted(unknown)}; available: {sorted(available)}")
    counts = {name: available[name] for name in sources}
    selected_rows = sum(counts.values())
    if not selected_rows or any(count <= 0 for count in counts.values()):
        raise ValueError("Every requested source must contain at least one finalized window")
    rows = int(ready["rows"])
    if sum(available.values()) != rows:
        raise ValueError("Finalized source counts do not match the metadata row count")
    parent = selector_path(metadata, ready["metadata_sha256"], num_frames, None)
    if Path(ready["selector"]).resolve() != parent or parent.stat().st_size != rows * 8:
        raise ValueError("The finalized full selector does not match the requested frame count")
    target = selector_path(metadata, ready["metadata_sha256"], num_frames, sources)
    summary_path = target.with_suffix(".summary.json")
    expected = dict(
        schema=SCHEMA,
        metadata=str(metadata),
        metadata_sha256=ready["metadata_sha256"],
        num_frames=num_frames,
        sources=sources,
        source_counts=counts,
        total_rows=rows,
        selected_rows=selected_rows,
        selector=str(target),
    )
    if target.is_file() and summary_path.is_file():
        previous = json.loads(summary_path.read_text())
        if all(previous.get(key) == value for key, value in expected.items()):
            if target.stat().st_size != selected_rows * 8 or file_digest(target) != previous.get(
                "selector_sha256"
            ):
                raise ValueError("Source selector checksum/size mismatch: " + str(target))
            return previous
    # Validate the existing sidecars, never rewrite them or any metadata/cache.
    if file_digest(parent) != ready["selector_sha256"]:
        raise ValueError("Finalized full selector checksum mismatch")
    offsets = metadata.with_suffix(".offsets.i64")
    if offsets.stat().st_size != (rows + 1) * 8 or file_digest(offsets) != ready["offsets_sha256"]:
        raise ValueError("Finalized offsets checksum/size mismatch")
    selected_set = set(sources)
    observed = Counter()
    metadata_hash, selected_hash = hashlib.sha256(), hashlib.sha256()
    written = total = 0
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent, prefix="." + target.name + ".", delete=False
        ) as output:
            temporary = Path(output.name)
            with metadata.open("rb") as stream, parent.open("rb") as valid_indices:
                for index, line in enumerate(stream):
                    metadata_hash.update(line)
                    if valid_indices.read(8) != struct.pack("<q", index):
                        raise ValueError("Finalized full selector must cover metadata rows in order")
                    record = json.loads(line)
                    source = str(record["source"])
                    observed[source] += 1
                    total += 1
                    if int(record.get("h3_train_num_frames", num_frames)) != num_frames:
                        raise ValueError("Finalized metadata has a different frame count")
                    if source in selected_set:
                        raw = struct.pack("<q", index)
                        output.write(raw)
                        selected_hash.update(raw)
                        written += 1
                    if total % 100000 == 0:
                        print(f"[SOURCE_SELECTION] Scanned {total}/{rows} windows", flush=True)
            output.flush()
            os.fsync(output.fileno())
        after = metadata.stat()
        if (stat.st_size, stat.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("Metadata changed while building the source selector")
        if metadata_hash.hexdigest() != ready["metadata_sha256"] or dict(observed) != available:
            raise ValueError("Metadata contents/source counts differ from the finalized manifest")
        if total != rows or written != selected_rows:
            raise ValueError("Source selector row count mismatch")
        receipt = dict(expected, selector_sha256=selected_hash.hexdigest())
        # Concurrent independent jobs may prepare the same immutable selector.
        if target.exists() and file_digest(target) != receipt["selector_sha256"]:
            raise ValueError("Existing source selector differs from finalized metadata: " + str(target))
        if not target.exists():
            os.replace(temporary, target)
        with tempfile.NamedTemporaryFile(
            mode="w", dir=target.parent, prefix="." + summary_path.name + ".", delete=False
        ) as output:
            summary_tmp = Path(output.name)
            json.dump(receipt, output, indent=2)
            output.write("\n")
        os.replace(summary_tmp, summary_path)
        return receipt
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def prepare_distributed_sources(config):
    import torch.distributed as dist

    sources = normalize_sources(config["training"].get("sources"))
    if sources is None:
        return None
    result = [None]
    if dist.get_rank() == 0:
        try:
            receipt = prepare_source_selector(
                config["stage2"]["metadata"], int(config["model"]["num_frames"]), sources
            )
            result[0] = dict(ok=True, receipt=receipt)
        except Exception as error:
            result[0] = dict(ok=False, error=f"{type(error).__name__}: {error}")
    dist.broadcast_object_list(result, src=0)
    if not result[0]["ok"]:
        raise RuntimeError("Source selection failed: " + result[0]["error"])
    return result[0]["receipt"]


def validate_resume_sources(current, previous):
    if normalize_sources(current["training"].get("sources")) != normalize_sources(
        previous.get("training", {}).get("sources")
    ):
        raise ValueError(
            "Full-state resume source selection mismatch; use weight initialization in a new output directory"
        )
    before = previous.get("training", {}).get("source_selection")
    after = current["training"].get("source_selection")
    if before and after and before["selector_sha256"] != after["selector_sha256"]:
        raise ValueError("Full-state resume source selector changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--num-frames", type=int, default=73)
    parser.add_argument("--sources", required=True)
    args = parser.parse_args()
    print(json.dumps(prepare_source_selector(args.metadata, args.num_frames, args.sources), indent=2))


if __name__ == "__main__":
    main()
