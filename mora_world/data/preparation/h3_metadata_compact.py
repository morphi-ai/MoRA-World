"""Create a compact, selector-friendly index for a large H3 metadata JSONL."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
from pathlib import Path
from typing import Any


def compact(
    input_path: Path,
    output_dir: Path,
    *,
    sources: str | None = None,
    num_frames: int | None = None,
    progress_callback=None,
) -> dict[str, Any]:
    input_path = input_path.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    source_set = None
    if sources and not any(x.strip().lower() in {"all", "none"} for x in sources.split(",")):
        source_set = {x.strip() for x in sources.split(",") if x.strip()}
    metadata_sha = hashlib.sha256()
    # Stage2's O(1) reader looks for a sidecar next to the JSONL.  Keep a copy
    # there, while also exposing it inside the compact directory for auditing.
    offsets_path = output_dir / "metadata.offsets.i64"
    metadata_offsets_path = input_path.with_suffix(".offsets.i64")
    selector_path = output_dir / "selector.i64"
    first_path = input_path.with_name(input_path.stem + ".first.jsonl")
    summary_path = output_dir / "compact.summary.json"
    total = selected = 0
    byte_offset = 0
    first_written = False
    first_tmp = first_path.with_name(f".{first_path.name}.tmp")
    if progress_callback is not None:
        progress_callback(0)
    with (
        input_path.open("rb") as raw,
        offsets_path.open("wb") as offsets,
        selector_path.open("wb") as selector,
        first_tmp.open("wb") as first,
    ):
        for line in raw:
            if not line.strip():
                continue
            metadata_sha.update(line)
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                raise ValueError(f"invalid JSON in {input_path} near byte {byte_offset}")
            if not isinstance(row, dict):
                raise ValueError(f"metadata row near byte {byte_offset} is not an object")
            index = total
            total += 1
            if not first_written:
                first.write(line)
                first_written = True
            offsets.write(struct.pack("<q", byte_offset))
            byte_offset += len(line)
            if source_set is not None and str(row.get("source", "")) not in source_set:
                continue
            if num_frames is not None and int(row.get("h3_train_num_frames", num_frames)) != int(num_frames):
                continue
            selector.write(struct.pack("<q", index))
            selected += 1
            if progress_callback is not None and total % 100_000 == 0:
                progress_callback(total)
        offsets.write(struct.pack("<q", byte_offset))
    if progress_callback is not None:
        progress_callback(total)
    os.replace(first_tmp, first_path)
    if metadata_offsets_path != offsets_path:
        tmp_sidecar = metadata_offsets_path.with_name(f".{metadata_offsets_path.name}.tmp")
        with offsets_path.open("rb") as source, tmp_sidecar.open("wb") as target:
            target.write(source.read())
            target.flush()
            os.fsync(target.fileno())
        os.replace(tmp_sidecar, metadata_offsets_path)
    summary = {
        "schema": "mobactworld_h3_compact_metadata_v1",
        "input": str(input_path),
        "input_sha256": metadata_sha.hexdigest(),
        "offsets": str(offsets_path),
        "metadata_offsets": str(metadata_offsets_path),
        "selector": str(selector_path),
        "first_record": str(first_path),
        "rows": total,
        "selected_rows": selected,
        "sources": sorted(source_set) if source_set is not None else None,
        "num_frames": num_frames,
    }
    source_label = ",".join(sorted(source_set)) if source_set is not None else "all"
    source_tag = hashlib.sha256(source_label.encode("utf-8")).hexdigest()[:16]
    expected_selector = input_path.with_name(
        f"{input_path.name}.{metadata_sha.hexdigest()[:16]}.frames-{num_frames or 0}.sources-{source_tag}.i64"
    )
    if expected_selector != selector_path:
        tmp_expected = expected_selector.with_name(f".{expected_selector.name}.tmp")
        with selector_path.open("rb") as source, tmp_expected.open("wb") as target:
            target.write(source.read())
            target.flush()
            os.fsync(target.fileno())
        os.replace(tmp_expected, expected_selector)
    summary["stage2_selector"] = str(expected_selector)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--sources", default="all")
    parser.add_argument("--num-frames", type=int)
    args = parser.parse_args()
    print(
        json.dumps(
            compact(
                Path(args.input), Path(args.output_dir), sources=args.sources, num_frames=args.num_frames
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
