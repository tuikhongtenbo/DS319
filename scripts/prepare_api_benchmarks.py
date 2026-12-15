"""Import the existing EmbSpatial subset and uploaded SpatialMQA COCO archive."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embspatial-subset", type=Path,
                        default=ROOT.parent / "ASTRA/dataset/embspatial_500/test.jsonl")
    parser.add_argument("--embspatial-full", type=Path, default=ROOT / "data/embspatial/test.jsonl")
    parser.add_argument("--embspatial-output", type=Path, default=ROOT / "data/embspatial/test_500.jsonl")
    parser.add_argument("--coco-zip", type=Path, default=ROOT.parent / "ASTRA/dataset/test_images.zip")
    parser.add_argument("--coco-output", type=Path, default=ROOT / "data/images/COCO2017")
    args = parser.parse_args()
    subset = read_jsonl(args.embspatial_subset)
    if len(subset) != 500 or len({row['id'] for row in subset}) != 500:
        raise ValueError("Expected the existing 500 unique EmbSpatial IDs")
    full = {row["id"]: row for row in read_jsonl(args.embspatial_full)}
    selected = []
    for row in subset:
        local = full[row["id"]]
        for key in ("question", "options", "answer", "relation", "data_source"):
            if row[key] != local[key]:
                raise ValueError(f"Subset/full mismatch for {row['id']}: {key}")
        selected.append(local)
    serialized = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected)
    if args.embspatial_output.exists() and args.embspatial_output.read_text() != serialized:
        raise ValueError(f"Refusing to overwrite a different subset: {args.embspatial_output}")
    args.embspatial_output.parent.mkdir(parents=True, exist_ok=True)
    args.embspatial_output.write_text(serialized)
    if args.coco_output.is_symlink():
        raise ValueError("--coco-output must be a real directory, not a symlink")
    args.coco_output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.coco_zip) as archive:
        entries = [entry for entry in archive.infolist() if not entry.is_dir()
                   and Path(entry.filename).suffix.lower() in {".jpg", ".jpeg", ".png"}]
        names = [Path(entry.filename).name for entry in entries]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate image basenames in archive")
        required = {row["image"] for row in read_jsonl(ROOT / "src/datasets/data/test_500.jsonl")}
        if required - set(names):
            raise ValueError("Archive does not contain every SpatialMQA test_500 image")
        for entry, name in zip(entries, names):
            target = args.coco_output / name
            content = archive.read(entry)
            if target.exists():
                if target.read_bytes() != content:
                    raise ValueError(f"Refusing to overwrite a different image: {target}")
                continue
            temporary = target.with_suffix(target.suffix + ".tmp")
            temporary.write_bytes(content)
            temporary.replace(target)
    metadata = {"embspatial_source": str(args.embspatial_subset.resolve()),
                "embspatial_source_sha256": hashlib.sha256(args.embspatial_subset.read_bytes()).hexdigest(),
                "embspatial_ids": [row["id"] for row in selected],
                "embspatial_count": len(selected), "coco_archive": str(args.coco_zip.resolve()),
                "coco_archive_sha256": hashlib.sha256(args.coco_zip.read_bytes()).hexdigest(),
                "coco_images": len(entries)}
    (args.embspatial_output.parent / "api_500_preparation.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    print(f"EmbSpatial: {len(selected)} fixed questions -> {args.embspatial_output}")
    print(f"SpatialMQA: {len(entries)} COCO images -> {args.coco_output}")


if __name__ == "__main__":
    main()
