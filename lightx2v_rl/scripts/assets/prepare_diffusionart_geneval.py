"""Fetch and adapt the GenEval train and evaluation metadata pinned by DiffusionART."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from urllib.request import urlopen

REVISION = "9d947fb510d67a8e5334ec1d8c7d8927f7658c08"
SOURCE_URL = f"https://huggingface.co/datasets/vanzl/DiffusionART-Prompts/resolve/{REVISION}/sources"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "data/diffusionart_geneval"
SPLITS = {
    "train": (
        "train",
        "297ba37de16a-train_metadata.jsonl",
        "34ff787e05efab6fb0c54742f5357d7a850360835818e401a4e55de77f8c9923",
        "ba30e2e37dc8fa3e144ad02a6d38536a4ef1b5f7542522008ecc1216641b5836",
    ),
    "val": (
        "eval",
        "87e99bf218ad-test_metadata.jsonl",
        "cec4b24b9fee7bac21c8f787054ecc8dc9ff831674037713a4cd35e0f0a74a28",
        "c295cb7e2cd70cd2c1df7ee549e526f0bb37d2d05804ce3159ef7cdc84945e1b",
    ),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_verified(path, data):
    if path.is_file() and path.read_bytes() == data:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stage = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            stage.chmod(0o644)
            stage.replace(path)
        finally:
            stage.unlink(missing_ok=True)


def prepare(output, input_dir=None):
    receipt = {"repository": "vanzl/DiffusionART-Prompts", "revision": REVISION, "splits": {}}
    for split, (prefix, filename, source_sha, paper_sha) in SPLITS.items():
        url = f"{SOURCE_URL}/{filename}"
        cached = output / "sources" / filename
        if input_dir is not None:
            source = (input_dir / filename).read_bytes()
        else:
            source = cached.read_bytes() if cached.is_file() else b""
            if digest(source) != source_sha:
                with urlopen(url, timeout=120) as response:
                    source = response.read()
        if digest(source) != source_sha:
            raise ValueError(f"Source SHA-256 mismatch for {filename}")

        canonical = hashlib.sha256()
        rows = []
        for index, line in enumerate(source.decode("utf-8").splitlines()):
            metadata = json.loads(line)
            prompt = metadata["prompt"]
            sample_id = f"{prefix}-{index:06d}"
            paper_row = {"sample_id": sample_id, "prompt": prompt, "metadata": metadata}
            canonical.update((json.dumps(paper_row, ensure_ascii=True, allow_nan=False, sort_keys=True) + "\n").encode())
            rows.append(
                json.dumps(
                    {"id": sample_id, "prompt": prompt, "task_type": "t2i", "source_images": [], "metadata": metadata},
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )
        if canonical.hexdigest() != paper_sha:
            raise ValueError(f"DiffusionART manifest SHA-256 mismatch for {split}")
        converted = "".join(rows).encode()
        target = f"{split}.jsonl"
        write_verified(cached, source)
        write_verified(output / target, converted)
        receipt["splits"][split] = {
            "manifest": target,
            "samples": len(rows),
            "sha256": digest(converted),
            "source_url": url,
            "source_sha256": source_sha,
            "diffusionart_manifest_sha256": paper_sha,
        }
    write_verified(output / "download-manifest.json", (json.dumps(receipt, indent=2) + "\n").encode())
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--input-dir", type=Path, help="Directory with both original JSONL files")
    args = parser.parse_args()
    print(json.dumps(prepare(args.output, args.input_dir), indent=2))


if __name__ == "__main__":
    main()
