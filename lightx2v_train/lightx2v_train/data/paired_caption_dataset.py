"""Single-image batches with one fresh caption per GT and epoch."""

import hashlib
import random
from copy import copy
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Sampler

from lightx2v_train.data.image_dataset import ImageDataset
from lightx2v_train.runtime.distributed import get_data_parallel_world_size
from lightx2v_train.utils.registry import DATA_REGISTER

CAPTIONS = (
    "short_en",
    "detailed_en",
    "short_zh",
    "detailed_zh",
    "medium_zh",
    "medium_en",
    "user_prompt_en",
    "user_prompt_zh",
)


class PairedCaptionDataset(ImageDataset):
    def __init__(self, metadata_path, data_root, sample_processor):
        self.data_root = Path(data_root).expanduser()
        # Fixed buckets follow model order; dynamic buckets follow metadata order.
        self.buckets = {size: [] for size in getattr(sample_processor, "resolutions", ())}
        metadata_path = Path(metadata_path).expanduser()
        super().__init__([metadata_path], sample_processor=sample_processor)
        for index, record in enumerate(self.samples):
            size = record["target_width"], record["target_height"]
            self.buckets.setdefault(size, []).append(index)
        self.metadata_identity = {
            "metadata_path": str(metadata_path.resolve()),
            "data_root": str(self.data_root.resolve()),
            "sha256": hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
            "resolutions": tuple(self.buckets),
        }

    def _normalize_record(self, record, data_dir):
        if "h*w" in record:
            h, w = map(float, record["h*w"].split("*"))
        else:
            w, h = map(float, record["w*h"].split("*"))
        width, height = self.sample_processor.training_size(w, h)
        return {
            "target_image": self._resolve_path(record["local_path_list"][0], self.data_root),
            "target_width": width,
            "target_height": height,
            "captions": {key: record[key] for key in CAPTIONS},
        }

    def __getitem__(self, item):
        index, key = item
        record = self.samples[index]
        sample = self.load_sample(record, prompt=record["captions"][key])
        sample["meta"].update(dataset_index=index, prompt_type=key)
        return sample


class PairedCaptionSampler(Sampler):
    def __init__(self, dataset, caption_seed):
        self.dataset = dataset
        self.caption_seed = caption_seed
        self.epoch = 0
        self.cursor = 0
        self.rng = random.Random(caption_seed)
        # The original run draws one preview caption before the first training batch.
        self.rng.choice([key for key in CAPTIONS if not key.startswith("detailed_")])

    def __len__(self):
        return len(self.dataset)

    def state_dict(self):
        # Store the RNG at the start of this epoch. The cursor indexes the
        # shuffled output, whereas caption draws happen in bucket order.
        return {
            "metadata": self.dataset.metadata_identity.copy(),
            "caption_keys": CAPTIONS,
            "caption_seed": self.caption_seed,
            "epoch": self.epoch,
            "cursor": self.cursor,
            "rng_state": self.rng.getstate(),
        }

    def load_state_dict(self, state):
        if state.get("caption_keys") != CAPTIONS:
            raise ValueError("D-OPSD caption keys or their order changed since the checkpoint.")
        if state["metadata"] != self.dataset.metadata_identity or state["caption_seed"] != self.caption_seed:
            raise ValueError("D-OPSD dataset metadata, resolution buckets or caption seed changed since the checkpoint.")
        epoch, cursor = state["epoch"], state["cursor"]
        if not isinstance(epoch, int) or epoch < 0 or not isinstance(cursor, int) or not 0 <= cursor < len(self):
            raise ValueError("Invalid D-OPSD sampler epoch or cursor.")
        self.rng.setstate(state["rng_state"])
        self.epoch, self.cursor = epoch, cursor

    def __iter__(self):
        # Original AspectBatchSampler has its own seed and never advances its
        # epoch. GT order repeats, but captions are resampled before shuffling.
        generator = torch.Generator().manual_seed(42)
        rng = copy(self.rng)
        samples = []
        for bucket in self.dataset.buckets.values():
            for i in torch.randperm(len(bucket), generator=generator).tolist():
                samples.append((bucket[i], rng.choice(CAPTIONS)))
        order = torch.randperm(len(samples), generator=generator).tolist()
        for position in range(self.cursor, len(order)):
            # Advance before yielding so a save immediately after the last
            # sample already points to the next epoch (num_workers=0).
            self.cursor = position + 1
            if self.cursor == len(order):
                self.cursor = 0
                self.epoch += 1
                self.rng.setstate(rng.getstate())
            yield samples[order[position]]


@DATA_REGISTER("paired_caption_dataset")
def build_paired_caption_dataset(data_config_split, train_or_val="train", sample_processor=None, unconditional_prompt=" "):
    cfg = data_config_split
    if train_or_val != "train" or get_data_parallel_world_size() != 1 or cfg.get("batch_size", 1) != 1:
        raise ValueError("The paired caption loader currently requires single-rank training with batch_size=1.")
    metadata = Path(cfg["metadata_path"]).expanduser()
    dataset = PairedCaptionDataset(metadata, cfg.get("data_root", metadata.parent), sample_processor)
    caption_seed = cfg.get("caption_seed", 30)
    return DataLoader(
        dataset,
        batch_size=1,
        sampler=PairedCaptionSampler(dataset, caption_seed),
        # Recreating a DataLoader iterator must not consume the model RNG.
        generator=torch.Generator().manual_seed(caption_seed),
        num_workers=cfg.get("num_workers", 0),
        pin_memory=cfg.get("pin_memory", True),
    )
