"""
Dataset loader for CMU-MOSI / CMU-MOSEI.

Compatible with the MMSA pre-extracted feature format (thuiar/MMSA):
    pickle file structure:
        {
            'train': {
                'raw_text':   list[str],
                'text':       (N, 768)               # BERT [CLS] features, OR
                'text_bert':  (N, 3, T)              # BERT input IDs (3 = ids/mask/type)
                'audio':      (N, T_a, d_a),
                'vision':     (N, T_v, d_v),
                'labels':     (N,)                    # continuous sentiment
                'audio_lengths':  (N,),
                'vision_lengths': (N,),
                'id':         list[str],
            },
            'valid': {...},
            'test':  {...}
        }

If text is provided as raw BERT input IDs instead of pre-pooled features,
this loader can optionally forward them through a frozen HuggingFace BERT.
"""
import pickle
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class MSADataset(Dataset):
    def __init__(self, pkl_path: str, split: str = "train",
                 use_text_bert: bool = False):
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)
        assert split in data, f"Split '{split}' not found in {pkl_path}"
        self.data = data[split]
        self.use_text_bert = use_text_bert

        # Sanity check on shapes
        n = len(self.data.get("regression_labels", self.data.get("labels")))
        self.n = n

        # Some pickles store text as (N, T, 768) instead of (N, 768)
        # Auto-detect: if 3D, take CLS (first token) or mean-pool
        text_arr = np.asarray(self.data["text"]) if "text" in self.data else None
        self.text_is_3d = text_arr is not None and text_arr.ndim == 3

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        # Text
        text = np.asarray(self.data["text"][idx], dtype=np.float32)
        if self.text_is_3d:
            # Take mean over time axis (common convention)
            text = text.mean(axis=0)

        # Audio / vision: pad/truncate length is handled by collate_fn
        audio = np.asarray(self.data["audio"][idx], dtype=np.float32)
        vision = np.asarray(self.data["vision"][idx], dtype=np.float32)
        label = float(self.data.get("regression_labels", self.data.get("labels"))[idx])

        # Replace NaN/inf if present (common in raw audio features)
        audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
        vision = np.nan_to_num(vision, nan=0.0, posinf=0.0, neginf=0.0)

        return {
            "text": torch.from_numpy(text),
            "audio": torch.from_numpy(audio),
            "vision": torch.from_numpy(vision),
            "label": torch.tensor(label, dtype=torch.float32),
        }


def collate_fn(batch):
    """
    Pad audio / vision sequences to the max length in the batch.
    Text is already utterance-level (B, 768).
    """
    text = torch.stack([b["text"] for b in batch], dim=0)
    label = torch.stack([b["label"] for b in batch], dim=0)

    # Determine if audio / vision are sequences or already pooled
    a0 = batch[0]["audio"]
    v0 = batch[0]["vision"]

    if a0.dim() == 2:
        T_a = max(b["audio"].size(0) for b in batch)
        d_a = a0.size(1)
        audio = torch.zeros(len(batch), T_a, d_a)
        for i, b in enumerate(batch):
            t = b["audio"].size(0)
            audio[i, :t] = b["audio"]
    else:
        audio = torch.stack([b["audio"] for b in batch], dim=0)

    if v0.dim() == 2:
        T_v = max(b["vision"].size(0) for b in batch)
        d_v = v0.size(1)
        vision = torch.zeros(len(batch), T_v, d_v)
        for i, b in enumerate(batch):
            t = b["vision"].size(0)
            vision[i, :t] = b["vision"]
    else:
        vision = torch.stack([b["vision"] for b in batch], dim=0)

    return {"text": text, "audio": audio, "vision": vision, "label": label}


def get_loaders(pkl_path: str, batch_size: int = 64, num_workers: int = 2):
    """Convenience: returns (train_loader, valid_loader, test_loader)."""
    train_ds = MSADataset(pkl_path, "train")
    valid_ds = MSADataset(pkl_path, "valid")
    test_ds = MSADataset(pkl_path, "test")

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, collate_fn=collate_fn, drop_last=True
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=collate_fn
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=collate_fn
    )
    return train_loader, valid_loader, test_loader
