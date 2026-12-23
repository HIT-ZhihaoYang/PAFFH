"""Load sequences in the order listed in the original CSV files."""
import csv
import hashlib
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
MISSING_RATE = 0.5


def read_mapping(root):
    with (root / 'mapping.txt').open(encoding='utf8') as f:
        pairs = [row.split(maxsplit=1) for row in f if row.strip()]
    result = {int(idx): name.strip() for idx, name in pairs}
    if set(result) != set(range(len(result))):
        raise ValueError("mapping.txt must use contiguous zero-based class IDs")
    return result


def get_displacements(sample):
    """Compute forward differences over the span of valid skeleton frames."""
    C, T, V, M = sample.shape
    final_sample = np.zeros((C, T, V, M))
    validFrames = (sample != 0).sum(axis=3).sum(axis=2).sum(axis=0) > 0
    start = validFrames.argmax()
    end = len(validFrames) - validFrames[::-1].argmax()
    sample = sample[:, start:end, :, :]
    t = sample.shape[1]
    disps = sample[:, 1:, :, :] - sample[:, :-1, :, :]
    final_sample[:, start:end - 1, :, :] = disps
    return final_sample


def get_relative_coordinates(sample, references=0):
    C, T, V, M = sample.shape
    final_sample = np.zeros((C, T, V, M))
    validFrames = (sample != 0).sum(axis=3).sum(axis=2).sum(axis=0) > 0
    start = validFrames.argmax()
    end = len(validFrames) - validFrames[::-1].argmax()
    sample = sample[:, start:end, :, :]
    C, t, V, M = sample.shape
    rel_coords = []
    ref_loc = sample[:, :, references, :]
    coords_diff = (sample.transpose((2, 0, 1, 3)) - ref_loc).transpose((1, 2, 0, 3))
    rel_coords.append(coords_diff)
    rel_coords = np.vstack(rel_coords)
    final_sample[:, start:end, :, :] = rel_coords
    return final_sample


class ActionDataset(Dataset):
    def __init__(self, root, dataset, split, mode, csv_dir="./csv", train_missing=None):
        if train_missing not in (None, "rgb", "skel"):
            raise ValueError("Expected train_missing to be None, rgb or skel")
        self.root = Path(root) / dataset
        self.dataset = dataset
        self.mode = mode
        self.classes = read_mapping(self.root)
        csv_root = ROOT / csv_dir / dataset
        parts = {
            "training": ("train",),
            "validation": ("val",),
            "trainval": ("train", "val"),
            "test": ("test",),
        }[mode]
        self.inputs = []
        self.targets = []
        for part in parts:
            with (csv_root / f"{part}{split}.csv").open(encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    skel = Path(row["skeleton"])
                    rgb = Path(row["featureI3D"])
                    if not skel.is_file():
                        raise FileNotFoundError(skel)
                    if not rgb.is_file() and dataset != "LARA":
                        raise FileNotFoundError(rgb)
                    self.inputs.append((skel, rgb if rgb.is_file() else None))
                    self.targets.append((Path(row["label"]), Path(row["boundary"])))

        # Select whole sequences once, using the filename (including .npy) from the original runs.
        self.n_masked = 0
        if mode == "trainval" and train_missing is not None:
            for i, (skel, rgb) in enumerate(self.inputs):
                if rgb is None:
                    continue  # Never drop the sole available stream on naturally unpaired samples.
                digest = hashlib.md5(skel.name.encode("utf-8")).hexdigest()
                if (int(digest, 16) % 1000) / 1000.0 < MISSING_RATE:
                    self.inputs[i] = (skel, None) if train_missing == "rgb" else (None, rgb)
                    self.n_masked += 1

    def __len__(self):
        return len(self.inputs)

    def positive_weight(self):
        total = positives = 0
        for _, boundary_path in self.targets:
            edge = np.load(boundary_path).astype(np.float32)
            total += edge.size
            positives += int(edge.sum())
        return torch.tensor(total / positives)

    def _temporal_align(self, data: np.ndarray, target_T: int, data_type: str) -> np.ndarray:
        if data_type == 'label' or data_type == 'boundary':
            if data.shape[0] == target_T: return data
        elif data_type == 'skeleton':
            if data.shape[-1] == target_T: return data
        elif data_type == 'feature':
            if data.shape[0] == target_T: return data
        tensor_data = torch.from_numpy(data)
        with torch.no_grad():
            if data_type == 'skeleton':
                C, V, T = tensor_data.shape
                tensor_data = tensor_data.contiguous().view(1, C * V, T)
                aligned = F.interpolate(tensor_data, size=target_T, mode='linear', align_corners=False)
                return aligned.view(C, V, target_T).numpy()
            elif data_type == 'feature':
                tensor_data = tensor_data.transpose(0, 1).unsqueeze(0)
                aligned = F.interpolate(tensor_data, size=target_T, mode='linear', align_corners=False)
                return aligned.squeeze(0).transpose(0, 1).numpy()
            elif data_type == 'label':
                tensor_data = tensor_data.float().unsqueeze(0).unsqueeze(0)
                aligned = F.interpolate(tensor_data, size=target_T, mode='nearest')
                return aligned.squeeze(0).squeeze(0).long().numpy()
            elif data_type == 'boundary':
                tensor_data = tensor_data.float().unsqueeze(0).unsqueeze(0)
                aligned = F.interpolate(tensor_data, size=target_T, mode='linear', align_corners=False)
                return aligned.squeeze(0).squeeze(0).numpy()

    def __getitem__(self, idx):
        skel_path, rgb_path = self.inputs[idx]
        label_path, boundary_path = self.targets[idx]
        label = np.load(label_path).astype(np.int64)
        boundary = np.load(boundary_path).astype(np.float32)
        target_T = len(label)
        if rgb_path is not None:
            feature = np.load(rgb_path).astype(np.float32)
            if feature.shape[0] == 2048:
                feature = feature.T
            if feature.shape[1] != 2048:
                raise ValueError(f"Expected 2048 I3D channels in {rgb_path}")
            if self.dataset == 'LARA':
                target_T = len(feature)
            feature = self._temporal_align(feature, target_T, "feature")
        else:
            feature = np.zeros((target_T, 2048), dtype=np.float32)
        if skel_path is None:
            channels, joints = {"gtea": (6, 42), "50salads": (6, 42),
                                "FineFS": (6, 17), "LARA": (12, 19)}[self.dataset]
            skeleton = torch.zeros(channels, joints, target_T, dtype=torch.float32)
        else:
            skeleton = np.load(skel_path).astype(np.float32)
            if self.dataset in ("gtea", "50salads"):
                skeleton = skeleton.transpose(2, 0, 1)[..., None]
            disps = get_displacements(skeleton)
            coords = get_relative_coordinates(skeleton)
            skeleton = np.concatenate([disps, coords], axis=0)
            c, t, v, _ = skeleton.shape
            skeleton = skeleton.transpose(3, 0, 2, 1).reshape(c, v, t)
            skeleton = torch.from_numpy(self._temporal_align(skeleton, target_T, "skeleton")).float()
        feature = torch.from_numpy(feature).float()
        label = torch.from_numpy(self._temporal_align(label, target_T, "label")).long()
        boundary = torch.from_numpy(self._temporal_align(boundary, target_T, "boundary")).float()
        # LARa and FineFS have already been sampled offline.
        if self.dataset == "50salads":
            skeleton, feature, label = skeleton[:, :, ::2], feature[::2], label[::2]
            indices = torch.where(boundary == 1.0)[0]
            boundary = torch.zeros(len(label))
            boundary[torch.div(indices, 2, rounding_mode="trunc")] = 1.0
        return {
            "skeleton": skeleton,
            "featureI3D": feature.T,
            "label": label,
            "boundary": boundary,
            "has_feature": torch.tensor(float(rgb_path is not None)),
            "has_skeleton": torch.tensor(float(skel_path is not None))
        }


def collate_fn(sample: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Pad the time axis and exclude padded frames from the loss with a Boolean mask."""
    max_length = max([s["skeleton"].shape[2] for s in sample])
    feat_list = []
    ske_list = []
    label_list = []
    boundary_list = []
    length_list = []
    has_skeleton_list = []
    has_feature_list = []
    for s in sample:
        skeleton = s["skeleton"]
        feature = s["featureI3D"]
        label = s["label"]
        boundary = s["boundary"]
        has_skeleton_list.append(s["has_skeleton"])
        has_feature_list.append(s["has_feature"])
        _, _, t = skeleton.shape
        pad_t = max_length - t
        length_list.append(t)
        if pad_t > 0:
            skeleton = F.pad(skeleton, (0, pad_t), mode='constant', value=0.)
            feature = F.pad(feature, (0, pad_t), mode='constant', value=0.)
            label = F.pad(label, (0, pad_t), mode='constant', value=255)
            boundary = F.pad(boundary, (0, pad_t), mode='constant', value=0.)
        boundary = boundary.unsqueeze(0)
        ske_list.append(skeleton)
        feat_list.append(feature)
        label_list.append(label)
        boundary_list.append(boundary)
    skeletons = torch.stack(ske_list, dim=0)
    features = torch.stack(feat_list, dim=0)
    labels = torch.stack(label_list, dim=0)
    boundaries = torch.stack(boundary_list, dim=0)
    has_skeletons = torch.stack(has_skeleton_list, dim=0)
    has_features = torch.stack(has_feature_list, dim=0)
    masks = torch.zeros(len(sample), 1, max_length, dtype=torch.float32)
    for i, length in enumerate(length_list):
        masks[i, :, :length] = 1.0
    masks = masks.bool()
    return {
        "skeleton": skeletons,
        "featureI3D": features,
        "label": labels,
        "boundary": boundaries,
        "mask": masks,
        "has_skeleton": has_skeletons,
        "has_feature": has_features
    }
