"""Evaluate a PAFFH checkpoint on the selected test split."""
import argparse
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from paffh.checkpoint import load_state
from paffh.data import MISSING_RATE, ROOT, ActionDataset, collate_fn
from paffh.helper import evaluate
from paffh.models import PAFFH as Model


def get_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PAFFH evaluation")
    parser.add_argument("--config", type=Path, default="config/FineFS/config-asformer-trgnet.yaml", help="Path to the YAML configuration")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--output-root", type=Path, default=ROOT / "result")
    parser.add_argument("--model", type=Path, help="Full PAFFH checkpoint (default: best F1@50)")
    parser.add_argument("--cpu", action="store_true", help="Run evaluation on the CPU")
    parser.add_argument("--test-mode", choices=("full", "missing_rgb", "missing_skel"), default="full")
    parser.add_argument("--train-missing", choices=("rgb", "skel"), help="Select a masked training run")
    return parser.parse_args()


def main() -> None:
    args = get_arguments()

    # Configuration and result path
    config = SimpleNamespace(**yaml.safe_load(args.config.read_text(encoding="utf8")))
    if args.workers is not None:
        config.num_workers = args.workers
    if config.num_workers < 0:
        raise ValueError("Worker count must be non-negative")

    result_path = (args.output_root / config.dataset /
                   f"{config.vid_branch}-{config.skel_branch}" / f"split{config.split}")
    if args.train_missing is not None:
        result_path /= f"train_missing_{args.train_missing}_{MISSING_RATE}"

    # Seed and device
    seed = args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cpu" if args.cpu else args.device)

    # Dataloader
    data = ActionDataset(
        root=config.dataset_dir,
        csv_dir=config.csv_dir,
        dataset=config.dataset,
        mode="test",
        split=config.split,
    )
    loader = DataLoader(
        data,
        batch_size=1,
        shuffle=False,
        num_workers=config.num_workers,
        collate_fn=collate_fn,
    )

    # Load model
    n_classes = len(data.classes)
    embedding_type = "pool"
    joint_embeddings = np.load(ROOT / "embeddings" / f"{config.dataset}_joints_{embedding_type}.npy")
    joint_embeddings = torch.from_numpy(joint_embeddings).to(device)
    joint_embedding_differences = (joint_embeddings.unsqueeze(1) - joint_embeddings.unsqueeze(0)) ** 2
    joint_embedding_distance = torch.sqrt(joint_embedding_differences.sum(dim=-1))
    joint_embeddings_distance_normalized = (joint_embedding_distance - joint_embedding_distance.min()) / (
        joint_embedding_distance.max() - joint_embedding_distance.min()
    )
    joint_embeddings_graph = (1 - joint_embeddings_distance_normalized).float()

    model = Model(
        in_channel=config.in_channel,
        n_features=config.n_features,
        n_classes=n_classes,
        n_layers=config.n_layers,
        n_refine_layers=config.n_refine_layers,
        n_stages_asb=config.n_stages_asb,
        n_stages_brb=config.n_stages_brb,
        SFI_layer=config.SFI_layer,
        dataset=config.dataset,
        device=device,
        rgb_branch=config.vid_branch,
        skel_branch=config.skel_branch,
    )
    model.to(device)

    # The complete checkpoint includes both encoders.
    model_path = args.model if args.model is not None else result_path / "best_test_F1_0.5_model.prm"
    state_dict = load_state(model_path)
    model.load_state_dict(state_dict, strict=True)

    # Evaluation
    test_mode = args.test_mode
    scores = evaluate(
        loader,
        model,
        joint_embeddings_graph,
        device,
        config.boundary_th,
        test_mode,
    )
    print(json.dumps(scores, indent=2))
    result_path.mkdir(parents=True, exist_ok=True)
    (result_path / f"{model_path.stem}_{test_mode}.json").write_text(
        json.dumps(scores, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
