"""Train PAFFH on trainval and validate on the held-out videos."""
import argparse
import csv
import json
import os
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from paffh.checkpoint import load_part, load_state
from paffh.data import MISSING_RATE, ROOT, ActionDataset, collate_fn
from paffh.helper import train, validate
from paffh.losses import ActionSegmentationLoss, BoundaryRegressionLoss, KLLoss
from paffh.models import PAFFH as Model


def get_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PAFFH training")
    parser.add_argument("--config", type=Path, default="config/FineFS/config-asformer-trgnet.yaml", help="Path to the YAML configuration")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--output-root", type=Path, default=ROOT / "result")
    parser.add_argument("--weights-root", type=Path,
                        default=os.getenv("PAFFH_WEIGHTS_ROOT", ROOT / "weights"))
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--train-missing", choices=("rgb", "skel"), help="Mask the selected stream in approximately 50% of paired training sequences")
    return parser.parse_args()


def main() -> None:
    start_start = time.time()
    args = get_arguments()

    # Configuration and result path
    config = SimpleNamespace(**yaml.safe_load(args.config.read_text(encoding="utf8")))
    if args.workers is not None:
        config.num_workers = args.workers
    if args.epochs is not None:
        config.max_epoch = args.epochs
    if config.max_epoch < 1 or config.num_workers < 0:
        raise ValueError("Epoch count must be positive and worker count non-negative")

    result_path = (args.output_root / config.dataset /
                   f"{config.vid_branch}-{config.skel_branch}" / f"split{config.split}")
    if args.train_missing is not None:
        result_path /= f"train_missing_{args.train_missing}_{MISSING_RATE}"
    print("result_path:", result_path)
    result_path.mkdir(parents=True, exist_ok=True)

    # Seed and device
    seed = args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)

    # Dataloader
    train_data = ActionDataset(
        root=config.dataset_dir,
        csv_dir=config.csv_dir,
        dataset=config.dataset,
        mode="trainval",
        split=config.split,
        train_missing=args.train_missing,
    )
    train_loader = DataLoader(
        train_data,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        drop_last=config.batch_size > 1,
        collate_fn=collate_fn,
    )

    val_data = ActionDataset(
        root=config.dataset_dir,
        csv_dir=config.csv_dir,
        dataset=config.dataset,
        mode="test",
        split=config.split,
    )
    val_loader = DataLoader(
        val_data,
        batch_size=1,
        shuffle=False,
        num_workers=config.num_workers,
        collate_fn=collate_fn,
    )
    print(f"{config.dataset} split {config.split} | trainval {len(train_data)} | test {len(val_data)}")
    if args.train_missing:
        print(f"Masked {args.train_missing} in {train_data.n_masked}/{len(train_data)} trainval sequences")

    # Load model
    print("---------- Loading Model ----------")
    n_classes = len(train_data.classes)
    embedding_type = "pool"
    action_embeddings = np.load(ROOT / "embeddings" / f"{config.dataset}_actions_{embedding_type}.npy")
    action_embeddings = torch.from_numpy(action_embeddings).to(device).float()

    joint_embeddings = np.load(ROOT / "embeddings" / f"{config.dataset}_joints_{embedding_type}.npy")
    joint_embeddings = torch.from_numpy(joint_embeddings).to(device)
    joint_embedding_differences = (joint_embeddings.unsqueeze(1) - joint_embeddings.unsqueeze(0)) ** 2
    joint_embedding_distance = torch.sqrt(joint_embedding_differences.sum(dim=-1))
    joint_embeddings_distance_normalized = (joint_embedding_distance - joint_embedding_distance.min()) / (
        joint_embedding_distance.max() - joint_embedding_distance.min()
    )
    joint_embeddings_graph = (1 - joint_embeddings_distance_normalized).float()

    if config.pretrained_i3d:
        rgb_root = args.weights_root / config.vid_branch
        if config.vid_branch == "ASFormer":
            pretrained_i3d_path = rgb_root / "models" / config.dataset / f"split_{config.split}" / "epoch-120.model"
        elif config.vid_branch == "DiffAct":
            pretrained_i3d_path = rgb_root / "trained_models" / config.dataset / f"split_{config.split}" / "release.model"
        else:
            raise ValueError(f"Unsupported RGB branch: {config.vid_branch}")
        print("RGB checkpoint:", pretrained_i3d_path)

    if config.pretrained_skel:
        skel_root = args.weights_root / config.skel_branch / "result" / config.dataset / f"split{config.split}"
        if config.skel_branch == "DeST":
            pretrained_skel_path = skel_root / "best_test_model.prm"
        elif config.skel_branch == "TRGNet":
            pretrained_skel_path = skel_root / "best_test_F1_0.5_model.prm"
        else:
            raise ValueError(f"Unsupported skeleton branch: {config.skel_branch}")
        print("Skeleton checkpoint:", pretrained_skel_path)
    else:
        print("Training the skeleton branch from scratch")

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

    # Load the selected encoders before moving the model to the device.
    if config.pretrained_i3d:
        state_dict = load_state(pretrained_i3d_path)
        encoder = model.encoder_rgb if config.vid_branch == "ASFormer" else model.encoder_rgb.encoder
        load_part(encoder, state_dict, "encoder.", pretrained_i3d_path)
    if config.pretrained_skel:
        state_dict = load_state(pretrained_skel_path)
        load_part(model.SP, state_dict, "SP.", pretrained_skel_path)
        load_part(model.encoder_skel, state_dict, "STI.", pretrained_skel_path)
    model.to(device)

    # Freeze the pretrained encoders. DiffAct also freezes its projection.
    if config.pretrained_i3d:
        for param in model.encoder_rgb.parameters():
            param.requires_grad = False
    if config.pretrained_skel:
        for param in model.SP.parameters():
            param.requires_grad = False
        for param in model.encoder_skel.parameters():
            param.requires_grad = False

    frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    active_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total frozen parameters: {frozen_params}")
    print(f"Total trainable parameters: {active_params}")

    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    # Training log and best checkpoints
    begin_epoch = 0
    columns = ["epoch", "train_loss", "videos", "Acc", "Edit", "F1@10", "F1@25", "F1@50"]
    best_test_acc = best_test_F1_10 = best_test_F1_50 = best_test_all = None

    # Loss functions
    criterion_cls = ActionSegmentationLoss(
        tmse=config.tmse,
        gstmse=config.gstmse,
        tmse_weight=config.tmse_weight,
        gstmse_weight=config.gstmse_weight,
    ).to(device)
    pos_weight = train_data.positive_weight().to(device)
    criterion_bound = BoundaryRegressionLoss(pos_weight=pos_weight).to(device)
    criterion_contrast = KLLoss().to(device)

    print("---------- Start training ----------")
    with (result_path / "log.csv").open("w", newline="", encoding="utf8") as stream:
        log = csv.DictWriter(stream, fieldnames=columns)
        log.writeheader()
        for epoch in range(begin_epoch, config.max_epoch):
            start = time.time()
            train_loss = train(
                train_loader,
                model,
                action_embeddings,
                joint_embeddings_graph,
                criterion_cls,
                criterion_bound,
                criterion_contrast,
                config.lambda_b,
                optimizer,
                device,
                config.lambda_contrast,
                config.lambda_decoupled,
                config.lambda_kd,
            )
            train_time = time.time() - start

            start = time.time()
            val_loss, cls_acc, edit_score, segment_f1s = validate(
                val_loader,
                model,
                joint_embeddings_graph,
                criterion_cls,
                criterion_bound,
                config.lambda_b,
                device,
                config.boundary_th,
            )
            val_time = time.time() - start

            # The release CSV numbers epochs from 1.
            row = {
                "epoch": epoch + 1, "train_loss": train_loss, "videos": len(val_data),
                "Acc": cls_acc, "Edit": edit_score, "F1@10": segment_f1s[0],
                "F1@25": segment_f1s[1], "F1@50": segment_f1s[2],
            }
            log.writerow(row)
            stream.flush()
            print(f"epoch: {epoch + 1}  lr: {optimizer.param_groups[0]['lr']:.6f}  "
                  f"train time: {train_time:.2f}s  train loss: {train_loss:.6f}  "
                  f"val time: {val_time:.2f}s  val loss: {val_loss:.6f}")
            print(json.dumps(row), flush=True)

            # Start selection on the second epoch, except for single-epoch runs.
            if epoch > 0 or config.max_epoch == 1:
                if best_test_acc is None or cls_acc > best_test_acc["score"]:
                    best_test_acc = dict(score=cls_acc, **row)
                    torch.save(model.state_dict(), result_path / "best_test_acc_model.prm")

                if best_test_F1_10 is None or segment_f1s[0] > best_test_F1_10["score"]:
                    best_test_F1_10 = dict(score=segment_f1s[0], **row)
                    torch.save(model.state_dict(), result_path / "best_test_F1_0.1_model.prm")

                if best_test_F1_50 is None or segment_f1s[2] > best_test_F1_50["score"]:
                    best_test_F1_50 = dict(score=segment_f1s[2], **row)
                    torch.save(model.state_dict(), result_path / "best_test_F1_0.5_model.prm")

                score_all = cls_acc + edit_score + segment_f1s[0] + segment_f1s[1] + segment_f1s[2]
                if best_test_all is None or score_all > best_test_all["score"]:
                    best_test_all = dict(score=score_all, **row)
                    torch.save(model.state_dict(), result_path / "best_test_model.prm")

                best = {
                    "best_test_acc_model.prm": best_test_acc,
                    "best_test_F1_0.1_model.prm": best_test_F1_10,
                    "best_test_F1_0.5_model.prm": best_test_F1_50,
                    "best_test_model.prm": best_test_all,
                }
                (result_path / "best.json").write_text(json.dumps(best, indent=2) + "\n", encoding="utf8")

    print("Best accuracy:", best_test_acc)
    print("Best F1@10:", best_test_F1_10)
    print("Best F1@50:", best_test_F1_50)
    print("Best overall:", best_test_all)
    print(f"Total training time: {(time.time() - start_start) / 60:.2f} min")
    print("result_path:", result_path)


if __name__ == "__main__":
    main()
