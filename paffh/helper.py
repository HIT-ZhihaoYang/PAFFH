"""Single-epoch training, validation and test loops."""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from .losses import (create_logits, generate_segment_features, segment_video_labels,
                     unified_decoupled_proto_loss)
from .metrics import BoundaryRefinement, ScoreMeter


def train(
        train_loader: DataLoader,
        model: nn.Module,
        action_embeddings_data,
        joint_graph,
        criterion_cls: nn.Module,
        criterion_bound: nn.Module,
        criterion_contrast: nn.Module,
        lambda_bound_loss: float,
        optimizer: optim.Optimizer,
        device: str,
        lambda_contrast: float,
        lambda_decoupled: float,
        lambda_kd: float,
) -> float:
    model.train()
    total_loss, samples = 0.0, 0

    for sample in tqdm(train_loader, desc="Training", leave=False):
        x = sample["featureI3D"].to(device)
        s = sample["skeleton"].to(device)
        t = sample["label"].to(device)
        b = sample["boundary"].to(device)
        mask = sample["mask"].to(device)
        has_feature = sample["has_feature"].to(device)
        has_skeleton = sample["has_skeleton"].to(device)

        optimizer.zero_grad()
        (output_cls, output_bound, output_feature, logit_scale,
         sh_rgb, pr_rgb, sh_skel, pr_skel, _, _, loss_kd) = model(
            x, s, mask, joint_graph, has_feature, has_skeleton
        )

        loss = 0.0
        for out in output_cls:
            loss += criterion_cls(out, t, s) / len(output_cls)
        for out in output_bound:
            loss += lambda_bound_loss * criterion_bound(out, b, mask) / len(output_bound)

        if lambda_contrast:
            t_segment = segment_video_labels(sample["label"])
            label = [item[0] for video in t_segment for item in video]
            if label:
                ids = torch.as_tensor(label, device=device)
                action_embedding = action_embeddings_data[ids]
                action_feature = generate_segment_features(output_feature[0], t_segment, device)
                logits_per_image, logits_per_text = create_logits(
                    action_feature, action_embedding, logit_scale
                )
                ground_truth = (ids[:, None] == ids[None, :]).to(action_feature.dtype)
                loss_imgs = criterion_contrast(logits_per_image, ground_truth)
                loss_texts = criterion_contrast(logits_per_text, ground_truth)
                if not (torch.isnan(loss_imgs) or torch.isnan(loss_texts)):
                    loss += lambda_contrast * ((loss_imgs + loss_texts) / 2)

        loss_dec = unified_decoupled_proto_loss(
            sh_rgb, sh_skel, pr_rgb, pr_skel, model.shared_prototypes, t, mask
        )
        if not torch.isnan(loss_dec):
            loss += lambda_decoupled * loss_dec
        loss = loss + lambda_kd * loss_kd
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite PAFFH training loss")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()

        batch_size = x.shape[0]
        total_loss += loss.item() * batch_size
        samples += batch_size
        del output_cls, output_bound, output_feature, loss

    if not samples:
        raise ValueError("No training batches")
    return total_loss / samples


@torch.no_grad()
def validate(val_loader, model, joint_graph, criterion_cls, criterion_bound,
             lambda_bound_loss, device, boundary_th):
    model.eval()
    postprocessor = BoundaryRefinement(boundary_th)
    scores = ScoreMeter(val_loader.dataset.classes)
    total_loss = 0.0

    for sample in tqdm(val_loader, desc="Validation", leave=False):
        x = sample["featureI3D"].to(device)
        s = sample["skeleton"].to(device)
        t = sample["label"].to(device)
        b = sample["boundary"].to(device)
        mask = sample["mask"].to(device)
        has_feature = sample["has_feature"].to(device)
        has_skeleton = sample["has_skeleton"].to(device)

        output_cls, output_bound = model(x, s, mask, joint_graph, has_feature, has_skeleton)
        loss = criterion_cls(output_cls, t, s)
        loss += lambda_bound_loss * criterion_bound(output_bound, b, mask)
        total_loss += loss.item() * x.shape[0]

        refined = postprocessor(output_cls.cpu().numpy(), output_bound.cpu().numpy(),
                                sample["mask"].numpy())
        scores.update(refined, sample["label"].numpy())

    if not scores.n_videos:
        raise ValueError("No validation videos")
    cls_acc, edit_score, segment_f1s = scores.get_scores()
    return total_loss / scores.n_videos, cls_acc, edit_score, segment_f1s


@torch.no_grad()
def evaluate(loader, model, joint_graph, device, boundary_th, test_mode):
    model.eval()
    postprocessor = BoundaryRefinement(boundary_th)
    scores = ScoreMeter(loader.dataset.classes)

    for sample in tqdm(loader, desc="Testing", leave=False):
        if test_mode == "missing_rgb":
            sample["has_feature"].zero_()
        elif test_mode == "missing_skel":
            if not sample["has_feature"].item():
                continue  # LARa sequences without RGB would have no remaining stream.
            sample["has_skeleton"].zero_()

        x = sample["featureI3D"].to(device)
        s = sample["skeleton"].to(device)
        mask = sample["mask"].to(device)
        has_feature = sample["has_feature"].to(device)
        has_skeleton = sample["has_skeleton"].to(device)
        output_cls, output_bound = model(x, s, mask, joint_graph, has_feature, has_skeleton)
        refined = postprocessor(output_cls.cpu().numpy(), output_bound.cpu().numpy(),
                                sample["mask"].numpy())
        scores.update(refined, sample["label"].numpy())

    if not scores.n_videos:
        raise ValueError("No eligible test videos")
    cls_acc, edit_score, segment_f1s = scores.get_scores()
    return {
        "videos": scores.n_videos, "Acc": cls_acc, "Edit": edit_score,
        "F1@10": segment_f1s[0], "F1@25": segment_f1s[1], "F1@50": segment_f1s[2],
    }
