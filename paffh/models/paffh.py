from typing import Optional, Tuple
import copy
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .asformer import Encoder
from .diffact import DiffAct_Encoder_Adapter
from .temporal import Decoder, SingleStageTCN, exponential_decrease
from . import dest, trgnet


class PrototypicalDecouplingModule(nn.Module):
    def __init__(self, n_features, n_classes):
        super().__init__()
        self.shared_proj = nn.Conv1d(n_features, n_features, 1)
        self.private_proj = nn.Conv1d(n_features, n_features, 1)
        self.refine_layer = nn.Sequential(nn.Conv1d(n_features, n_features, 1),
                                          nn.BatchNorm1d(n_features), nn.ReLU(inplace=True))
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x, shared_prototypes, temperature):
        """
        x: Input stream features [B, C, T]
        shared_prototypes: Shared class prototypes [K, C]
        """
        f_shared = self.shared_proj(x)
        f_private = self.private_proj(x)
        f_shared_n = F.normalize(f_shared, p=2, dim=1)
        p_shared_n = F.normalize(shared_prototypes, p=2, dim=1)
        sim_matrix = torch.einsum('bct,kc->bkt', f_shared_n, p_shared_n) / temperature
        attn_weights = F.softmax(sim_matrix, dim=1)
        reconstructed_semantic = torch.einsum('bkt,kc->bct', attn_weights, shared_prototypes)
        f_shared_refined = f_shared + self.alpha * self.refine_layer(reconstructed_semantic)
        reliability, _ = torch.max(sim_matrix, dim=1, keepdim=True)
        return f_shared_refined, f_private, reliability, sim_matrix


class PAFFH(nn.Module):
    """Fuse RGB and skeleton features and predict frame labels and boundaries."""
    def __init__(self, in_channel, n_features, n_classes, n_layers, n_refine_layers, n_stages_asb,
                 n_stages_brb, SFI_layer, dataset, device, rgb_branch, skel_branch):
        super().__init__()
        node = {"LARA": 19, "FineFS": 17, "gtea": 42, "50salads": 42}[dataset]
        self.rgb_inchannel = 2048
        self.in_channel = in_channel
        self.channel_masking_rate = 0.5 if dataset == "gtea" else 0.3
        self.dataset_name = dataset
        self.logit_scale = nn.Parameter(torch.ones(1) * np.log(1 / 0.07))
        self.shared_prototypes = nn.Parameter(torch.randn(n_classes, n_features))
        nn.init.xavier_uniform_(self.shared_prototypes)
        self.temp = nn.Parameter(torch.ones(1) * 0.1)
        self.decouple_rgb = PrototypicalDecouplingModule(n_features, n_classes)
        self.decouple_skel = PrototypicalDecouplingModule(n_features, n_classes)

        # Retain the original state dictionary layout for existing PAFFH checkpoints.
        self.fusion_norm = nn.InstanceNorm1d(n_features, affine=True)
        self.fuse_scale = nn.Parameter(torch.ones(1))
        self.kd_proj_rgb = nn.Conv1d(n_features, n_features, kernel_size=3, padding=1)
        self.kd_proj_skel = nn.Conv1d(n_features, n_features, kernel_size=3, padding=1)
        self.fusion_proj = nn.Sequential(nn.Conv1d(n_features, n_features, kernel_size=1),
                                         nn.BatchNorm1d(n_features), nn.ReLU(inplace=True),
                                         nn.Dropout(0.5))
        if rgb_branch == 'DiffAct':
            self.encoder_rgb = DiffAct_Encoder_Adapter(dataset, in_channel=self.rgb_inchannel,
                                                       n_features=n_features, n_classes=n_classes)
        elif rgb_branch == 'ASFormer':
            self.encoder_rgb = Encoder(n_layers, 2, 2, n_features, self.rgb_inchannel, n_classes,
                                       self.channel_masking_rate, att_type='sliding_att', alpha=1,
                                       device=device)
        else:
            raise ValueError(f"Unknown RGB branch: {rgb_branch}")

        skeleton = {'DeST': dest, 'TRGNet': trgnet}[skel_branch]
        self.SP = skeleton.MultiScale_GraphConv(13, in_channel, n_features, dataset)
        self.encoder_skel = skeleton.STI(node, n_features, n_features, n_features, n_layers, SFI_layer)
        self.conv_cls = nn.Conv1d(n_features, n_classes, 1)
        self.conv_bound = nn.Conv1d(n_features, 1, 1)
        self.conv_feature = nn.Conv1d(n_features, 768, 1)
        asb = [
            copy.deepcopy(
                Decoder(n_classes, n_features, n_classes, n_refine_layers,
                        alpha=exponential_decrease(s))) for s in range(n_stages_asb - 1)
        ]
        conv_asb_feature = [nn.Conv1d(n_features, 768, 1) for s in range(n_stages_asb - 1)]
        brb = [SingleStageTCN(1, n_features, 1, n_refine_layers) for _ in range(n_stages_brb - 1)]
        self.asb = nn.ModuleList(asb)
        self.brb = nn.ModuleList(brb)
        self.conv_asb_feature = nn.ModuleList(conv_asb_feature)
        self.activation_asb = nn.Softmax(dim=1)
        self.activation_brb = nn.Sigmoid()

    def forward(self, x: torch.Tensor, s: torch.Tensor, mask: torch.Tensor, joint_graph,
                has_feature: Optional[torch.Tensor] = None,
                has_skeleton: Optional[torch.Tensor] = None) -> Tuple:
        # RGB channel regularization preserves the stream availability flags.
        if self.training and self.dataset_name == 'gtea':
            channel_mask_rate = 0.5
        elif self.training and self.dataset_name == '50salads':
            channel_mask_rate = 0.6
        else:
            channel_mask_rate = 0.0
        mask_c = (torch.rand(x.size(0), x.size(1), 1, device=x.device) > channel_mask_rate).float()
        x = x * mask_c
        feature_skeleton = self.SP(s, joint_graph) * mask.unsqueeze(3)
        feature_skeleton = self.encoder_skel(feature_skeleton, mask)
        B = feature_skeleton.shape[0]
        _, feature_rgb = self.encoder_rgb(x, mask)
        if has_feature is None:
            has_feature = torch.ones(B, device=x.device)
        if has_skeleton is None:
            has_skeleton = torch.ones(B, device=x.device)
        mask_f = has_feature.view(B, 1, 1)
        mask_s = has_skeleton.view(B, 1, 1)
        feature_rgb = feature_rgb * mask_f
        feature_skeleton = feature_skeleton * mask_s
        sh_rgb, pr_rgb, rel_rgb, sim_rgb = self.decouple_rgb(feature_rgb, self.shared_prototypes,
                                                             self.temp)
        sh_skel, pr_skel, rel_skel, sim_skel = self.decouple_skel(feature_skeleton,
                                                                  self.shared_prototypes, self.temp)
        loss_kd = torch.tensor(0.0, device=x.device)

        if self.training:
            weights = F.softmax(torch.cat([rel_rgb * mask_f, rel_skel * mask_s], dim=1), dim=1)
            w_rgb, w_skel = torch.chunk(weights, 2, dim=1)
            f_fuse_shared = w_rgb * sh_rgb + w_skel * sh_skel
            f_fuse_private = w_rgb * pr_rgb + w_skel * pr_skel
            feature_fuse = f_fuse_shared + f_fuse_private
            # Both single-stream heads predict the detached fused representation.
            teacher_f = feature_fuse.detach()
            student_rgb = self.kd_proj_rgb(sh_rgb + pr_rgb)
            student_skel = self.kd_proj_skel(sh_skel + pr_skel)
            loss_kd_rgb = F.mse_loss(student_rgb, teacher_f, reduction='none').mean(dim=1)
            loss_kd_skel = F.mse_loss(student_skel, teacher_f, reduction='none').mean(dim=1)
            loss_kd = ((loss_kd_rgb + loss_kd_skel) * mask.squeeze(1)).sum() / (mask.sum() * 2 + 1e-6)

        elif (has_feature == 0).any():
            # Evaluation processes one video at a time.
            feature_fuse = self.kd_proj_skel(sh_skel + pr_skel)
        elif (has_skeleton == 0).any():
            feature_fuse = self.kd_proj_rgb(sh_rgb + pr_rgb)
        else:
            weights = F.softmax(torch.cat([rel_rgb * mask_f, rel_skel * mask_s], dim=1), dim=1)
            w_rgb, w_skel = torch.chunk(weights, 2, dim=1)
            feature_fuse = (w_rgb * sh_rgb + w_skel * sh_skel) + (w_rgb * pr_rgb + w_skel * pr_skel)
        feature = feature_fuse
        out_cls = self.conv_cls(feature)
        out_feature = self.conv_feature(feature)
        out_bound = self.conv_bound(feature)
        if self.training:
            outputs_cls = [out_cls]
            outputs_bound = [out_bound]
            outputs_feature = [out_feature]
            for as_stage, conv_stage in zip(self.asb, self.conv_asb_feature):
                out_cls, feature = as_stage(self.activation_asb(out_cls) * mask, feature * mask, mask)
                out_feature = conv_stage(feature)
                outputs_cls.append(out_cls)
                outputs_feature.append(out_feature)
            for br_stage in self.brb:
                out_bound = br_stage(self.activation_brb(out_bound), mask)
                outputs_bound.append(out_bound)
            return (outputs_cls, outputs_bound, outputs_feature, self.logit_scale, sh_rgb, pr_rgb,
                    sh_skel, pr_skel, sim_rgb, sim_skel, loss_kd)
        else:
            for as_stage in self.asb:
                out_cls, _ = as_stage(self.activation_asb(out_cls) * mask, feature * mask, mask)
            for br_stage in self.brb:
                out_bound = br_stage(self.activation_brb(out_bound), mask)
            return (out_cls, out_bound)
