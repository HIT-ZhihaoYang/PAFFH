import numpy as np
import torch
from torch import nn
from .graph import Graph, MLP, k_adjacency, normalize_adjacency_matrix, get_adjacency_matrix
from .temporal import AttModule


class MultiScale_GraphConv(nn.Module):
    def __init__(self, num_scales, in_channels, out_channels, dataset, disentangled_agg=True,
                 use_mask=True, dropout=0):
        super().__init__()
        self.graph = Graph(layout=dataset)
        neighbor = self.graph.neighbor
        self.num_scales = num_scales
        A_binary = get_adjacency_matrix(neighbor, self.graph.num_node)
        if disentangled_agg:
            A_powers = [k_adjacency(A_binary, k, with_self=True) for k in range(num_scales)]
            A_powers = np.concatenate([normalize_adjacency_matrix(g) for g in A_powers])
        else:
            A_powers = [A_binary + np.eye(len(A_binary)) for k in range(num_scales)]
            A_powers = [normalize_adjacency_matrix(g) for g in A_powers]
            A_powers = [np.linalg.matrix_power(g, k) for k, g in enumerate(A_powers)]
            A_powers = np.concatenate(A_powers)
        self.A_powers = torch.Tensor(A_powers)
        self.use_mask = use_mask
        if use_mask:
            self.A_res = nn.init.uniform_(nn.Parameter(torch.Tensor(self.A_powers.shape)), -1e-6, 1e-6)
        self.mlp = MLP(in_channels * num_scales, [out_channels], dropout=dropout)

    def forward(self, x, jg=None):
        x = x.transpose(2, 3)
        N, C, T, V = x.shape
        self.A_powers = self.A_powers.to(x.device)
        A = self.A_powers.to(x.dtype)
        if self.use_mask:
            A = A + self.A_res.to(x.dtype)
        support = torch.einsum('vu,nctu->nctv', A, x)
        support = support.view(N, C, T, self.num_scales, V)
        support = support.permute(0, 3, 1, 2, 4).contiguous().view(N, self.num_scales * C, T, V)
        out = self.mlp(support)
        return out


class SFI(nn.Module):
    def __init__(self, in_channel, n_features):
        super().__init__()
        self.conv_s = nn.Conv1d(in_channel, n_features, 1)
        self.softmax = nn.Softmax(dim=-1)
        self.ff = nn.Sequential(nn.Linear(n_features, n_features), nn.GELU(), nn.Dropout(0.3),
                                nn.Linear(n_features, n_features))

    def forward(self, feature_s, feature_t, mask):
        feature_s = feature_s.permute(0, 2, 1)
        n, c, t = feature_s.shape
        feature_s = self.conv_s(feature_s)
        map = self.softmax(torch.einsum("nct,ndt->ncd", feature_s, feature_t) / t)
        feature_cross = torch.einsum("ncd,ndt->nct", map, feature_t)
        feature_cross = feature_cross + feature_t
        feature_cross = feature_cross.permute(0, 2, 1)
        feature_cross = self.ff(feature_cross).permute(0, 2, 1) + feature_t
        return feature_cross * mask


class STI(nn.Module):
    def __init__(self, node, in_channel, n_features, out_channel, num_layers, SFI_layer,
                 channel_masking_rate=0.3, alpha=1):
        super().__init__()
        self.SFI_layer = SFI_layer
        num_SFI_layers = len(SFI_layer)
        self.channel_masking_rate = channel_masking_rate
        self.dropout = nn.Dropout2d(p=channel_masking_rate)
        self.conv_in = nn.Conv2d(in_channel, num_SFI_layers + 1, kernel_size=1)
        self.conv_t = nn.Conv1d(node, n_features, 1)
        self.SFI_layers = nn.ModuleList([SFI(node, n_features) for i in range(num_SFI_layers)])
        self.layers = nn.ModuleList(
            [AttModule(2**i, n_features, n_features, 'encoder', alpha) for i in range(num_layers)])
        self.conv_out = nn.Conv1d(n_features, out_channel, 1)

    def forward(self, x, mask):
        if self.channel_masking_rate > 0:
            x = self.dropout(x)
        count = 0
        x = self.conv_in(x)
        feature_s, feature_t = torch.split(x, (len(self.SFI_layers), 1), dim=1)
        feature_t = feature_t.squeeze(1).permute(0, 2, 1)
        feature_st = self.conv_t(feature_t)
        for index, layer in enumerate(self.layers):
            if index in self.SFI_layer:
                feature_st = self.SFI_layers[count](feature_s[:, count, :], feature_st, mask)
                count += 1
            feature_st = layer(feature_st, None, mask)
        feature_st = self.conv_out(feature_st)
        return feature_st * mask
