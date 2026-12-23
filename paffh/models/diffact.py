import copy
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F


class EncoderModel(nn.Module):
    def __init__(self, num_layers, num_f_maps, input_dim, num_classes, kernel_size, normal_dropout_rate,
                 channel_dropout_rate, temporal_dropout_rate, feature_layer_indices=None):
        super(EncoderModel, self).__init__()
        self.num_classes = num_classes
        self.feature_layer_indices = feature_layer_indices
        self.dropout_channel = nn.Dropout2d(p=channel_dropout_rate)
        self.dropout_temporal = nn.Dropout2d(p=temporal_dropout_rate)
        self.conv_in = nn.Conv1d(input_dim, num_f_maps, 1)
        self.encoder = MixedConvAttModule(num_layers, num_f_maps, kernel_size, normal_dropout_rate)
        self.conv_out = nn.Conv1d(num_f_maps, num_classes, 1)

    def forward(self, x, get_features=False):
        if get_features:
            assert (self.feature_layer_indices is not None and len(self.feature_layer_indices) > 0)
            features = []
            if -1 in self.feature_layer_indices:
                features.append(x)
            x = self.dropout_channel(x.unsqueeze(3)).squeeze(3)
            x = self.dropout_temporal(x.unsqueeze(3).transpose(1, 2)).squeeze(3).transpose(1, 2)
            x, feature = self.encoder(self.conv_in(x), feature_layer_indices=self.feature_layer_indices)
            if feature is not None:
                features.append(feature)
            out = self.conv_out(x)
            if -2 in self.feature_layer_indices:
                features.append(F.softmax(out, 1))
            return out, torch.cat(features, 1)
        else:
            x = self.dropout_channel(x.unsqueeze(3)).squeeze(3)
            x = self.dropout_temporal(x.unsqueeze(3).transpose(1, 2)).squeeze(3).transpose(1, 2)
            out = self.conv_out(self.encoder(self.conv_in(x), feature_layer_indices=None))
            return out


class MixedConvAttModule(nn.Module):
    def __init__(self, num_layers, num_f_maps, kernel_size, dropout_rate):
        super(MixedConvAttModule, self).__init__()
        self.layers = nn.ModuleList([
            copy.deepcopy(MixedConvAttentionLayer(num_f_maps, kernel_size, 2**i, dropout_rate))
            for i in range(num_layers)
        ])

    def forward(self, x, feature_layer_indices=None):
        if feature_layer_indices is None:
            for layer in self.layers:
                x = layer(x)
            return x
        else:
            out = []
            for l_id, layer in enumerate(self.layers):
                x = layer(x)
                if l_id in feature_layer_indices:
                    out.append(x)
            if len(out) > 0:
                out = torch.cat(out, 1)
            else:
                out = None
            return x, out


class MixedConvAttentionLayer(nn.Module):
    def __init__(self, d_model, kernel_size, dilation, dropout_rate):
        super(MixedConvAttentionLayer, self).__init__()
        self.d_model = d_model
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.dropout_rate = dropout_rate
        self.padding = (self.kernel_size // 2) * self.dilation
        assert (self.kernel_size % 2 == 1)
        self.conv_block = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size, padding=self.padding, dilation=dilation), )
        self.att_linear_q = nn.Conv1d(d_model, d_model, 1)
        self.att_linear_k = nn.Conv1d(d_model, d_model, 1)
        self.att_linear_v = nn.Conv1d(d_model, d_model, 1)
        self.ffn_block = nn.Sequential(
            nn.Conv1d(d_model, d_model, 1),
            nn.ReLU(),
            nn.Conv1d(d_model, d_model, 1),
        )
        self.dropout = nn.Dropout(dropout_rate)
        self.norm = nn.InstanceNorm1d(d_model, track_running_stats=False)
        self.attn_indices = None

    def get_attn_indices(self, l, device):
        attn_indices = []
        for q in range(l):
            s = q - self.padding
            e = q + self.padding + 1
            step = max(self.dilation // 1, 1)
            indices = [i + self.padding for i in range(s, e, step)]
            attn_indices.append(indices)
        attn_indices = np.array(attn_indices)
        self.attn_indices = torch.from_numpy(attn_indices).long()
        self.attn_indices = self.attn_indices.to(device)

    def attention(self, x):
        if self.attn_indices is None:
            self.get_attn_indices(x.shape[2], x.device)
        else:
            if self.attn_indices.shape[0] < x.shape[2]:
                self.get_attn_indices(x.shape[2], x.device)
        flat_indicies = torch.reshape(self.attn_indices[:x.shape[2], :], (-1, ))
        x_q = self.att_linear_q(x)
        x_k = self.att_linear_k(x)
        x_v = self.att_linear_v(x)
        x_k = torch.index_select(F.pad(x_k, (self.padding, self.padding), 'constant', 0), 2,
                                 flat_indicies)
        x_v = torch.index_select(F.pad(x_v, (self.padding, self.padding), 'constant', 0), 2,
                                 flat_indicies)
        x_k = torch.reshape(x_k, (x_k.shape[0], x_k.shape[1], x_q.shape[2], self.attn_indices.shape[1]))
        x_v = torch.reshape(x_v, (x_v.shape[0], x_v.shape[1], x_q.shape[2], self.attn_indices.shape[1]))
        att = torch.einsum('n c l, n c l k -> n l k', x_q, x_k)
        padding_mask = torch.logical_and(self.attn_indices[:x.shape[2], :] >= self.padding,
                                         self.attn_indices[:x.shape[2], :] < att.shape[1] + self.padding)
        att = att / np.sqrt(self.d_model)
        att = att + torch.log(padding_mask + 1e-6)
        att = F.softmax(att, 2)
        att = att * padding_mask
        r = torch.einsum('n l k, n c l k -> n c l', att, x_v)
        return r

    def forward(self, x):
        x_drop = self.dropout(x)
        out1 = self.conv_block(x_drop)
        out2 = self.attention(x_drop)
        out = self.ffn_block(self.norm(out1 + out2))
        return x + out


class DiffAct_Encoder_Adapter(nn.Module):
    def __init__(self, dataset, in_channel, n_features, n_classes):
        super().__init__()
        encoder_params = {
            "num_layers": 10,
            "num_f_maps": 64,
            "input_dim": in_channel,
            "num_classes": n_classes,
            "kernel_size": 5,
            "normal_dropout_rate": 0.5,
            "channel_dropout_rate": 0.5,
            "temporal_dropout_rate": 0.5,
            "feature_layer_indices": [5, 7, 9]
        }
        self.encoder = EncoderModel(**encoder_params)
        diffact_feature_dim = len(encoder_params['feature_layer_indices']) * encoder_params['num_f_maps']
        self.out_proj = nn.Conv1d(diffact_feature_dim, n_features, kernel_size=1)
        nn.init.xavier_normal_(self.out_proj.weight, gain=0.1)

    def forward(self, x, mask):
        out_cls, extracted_features = self.encoder(x, get_features=True)
        out_feat = self.out_proj(extracted_features)
        out_cls = out_cls * mask
        out_feat = out_feat * mask
        return out_cls, out_feat
