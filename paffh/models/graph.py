import numpy as np
import torch
from torch import nn


def k_adjacency(A, k, with_self=False, self_factor=1):
    assert isinstance(A, np.ndarray)
    I = np.eye(len(A), dtype=A.dtype)
    if k == 0:
        return I
    Ak = np.minimum(np.linalg.matrix_power(A + I, k), 1) \
       - np.minimum(np.linalg.matrix_power(A + I, k - 1), 1)
    if with_self:
        Ak += (self_factor * I)
    return Ak


def normalize_adjacency_matrix(A):
    node_degrees = A.sum(-1)
    degs_inv_sqrt = np.power(node_degrees, -0.5)
    norm_degs_matrix = np.eye(len(node_degrees)) * degs_inv_sqrt
    return (norm_degs_matrix @ A @ norm_degs_matrix).astype(np.float32)


def get_adjacency_matrix(edges, num_nodes=25):
    A = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    for edge in edges:
        A[edge] = 1.
    return A


class Graph:
    def __init__(self, layout):
        self.get_edge(layout)

    def get_edge(self, layout):
        if layout == 'LARA':
            self.num_node = 19
            self.inward = [(1, 0), (2, 1), (3, 2), (4, 3), (5, 0), (6, 5), (7, 6), (8, 7), (9, 0),
                           (10, 9), (11, 9), (12, 11), (13, 12), (14, 13), (15, 9), (16, 15), (17, 16),
                           (18, 17)]
            self.outward = [(j, i) for (i, j) in self.inward]
            self.neighbor = self.inward + self.outward
        elif layout == 'gtea' or layout == '50salads':
            self.num_node = 42
            self.inward = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
                           (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16),
                           (0, 17), (17, 18), (18, 19), (19, 20), (21, 22), (22, 23), (23, 24), (24, 25),
                           (21, 26), (26, 27), (27, 28), (28, 29), (21, 30), (30, 31), (31, 32),
                           (32, 33), (21, 34), (34, 35), (35, 36), (36, 37), (21, 38), (38, 39),
                           (39, 40), (40, 41)]
            self.outward = [(j, i) for (i, j) in self.inward]
            self.neighbor = self.inward + self.outward
        elif layout == 'FineFS':
            self.num_node = 17
            self.inward = [(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6), (0, 7), (7, 8), (8, 9),
                           (9, 10), (8, 11), (11, 12), (12, 13), (8, 14), (14, 15), (15, 16)]
            self.outward = [(j, i) for (i, j) in self.inward]
            self.neighbor = self.inward + self.outward
        else:
            raise ValueError("Do Not Exist This Layout.")


class MLP(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0):
        super().__init__()
        channels = [in_channels] + out_channels
        self.layers = nn.ModuleList()
        for i in range(1, len(channels)):
            if dropout > 0.001:
                self.layers.append(nn.Dropout(p=dropout))
            self.layers.append(nn.Conv2d(channels[i - 1], channels[i], kernel_size=1))
            self.layers.append(nn.BatchNorm2d(channels[i]))
            self.layers.append(nn.ReLU(inplace=True))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
