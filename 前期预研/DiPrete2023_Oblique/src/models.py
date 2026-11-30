"""Actual SplineCNN value network and categorical planar-cut actor/critics.

The local actor/critic inputs have nine features and their outputs follow
the experiment's ordered set of line angles.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.distributions import Categorical
from torch_geometric.data import Data
from torch_geometric.nn import SplineConv


PSEUDO_COORDINATE_SCALE = 32.0


class SafeBatchNorm1d(nn.BatchNorm1d):
    """Also permit a one-node debug graph using the running statistics."""
    def forward(self, values: Tensor) -> Tensor:
        if self.training and values.shape[0] < 2:
            return F.batch_norm(values, self.running_mean, self.running_var,
                                self.weight, self.bias, False, self.momentum, self.eps)
        return super().forward(values)


def compute_pseudo_coordinates(node_positions: Tensor, edge_index: Tensor,
                               scale: float = PSEUDO_COORDINATE_SCALE) -> Tensor:
    """Relative edge vectors in [0,1]^2 using one fixed dataset coordinate unit.

    Translation is removed but absolute length is retained: the paper's area
    variance reward depends on uniform scale. The default unit 32 covers the
    released core (max extent 15) and external sample (max extent 20).
    Overflow is rejected, never clipped into an apparently valid coordinate.
    """
    if node_positions.ndim != 2 or node_positions.shape[1] != 2:
        raise ValueError("node_positions must have shape (N, 2)")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape (2, E)")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("The fixed pseudo-coordinate scale must be positive and finite")
    if edge_index.numel() == 0:
        return node_positions.new_empty((0, 2))
    offsets = node_positions[edge_index[0]] - node_positions[edge_index[1]]
    if not torch.isfinite(offsets).all():
        raise ValueError("Nonfinite edge offsets")
    tolerance = 8 * torch.finfo(node_positions.dtype).eps * scale
    if (offsets.abs() > scale + tolerance).any():
        raise ValueError(f"Edge offsets exceed fixed pseudo-coordinate scale {scale}; configure a new dataset encoding")
    return (0.5 + 0.5 * offsets / scale).clamp(0.0, 1.0)


def build_pyg_data(node_features, edge_index, node_positions, device="cpu",
                   pseudo_coordinate_scale=PSEUDO_COORDINATE_SCALE) -> Data:
    features = torch.as_tensor(node_features, dtype=torch.float32, device=device)
    edges = torch.as_tensor(edge_index, dtype=torch.long, device=device)
    positions = torch.as_tensor(node_positions, dtype=torch.float32, device=device)
    if features.ndim != 2 or features.shape[1] != 3:
        raise ValueError("node_features must contain three node classes, shape (N, 3)")
    if features.shape[0] < 1 or positions.shape != (features.shape[0], 2):
        raise ValueError("Require aligned nonempty node features and positions")
    if edges.ndim != 2 or edges.shape[0] != 2:
        raise ValueError("edge_index must have shape (2, E)")
    if edges.numel() and (edges.min() < 0 or edges.max() >= features.shape[0]):
        raise ValueError("An edge points to a nonexistent node")
    if not torch.isfinite(features).all() or not torch.isfinite(positions).all():
        raise ValueError("Nonfinite graph data")
    return Data(x=features, edge_index=edges, pos=positions,
                edge_attr=compute_pseudo_coordinates(positions, edges, pseudo_coordinate_scale))


def get_model_vertex_mask(is_model_vertex, device="cpu") -> Tensor:
    return torch.as_tensor(is_model_vertex, dtype=torch.bool, device=device)


class SplineResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, edge_dim: int = 2):
        super().__init__()
        self.conv1 = SplineConv(in_channels, out_channels, dim=edge_dim, kernel_size=5)
        self.norm1 = SafeBatchNorm1d(out_channels)
        self.conv2 = SplineConv(out_channels, out_channels, dim=edge_dim, kernel_size=5)
        self.norm2 = SafeBatchNorm1d(out_channels)
        # Each paper block changes channels; its shortcut is another SplineConv.
        self.skip = SplineConv(in_channels, out_channels, dim=edge_dim, kernel_size=5)
        self.skip_norm = SafeBatchNorm1d(out_channels)

    def forward(self, features: Tensor, edges: Tensor, pseudo: Tensor) -> Tensor:
        residual = self.skip_norm(self.skip(features, edges, pseudo))
        values = F.elu(self.norm1(self.conv1(features, edges, pseudo)))
        values = self.norm2(self.conv2(values, edges, pseudo))
        return F.elu(values + residual)


class ValueNetwork(nn.Module):
    """3->64, seven residual blocks, and one value per triangulation node."""
    CHANNELS = (128, 256, 128, 64, 32, 16, 8)

    def __init__(self, in_features: int = 3, edge_dim: int = 2):
        super().__init__()
        if in_features != 3 or edge_dim != 2:
            raise ValueError("The planar network requires three node classes and 2D edges")
        self.input_conv = SplineConv(in_features, 64, dim=edge_dim, kernel_size=5)
        self.input_norm = SafeBatchNorm1d(64)
        layers, previous = [], 64
        for channels in self.CHANNELS:
            layers.append(SplineResidualBlock(previous, channels, edge_dim))
            previous = channels
        self.blocks = nn.ModuleList(layers)
        self.output_conv = SplineConv(previous, 1, dim=edge_dim, kernel_size=5)

    def forward(self, features: Tensor, edges: Tensor, pseudo: Tensor) -> Tensor:
        values = F.elu(self.input_norm(self.input_conv(features, edges, pseudo)))
        for block in self.blocks:
            values = block(values, edges, pseudo)
        return self.output_conv(values, edges, pseudo)


class ActorNetwork(nn.Module):
    """9->256->128->64->K, with the paper's final ReLU as the default.

    The paper specifies a ReLU after each actor layer but does not publish its
    conversion of the final outputs into probabilities. We explicitly retain
    softmax/Categorical for that conversion. A positive final bias is an
    initialization choice, not a claimed author setting: it avoids starting
    with two inactive ReLU outputs. Legacy v2 weights use ``linear`` instead.
    """
    OUTPUT_ACTIVATIONS = ("paper_relu", "linear")
    PAPER_OUTPUT_BIAS_INIT = 1.0

    def __init__(self, obs_dim: int = 9, action_dim: int = 2,
                 output_activation: str = "paper_relu"):
        super().__init__()
        if output_activation not in self.OUTPUT_ACTIVATIONS:
            raise ValueError(f"Unsupported actor output activation: {output_activation!r}")
        self.output_activation = output_activation
        self.layers = nn.Sequential(nn.Linear(obs_dim, 256), nn.ReLU(),
                                    nn.Linear(256, 128), nn.ReLU(),
                                    nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, action_dim))
        if self.output_activation == "paper_relu":
            nn.init.constant_(self.layers[-1].bias, self.PAPER_OUTPUT_BIAS_INIT)

    def forward(self, observation: Tensor) -> Tensor:
        output = self.layers(observation)
        return F.relu(output) if self.output_activation == "paper_relu" else output

    @property
    def parameterization(self) -> dict:
        return {"output_activation": self.output_activation,
                "probability_mapping": "softmax_categorical",
                "output_bias_initialization": self.PAPER_OUTPUT_BIAS_INIT
                if self.output_activation == "paper_relu" else "torch_linear_default"}

    def probabilities_and_log_probabilities(self, observation: Tensor) -> tuple[Tensor, Tensor]:
        log_probabilities = F.log_softmax(self(observation), dim=-1)
        return log_probabilities.exp(), log_probabilities

    def sample_action(self, observation: Tensor) -> tuple[Tensor, Tensor]:
        distribution = Categorical(logits=self(observation))
        action = distribution.sample()
        return action, distribution.log_prob(action)

    def get_deterministic_action(self, observation: Tensor) -> Tensor:
        return self(observation).argmax(dim=-1)


class CriticNetwork(nn.Module):
    def __init__(self, obs_dim: int = 9, action_dim: int = 2):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(obs_dim, 256), nn.ReLU(),
                                    nn.Linear(256, 128), nn.ReLU(),
                                    nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, action_dim))

    def forward(self, observation: Tensor) -> Tensor:
        return self.layers(observation)
