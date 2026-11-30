"""SAC for a configurable set of line angles with a SplineCNN vertex value.

Q targets bootstrap from slow target V. Only the chosen CAD node is fitted
to E_pi[min(Q1,Q2)-alpha log pi]. Actor losses exactly sum over the directions,
so their Q differences retain a gradient path through action probabilities.
Graph batches retain the actual selected node index, including PyG offsets.
"""
from __future__ import annotations

from collections import deque
import copy
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Batch

from geometry import DEFAULT_CUT_ANGLES, normalize_cut_angles
from models import (PSEUDO_COORDINATE_SCALE, ActorNetwork, CriticNetwork,
                    ValueNetwork, build_pyg_data, get_model_vertex_mask)


def categorical_actor_loss(probabilities, log_probabilities, q_values, alpha):
    """Exact expectation over actions; hold Q fixed while fitting the policy."""
    return (probabilities * (alpha * log_probabilities - q_values.detach())).sum(dim=-1).mean()


class SACAgent:
    CHECKPOINT_VERSION = 4
    OBSERVATION_SCHEMA = "zip_unit_vectors_ccw_angle_bbox_ratio_v1"

    def __init__(self, obs_dim=9, action_dim=None, gnn_in_features=3, gnn_edge_dim=2,
                 lr_actor=3e-4, lr_critic=3e-4, lr_value=3e-4,
                 gamma=0.99, tau=0.005, alpha=0.2, device="cpu",
                 replay_buffer_size=100000, batch_size=64, seed=0,
                 observation_schema=OBSERVATION_SCHEMA,
                 pseudo_coordinate_scale=PSEUDO_COORDINATE_SCALE,
                 actor_output_activation="paper_relu", action_angles=DEFAULT_CUT_ANGLES):
        action_angles = normalize_cut_angles(action_angles)
        if obs_dim != 9 or (action_dim is not None and action_dim != len(action_angles)):
            raise ValueError("Expected nine local features and one output per angle")
        action_dim = len(action_angles)
        if batch_size < 1 or replay_buffer_size < batch_size:
            raise ValueError("Require 1 <= batch_size <= replay_buffer_size")
        if not 0 <= gamma <= 1 or not 0 < tau <= 1 or alpha < 0:
            raise ValueError("Invalid SAC discount, target update or entropy coefficient")
        if observation_schema != self.OBSERVATION_SCHEMA:
            raise ValueError("Unsupported local observation encoding")
        if not np.isfinite(pseudo_coordinate_scale) or pseudo_coordinate_scale <= 0:
            raise ValueError("A fixed positive pseudo-coordinate scale is required")
        if actor_output_activation not in ActorNetwork.OUTPUT_ACTIVATIONS:
            raise ValueError("Unsupported actor output activation")
        self.config = dict(obs_dim=obs_dim, action_dim=action_dim,
                           gnn_in_features=gnn_in_features, gnn_edge_dim=gnn_edge_dim,
                           lr_actor=lr_actor, lr_critic=lr_critic, lr_value=lr_value,
                           gamma=gamma, tau=tau, alpha=alpha,
                           replay_buffer_size=replay_buffer_size, batch_size=batch_size, seed=seed,
                           observation_schema=observation_schema,
                           pseudo_coordinate_scale=float(pseudo_coordinate_scale),
                           actor_output_activation=actor_output_activation, action_angles=action_angles)
        self.device = torch.device(device)
        self.gamma, self.tau, self.alpha = gamma, tau, alpha
        self.batch_size, self.action_dim = batch_size, action_dim
        self._replay_random = random.Random(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        self.value_net = ValueNetwork(gnn_in_features, gnn_edge_dim).to(self.device)
        self.target_value_net = copy.deepcopy(self.value_net).to(self.device)
        self.target_value_net.requires_grad_(False)
        self.target_value_net.eval()
        self.actor = ActorNetwork(obs_dim, action_dim,
                                  output_activation=actor_output_activation).to(self.device)
        self.critic1 = CriticNetwork(obs_dim, action_dim).to(self.device)
        self.critic2 = CriticNetwork(obs_dim, action_dim).to(self.device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic1_optimizer = torch.optim.Adam(self.critic1.parameters(), lr=lr_critic)
        self.critic2_optimizer = torch.optim.Adam(self.critic2.parameters(), lr=lr_critic)
        self.value_optimizer = torch.optim.Adam(self.value_net.parameters(), lr=lr_value)
        self.replay_buffer = deque(maxlen=replay_buffer_size)
        self.total_steps, self.update_steps = 0, 0
        self.metadata = {}
        self.checkpoint_metadata = self.metadata
        self.loaded_checkpoint_version = None

    def _data(self, graph):
        data = build_pyg_data(graph["node_features"], graph["edge_index"],
                              graph["node_positions"], "cpu",
                              pseudo_coordinate_scale=self.config["pseudo_coordinate_scale"])
        mask = get_model_vertex_mask(graph["is_model_vertex"], "cpu")
        if mask.shape != (data.num_nodes,) or not mask.any():
            raise ValueError("Every active graph must contain at least one CAD model vertex")
        data.model_vertex_mask = mask
        return data

    def _batch(self, graphs):
        return Batch.from_data_list([self._data(graph) for graph in graphs]).to(self.device)

    @staticmethod
    def _finite(value, name):
        if not torch.isfinite(value).all():
            raise FloatingPointError(f"Nonfinite {name}; stopping rather than hiding training failure")

    def select_vertex(self, node_features, edge_index, node_positions, is_model_vertex,
                      deterministic=False):
        graph = dict(node_features=node_features, edge_index=edge_index,
                     node_positions=node_positions, is_model_vertex=is_model_vertex)
        data = self._data(graph).to(self.device)
        previous_training = self.value_net.training
        self.value_net.eval()
        try:
            with torch.no_grad():
                values = self.value_net(data.x, data.edge_index, data.edge_attr).flatten()
                indices = data.model_vertex_mask.nonzero(as_tuple=False).flatten()
                candidates = values[indices]
                self._finite(candidates, "vertex values")
                if deterministic:
                    choice = candidates.argmax()
                else:
                    choice = torch.distributions.Categorical(logits=candidates).sample()
                return int(indices[choice].item())
        finally:
            self.value_net.train(previous_training)

    def select_action(self, observation, deterministic=False):
        observation = torch.as_tensor(observation, dtype=torch.float32, device=self.device)
        if observation.shape != (self.config["obs_dim"],):
            raise ValueError("A local observation must have shape (9,)")
        self._finite(observation, "local observation")
        with torch.no_grad():
            if deterministic:
                return int(self.actor.get_deterministic_action(observation).item())
            return int(self.actor.sample_action(observation)[0].item())

    def store_transition(self, state, action, reward, next_state, done):
        if "vertex_idx" not in state:
            raise ValueError("Replay requires the actual selected mesh-node vertex_idx")
        index = int(state["vertex_idx"])
        mask = np.asarray(state["graph"]["is_model_vertex"], dtype=bool)
        if not 0 <= index < len(mask) or not mask[index]:
            raise ValueError("Selected replay vertex must be a true CAD model vertex")
        if not isinstance(action, (int, np.integer)) or not 0 <= action < self.action_dim or not np.isfinite(reward):
            raise ValueError("Invalid replay action or reward")
        observation = np.asarray(state["observation"], dtype=np.float32)
        if observation.shape != (9,) or not np.isfinite(observation).all():
            raise ValueError("Replay observation must have nine finite features")
        if not done and next_state is None:
            raise ValueError("A nonterminal transition needs a next graph")
        self.replay_buffer.append(dict(state=copy.deepcopy(state), action=int(action),
                                       reward=float(reward), next_state=copy.deepcopy(next_state),
                                       done=bool(done)))
        self.total_steps += 1

    def _next_soft_values(self, transitions):
        """Expected target V under select_vertex's online-Value softmax policy.

        Exact averaging removes target sampling noise; it does not pick the
        first next-state node. Both networks use running BatchNorm statistics
        for this policy/bootstrap computation, matching deployment selection.
        """
        active = [(i, item["next_state"]["graph"]) for i, item in enumerate(transitions)
                  if not item["done"] and item["next_state"] is not None]
        result = torch.zeros(len(transitions), device=self.device)
        if not active:
            return result
        batch = self._batch([graph for _, graph in active])
        was_training = self.value_net.training
        self.value_net.eval()
        self.target_value_net.eval()
        try:
            with torch.no_grad():
                policy_values = self.value_net(batch.x, batch.edge_index, batch.edge_attr).flatten()
                target_values = self.target_value_net(batch.x, batch.edge_index, batch.edge_attr).flatten()
                for local_index, (transition_index, _) in enumerate(active):
                    mask = (batch.batch == local_index) & batch.model_vertex_mask
                    probabilities = torch.softmax(policy_values[mask], dim=0)
                    result[transition_index] = (probabilities * target_values[mask]).sum()
        finally:
            self.value_net.train(was_training)
        self._finite(result, "bootstrap target values")
        return result

    @staticmethod
    def _step(loss, optimizer, parameters):
        optimizer.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        norm = nn.utils.clip_grad_norm_(parameters, max_norm=1.0, error_if_nonfinite=True)
        optimizer.step()
        return float(norm)

    def update(self):
        if len(self.replay_buffer) < self.batch_size:
            return dict(updated=False, actor_loss=0.0, critic1_loss=0.0,
                        critic2_loss=0.0, value_loss=0.0)
        self.train()
        transitions = self._replay_random.sample(list(self.replay_buffer), self.batch_size)
        observations = torch.as_tensor(np.stack([t["state"]["observation"] for t in transitions]),
                                       dtype=torch.float32, device=self.device)
        actions = torch.tensor([t["action"] for t in transitions], dtype=torch.long, device=self.device)
        rewards = torch.tensor([t["reward"] for t in transitions], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            targets = rewards + self.gamma * self._next_soft_values(transitions)
        q1 = self.critic1(observations).gather(1, actions[:, None]).flatten()
        q2 = self.critic2(observations).gather(1, actions[:, None]).flatten()
        critic1_loss = F.mse_loss(q1, targets)
        critic2_loss = F.mse_loss(q2, targets)
        critic1_norm = self._step(critic1_loss, self.critic1_optimizer, self.critic1.parameters())
        critic2_norm = self._step(critic2_loss, self.critic2_optimizer, self.critic2.parameters())

        # Q is fixed here, but its preferences reach actor through probabilities.
        probabilities, log_probabilities = self.actor.probabilities_and_log_probabilities(observations)
        with torch.no_grad():
            q_values = torch.minimum(self.critic1(observations), self.critic2(observations))
        actor_loss = categorical_actor_loss(probabilities, log_probabilities, q_values, self.alpha)
        actor_norm = self._step(actor_loss, self.actor_optimizer, self.actor.parameters())

        with torch.no_grad():
            probabilities, log_probabilities = self.actor.probabilities_and_log_probabilities(observations)
            q_values = torch.minimum(self.critic1(observations), self.critic2(observations))
            soft_targets = (probabilities * (q_values - self.alpha * log_probabilities)).sum(dim=1)
        graph_batch = self._batch([t["state"]["graph"] for t in transitions])
        values = self.value_net(graph_batch.x, graph_batch.edge_index, graph_batch.edge_attr).flatten()
        local_indices = torch.tensor([t["state"]["vertex_idx"] for t in transitions],
                                     dtype=torch.long, device=self.device)
        selected = graph_batch.ptr[:-1] + local_indices
        value_loss = F.mse_loss(values[selected], soft_targets)
        value_norm = self._step(value_loss, self.value_optimizer, self.value_net.parameters())
        self._soft_update()
        self.update_steps += 1
        return dict(updated=True, actor_loss=float(actor_loss.detach()),
                    critic1_loss=float(critic1_loss.detach()), critic2_loss=float(critic2_loss.detach()),
                    value_loss=float(value_loss.detach()), actor_gradient_norm=actor_norm,
                    critic1_gradient_norm=critic1_norm, critic2_gradient_norm=critic2_norm,
                    value_gradient_norm=value_norm, update_steps=self.update_steps)

    def _soft_update(self):
        with torch.no_grad():
            for target, online in zip(self.target_value_net.parameters(), self.value_net.parameters()):
                target.lerp_(online, self.tau)
            # BN statistics are buffers, not optimized parameters. They must
            # also track online V rather than stay at their initial values.
            for target, online in zip(self.target_value_net.buffers(), self.value_net.buffers()):
                if target.is_floating_point():
                    target.lerp_(online, self.tau)
                else:
                    target.copy_(online)
        self.target_value_net.eval()

    def save(self, path, metadata=None, include_replay=True):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = dict(
            checkpoint_version=self.CHECKPOINT_VERSION, config=self.config,
            actor_parameterization=self.actor.parameterization,
            metadata=copy.deepcopy(metadata or {}), total_steps=self.total_steps,
            update_steps=self.update_steps,
            networks={name: getattr(self, name).state_dict() for name in
                      ("value_net", "target_value_net", "actor", "critic1", "critic2")},
            optimizers={name: getattr(self, name).state_dict() for name in
                        ("actor_optimizer", "critic1_optimizer", "critic2_optimizer", "value_optimizer")},
            rng=dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                     replay=self._replay_random.getstate(),
                     cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None),
            replay=list(self.replay_buffer) if include_replay else None,
            replay_included=bool(include_replay),
            algorithm="discrete_angle_soft_value_SAC_SplineCNN",
        )
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(path)

    @classmethod
    def _read_checkpoint(cls, path, map_location="cpu"):
        """Require saved angle order when reconstructing the policy outputs."""
        checkpoint = torch.load(path, map_location=map_location, weights_only=False)
        source_version = checkpoint.get("checkpoint_version")
        if source_version != cls.CHECKPOINT_VERSION:
            raise ValueError("This checkpoint predates the configurable angle outputs; train an oblique policy")
        checkpoint["config"] = dict(checkpoint["config"])
        checkpoint["config"]["action_angles"] = normalize_cut_angles(checkpoint["config"]["action_angles"])
        activation = checkpoint["config"]["actor_output_activation"]
        if activation not in ActorNetwork.OUTPUT_ACTIVATIONS:
            raise ValueError("Checkpoint specifies an unsupported actor output activation")
        declared = checkpoint.get("actor_parameterization", {})
        if declared and (declared.get("output_activation") != activation
                         or declared.get("probability_mapping") != "softmax_categorical"):
            raise ValueError("Checkpoint actor parameterization disagrees with its config")
        return checkpoint, source_version

    def load(self, path, restore_rng=True):
        # This full local-training format includes Python/NumPy RNG objects;
        # it is not the weights-only format for untrusted external checkpoints.
        checkpoint, source_version = self._read_checkpoint(path, map_location=self.device)
        if checkpoint["config"] != self.config:
            raise ValueError("Checkpoint config mismatch; use SACAgent.from_checkpoint")
        for name, state in checkpoint["networks"].items():
            getattr(self, name).load_state_dict(state)
        for name, state in checkpoint["optimizers"].items():
            getattr(self, name).load_state_dict(state)
        self.total_steps, self.update_steps = checkpoint["total_steps"], checkpoint["update_steps"]
        self.replay_buffer.clear()
        if checkpoint["replay"] is not None:
            self.replay_buffer.extend(checkpoint["replay"])
        self.metadata = copy.deepcopy(checkpoint.get("metadata", {}))
        self.checkpoint_metadata = self.metadata
        self.loaded_checkpoint_version = source_version
        if restore_rng:
            state = checkpoint["rng"]
            random.setstate(state["python"])
            np.random.set_state(state["numpy"])
            torch.set_rng_state(state["torch"].cpu())
            self._replay_random.setstate(state["replay"])
            if state["cuda"] is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])
        self.target_value_net.eval()
        self.target_value_net.requires_grad_(False)
        return copy.deepcopy(self.metadata)

    @classmethod
    def from_checkpoint(cls, path, device="cpu", restore_rng=False):
        checkpoint, _ = cls._read_checkpoint(path, map_location="cpu")
        agent = cls(device=device, **checkpoint["config"])
        agent.load(path, restore_rng=restore_rng)
        return agent

    def train(self):
        for module in (self.value_net, self.actor, self.critic1, self.critic2):
            module.train()
        self.target_value_net.eval()
        return self

    def eval(self):
        for module in (self.value_net, self.actor, self.critic1, self.critic2, self.target_value_net):
            module.eval()
        return self
