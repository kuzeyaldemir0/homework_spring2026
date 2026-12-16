"""Model definitions for Push-T imitation policies."""

from __future__ import annotations

import abc
from typing import Literal, TypeAlias

import torch
from torch import nn


class BasePolicy(nn.Module, metaclass=abc.ABCMeta):
    """Base class for action chunking policies."""

    def __init__(self, state_dim: int, action_dim: int, chunk_size: int) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size

    @abc.abstractmethod
    def compute_loss(
        self, state: torch.Tensor, action_chunk: torch.Tensor
    ) -> torch.Tensor:
        """Compute training loss for a batch."""

    @abc.abstractmethod
    def sample_actions(
        self,
        state: torch.Tensor,
        *,
        num_steps: int = 10,  # only applicable for flow policy
    ) -> torch.Tensor:
        """Generate a chunk of actions with shape (batch, chunk_size, action_dim)."""


class MSEPolicy(BasePolicy):
    """Predicts action chunks with an MSE loss."""

    ### TODO: IMPLEMENT MSEPolicy HERE ###
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        chunk_size: int,
        hidden_dims: tuple[int, ...] = (128, 128),
    ) -> None:
        super().__init__(state_dim, action_dim, chunk_size)
        input_dim = state_dim
        layers = []
        for h in hidden_dims:
            layers += [nn.Linear(input_dim, h), nn.ReLU()]
            input_dim = h
        layers.append(nn.Linear(input_dim, chunk_size * action_dim))
        self.MLP = nn.Sequential(*layers)

    def compute_loss(
        self, state: torch.Tensor, action_chunk: torch.Tensor
    ) -> torch.Tensor:
        batch_size = state.shape[0]
        # state shape: (batch_size, state_dim)
        # action_chunk shape: (batch_size, chunk_size, action_dim)
        policy_actions = self.sample_actions(state)
        policy_actions = policy_actions.reshape(
            action_chunk.shape[0], action_chunk.shape[1], action_chunk.shape[2]
        )

        loss = torch.sum((action_chunk - policy_actions) ** 2) / batch_size
        return loss

    def sample_actions(
        self,
        state: torch.Tensor,
        *,
        num_steps: int = 10,
    ) -> torch.Tensor:
        """
        args:
            state: a tensor with shape (batch_size, state_dim)
        returns:
            a tensor representing actions with shape (batch_size, chunk_size * action_dim)
        """
        preds = self.MLP(state)
        return preds.reshape(state.shape[0], self.chunk_size, self.action_dim)


class FlowMatchingPolicy(BasePolicy):
    """Predicts action chunks with a flow matching loss."""

    ### TODO: IMPLEMENT FlowMatchingPolicy HERE ###
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        chunk_size: int,
        hidden_dims: tuple[int, ...] = (128, 128),
    ) -> None:
        super().__init__(state_dim, action_dim, chunk_size)
        self.action_dim = action_dim
        self.chunk_size = chunk_size

        # We add one to the input dim for the 'flow matching timestep'
        input_dim = state_dim + (action_dim * chunk_size) + 1
        layers = []
        for h in hidden_dims:
            layers += [nn.Linear(input_dim, h), nn.ReLU()]
            input_dim = h
        layers.append(nn.Linear(input_dim, self.chunk_size * self.action_dim))
        self.MLP = nn.Sequential(*layers)

    def compute_loss(
        self,
        state: torch.Tensor,
        action_chunk: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = state.shape[0]
        action_chunk = action_chunk.flatten(start_dim=1)

        action_noise = torch.randn_like(action_chunk)
        timestep = torch.rand(batch_size, 1, device=state.device)
        interpolation = timestep * action_chunk + (1 - timestep) * action_noise
        noised_action = action_chunk - action_noise

        input = torch.cat([state, interpolation, timestep], dim=-1)
        velocity = self.MLP(input)

        loss = torch.sum((velocity - noised_action) ** 2) / batch_size
        return loss

    def sample_actions(
        self,
        state: torch.Tensor,
        *,
        num_steps: int = 10,
    ) -> torch.Tensor:
        batch_size = state.shape[0]
        step_size = 1 / num_steps

        # initially noise
        action = torch.randn(
            batch_size, self.action_dim * self.chunk_size, device=state.device
        )

        for i in range(num_steps):
            # timestep: [0, 1]
            timestep = torch.full((batch_size, 1), i / num_steps, device=state.device)
            input = torch.cat([state, action, timestep], dim=-1)
            velocity = self.MLP(input)
            action = action + step_size * velocity

        return action.reshape(batch_size, self.chunk_size, self.action_dim)


PolicyType: TypeAlias = Literal["mse", "flow"]


def build_policy(
    policy_type: PolicyType,
    *,
    state_dim: int,
    action_dim: int,
    chunk_size: int,
    hidden_dims: tuple[int, ...] = (128, 128),
) -> BasePolicy:
    if policy_type == "mse":
        return MSEPolicy(
            state_dim=state_dim,
            action_dim=action_dim,
            chunk_size=chunk_size,
            hidden_dims=hidden_dims,
        )
    if policy_type == "flow":
        return FlowMatchingPolicy(
            state_dim=state_dim,
            action_dim=action_dim,
            chunk_size=chunk_size,
            hidden_dims=hidden_dims,
        )
    raise ValueError(f"Unknown policy type: {policy_type}")
