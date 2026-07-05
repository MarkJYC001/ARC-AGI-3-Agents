"""Tiny NN-backed policy scaffold.

This version is intentionally lightweight:
- encode the latest frame into a fixed feature vector
- score the four directional actions
- fall back to a deterministic heuristic when torch is unavailable
The goal is to create a safe base for later training or weight loading.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
from arcengine import FrameData, GameAction, GameState

from ..agent import Agent

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn

    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


class TinyPolicyNet(nn.Module if TORCH_AVAILABLE else object):  # type: ignore[misc]
    def __init__(self, input_dim: int = 16) -> None:
        if TORCH_AVAILABLE:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, 32),
                nn.ReLU(),
                nn.Linear(32, 16),
                nn.ReLU(),
                nn.Linear(16, 4),
            )

    def forward(self, x: Any) -> Any:
        if TORCH_AVAILABLE:
            return self.net(x)
        raise RuntimeError("torch is not available")


@dataclass
class FrameFeatures:
    active_cells: float
    blank_cells: float
    wall_cells: float
    color_9_cells: float
    color_12_cells: float
    color_5_cells: float
    color_3_cells: float
    center_mass_x: float
    center_mass_y: float
    bbox_w: float
    bbox_h: float
    edge_activity: float
    diagonal_activity: float
    levels_completed: float
    state_not_played: float
    state_game_over: float

    def as_array(self) -> np.ndarray:
        return np.array(list(self.__dict__.values()), dtype=np.float32)

    def normalized(self) -> np.ndarray:
        arr = self.as_array()
        scale = np.maximum(np.abs(arr).max(), 1.0)
        return arr / scale


class NeuralPolicyAgent(Agent):
    """A tiny policy network with deterministic fallback."""

    MAX_ACTIONS = 100

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.model = TinyPolicyNet()
        self.weights_loaded = False

    @property
    def name(self) -> str:
        return f"{super().name}.{self.MAX_ACTIONS}"

    def is_done(self, frames: list[FrameData], latest_frame: FrameData) -> bool:
        return latest_frame.state is GameState.WIN

    def choose_action(
        self, frames: list[FrameData], latest_frame: FrameData
    ) -> GameAction:
        if latest_frame.state is GameState.GAME_OVER:
            return GameAction.RESET

        if latest_frame.state is GameState.NOT_PLAYED:
            if self.action_counter == 0:
                return GameAction.RESET
            return self._fallback_policy(latest_frame)

        if self.action_counter < 5:
            return self._bootstrap_exploration(latest_frame)

        no_change_loss = self._two_step_no_change_loss(frames)
        if len(frames) >= 3 and self._is_stagnant(frames[-3:]):
            return self._stagnation_escape(latest_frame)

        if TORCH_AVAILABLE:
            try:
                return self._choose_with_torch(latest_frame, no_change_loss=no_change_loss)
            except Exception as exc:
                logger.warning("Neural policy failed, falling back to heuristic: %s", exc)

        return self._fallback_policy(latest_frame, no_change_loss=no_change_loss)

    def _choose_with_torch(
        self, latest_frame: FrameData, no_change_loss: float = 0.0
    ) -> GameAction:
        features = torch.tensor(
            self._extract_features(latest_frame).normalized(), dtype=torch.float32
        ).unsqueeze(0)
        logits = self.model(features)
        if no_change_loss > 0:
            logits = logits - no_change_loss
        order = [GameAction.ACTION1, GameAction.ACTION2, GameAction.ACTION3, GameAction.ACTION4]
        if latest_frame.available_actions:
            available = [a for a in order if a in latest_frame.available_actions]
        else:
            available = order
        if not available:
            return GameAction.RESET
        best_index = int(torch.argmax(logits[0, : len(available)]).item())
        action = available[best_index]
        action.reasoning = {
            "strategy": "neural_policy_scaffold",
            "torch_available": True,
            "best_index": best_index,
        }
        return action

    def _extract_features(self, latest_frame: FrameData) -> FrameFeatures:
        frame = latest_frame.frame[0] if latest_frame.frame else []
        arr = np.asarray(frame, dtype=np.int32)
        if arr.size == 0:
            return FrameFeatures(*(0.0 for _ in range(16)))

        active = float(np.count_nonzero(arr))
        blank = float(np.count_nonzero(arr == 0))
        wall = float(np.count_nonzero(arr == 5))
        color_9 = float(np.count_nonzero(arr == 9))
        color_12 = float(np.count_nonzero(arr == 12))
        color_5 = wall
        color_3 = float(np.count_nonzero(arr == 3))
        ys, xs = np.nonzero(arr)
        if len(xs) == 0:
            cx = cy = 0.0
            bbox_w = bbox_h = 0.0
        else:
            cx = float(xs.mean() / max(arr.shape[1] - 1, 1))
            cy = float(ys.mean() / max(arr.shape[0] - 1, 1))
            bbox_w = float((xs.max() - xs.min() + 1) / arr.shape[1])
            bbox_h = float((ys.max() - ys.min() + 1) / arr.shape[0])

        edge_activity = float(
            np.count_nonzero(arr[0, :])
            + np.count_nonzero(arr[-1, :])
            + np.count_nonzero(arr[:, 0])
            + np.count_nonzero(arr[:, -1])
        )
        diagonal_activity = float(np.count_nonzero(np.diag(arr)) + np.count_nonzero(np.diag(np.fliplr(arr))))
        return FrameFeatures(
            active,
            blank,
            wall,
            color_9,
            color_12,
            color_5,
            color_3,
            cx,
            cy,
            bbox_w,
            bbox_h,
            edge_activity,
            diagonal_activity,
            float(latest_frame.levels_completed),
            1.0 if latest_frame.state is GameState.NOT_PLAYED else 0.0,
            1.0 if latest_frame.state is GameState.GAME_OVER else 0.0,
        )

    def _fallback_policy(
        self, latest_frame: FrameData, no_change_loss: float = 0.0
    ) -> GameAction:
        candidates = [
            (GameAction.ACTION1, self._score_direction(latest_frame, "up", no_change_loss)),
            (GameAction.ACTION2, self._score_direction(latest_frame, "down", no_change_loss)),
            (GameAction.ACTION3, self._score_direction(latest_frame, "left", no_change_loss)),
            (GameAction.ACTION4, self._score_direction(latest_frame, "right", no_change_loss)),
        ]
        candidates.sort(key=lambda item: item[1], reverse=True)
        for action, score in candidates:
            action.reasoning = {
                "strategy": "neural_fallback",
                "selected_action": action.name,
                "score": round(score, 3),
            }
            return action
        return GameAction.RESET

    def _bootstrap_exploration(self, latest_frame: FrameData) -> GameAction:
        sequence = [
            GameAction.ACTION1,
            GameAction.ACTION4,
            GameAction.ACTION2,
            GameAction.ACTION3,
            GameAction.ACTION1,
        ]
        action = sequence[self.action_counter % len(sequence)]
        action.reasoning = {
            "strategy": "neural_bootstrap_exploration",
            "selected_action": action.name,
            "step": self.action_counter,
        }
        return action

    def _stagnation_escape(self, latest_frame: FrameData) -> GameAction:
        sequence = [GameAction.ACTION4, GameAction.ACTION2, GameAction.ACTION3, GameAction.ACTION1]
        action = sequence[self.action_counter % len(sequence)]
        action.reasoning = {
            "strategy": "neural_stagnation_escape",
            "selected_action": action.name,
            "step": self.action_counter,
        }
        return action

    def _is_stagnant(self, recent_frames: list[FrameData]) -> bool:
        if len(recent_frames) < 3:
            return False
        if not all(frame.frame for frame in recent_frames):
            return False
        signatures = [str(frame.frame) for frame in recent_frames]
        return len(set(signatures)) == 1

    def _two_step_no_change_loss(self, frames: list[FrameData]) -> float:
        if len(frames) < 3:
            return 0.0
        prev_frame = frames[-2]
        curr_frame = frames[-1]
        if not prev_frame.frame or not curr_frame.frame:
            return 0.0
        prev_sig = str(prev_frame.frame)
        curr_sig = str(curr_frame.frame)
        if prev_sig == curr_sig:
            return 1.0
        return 0.0

    def _score_direction(
        self, latest_frame: FrameData, direction: str, no_change_loss: float = 0.0
    ) -> float:
        features = self._extract_features(latest_frame)
        base = {
            "up": 0.25,
            "down": 0.25,
            "left": 0.25,
            "right": 0.25,
        }[direction]
        if direction == "up":
            return base + (1.0 - features.center_mass_y) * 0.5 + features.edge_activity * 0.01 - no_change_loss
        if direction == "down":
            return base + features.center_mass_y * 0.5 + features.edge_activity * 0.01 - no_change_loss
        if direction == "left":
            return base + (1.0 - features.center_mass_x) * 0.5 + features.bbox_w * 0.1 - no_change_loss
        return base + features.center_mass_x * 0.5 + features.bbox_h * 0.1 - no_change_loss
