"""NN-backed policy scaffold with trajectory training."""

from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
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
    def __init__(self, input_dim: int = 20) -> None:
        if TORCH_AVAILABLE:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, 64),
                nn.ReLU(),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, 4),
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
    status_line_activity: float
    status_line_color_mix: float
    status_line_edge_density: float
    status_line_blank_ratio: float

    def as_array(self) -> np.ndarray:
        return np.array(list(self.__dict__.values()), dtype=np.float32)

    def normalized(self) -> np.ndarray:
        arr = self.as_array()
        scale = np.maximum(np.abs(arr).max(), 1.0)
        return arr / scale


class NeuralPolicyAgent(Agent):
    """A tiny policy network that trains from recorded trajectories."""

    MAX_ACTIONS = 100
    MODEL_PATH = Path("models/nn_policy_agent.pt")

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.model = TinyPolicyNet()
        self.weights_loaded = False
        self.last_action: GameAction | None = None
        self.last_status_sig: str | None = None
        self._ensure_model_dir()
        self._load_weights()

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

        if self._status_line_changed(latest_frame):
            return self._prefer_exploration_after_status_change(latest_frame)

        if len(frames) >= 2 and self._frames_equal(frames[-2], frames[-1]):
            return self._repeat_until_change(latest_frame)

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

    def cleanup(self, scorecard: Any = None) -> None:
        super().cleanup(scorecard)
        if TORCH_AVAILABLE:
            self._log_trajectory_summary()
            self._train_from_recordings()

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
        available = [a for a in order if not latest_frame.available_actions or a in latest_frame.available_actions]
        if not available:
            return GameAction.RESET
        best_index = int(torch.argmax(logits[0, : len(available)]).item())
        action = available[best_index]
        self.last_action = action
        self.last_status_sig = self._status_signature(latest_frame)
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
            return FrameFeatures(*(0.0 for _ in range(20)))

        split_row = max(int(arr.shape[0] * 0.8), 1)
        board = arr[:split_row, :]

        active = float(np.count_nonzero(board))
        blank = float(np.count_nonzero(board == 0))
        wall = float(np.count_nonzero(board == 5))
        color_9 = float(np.count_nonzero(board == 9))
        color_12 = float(np.count_nonzero(board == 12))
        color_5 = wall
        color_3 = float(np.count_nonzero(board == 3))
        ys, xs = np.nonzero(board)
        if len(xs) == 0:
            cx = cy = 0.0
            bbox_w = bbox_h = 0.0
        else:
            cx = float(xs.mean() / max(board.shape[1] - 1, 1))
            cy = float(ys.mean() / max(board.shape[0] - 1, 1))
            bbox_w = float((xs.max() - xs.min() + 1) / board.shape[1])
            bbox_h = float((ys.max() - ys.min() + 1) / board.shape[0])

        edge_activity = float(
            np.count_nonzero(board[0, :])
            + np.count_nonzero(board[-1, :])
            + np.count_nonzero(board[:, 0])
            + np.count_nonzero(board[:, -1])
        )
        diagonal_activity = float(np.count_nonzero(np.diag(board)) + np.count_nonzero(np.diag(np.fliplr(board))))
        status_line = arr[-4:, :] if arr.shape[0] >= 4 else arr
        status_line_activity = float(np.count_nonzero(status_line))
        status_line_color_mix = float(len(np.unique(status_line))) / 16.0
        status_line_edge_density = float(
            np.count_nonzero(status_line[0, :]) + np.count_nonzero(status_line[-1, :])
        ) / max(status_line.size, 1)
        status_line_blank_ratio = float(np.count_nonzero(status_line == 0)) / max(status_line.size, 1)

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
            status_line_activity,
            status_line_color_mix,
            status_line_edge_density,
            status_line_blank_ratio,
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
        action, score = candidates[0]
        self.last_action = action
        self.last_status_sig = self._status_signature(latest_frame)
        action.reasoning = {
            "strategy": "neural_fallback",
            "selected_action": action.name,
            "score": round(score, 3),
        }
        return action

    def _bootstrap_exploration(self, latest_frame: FrameData) -> GameAction:
        sequence = [GameAction.ACTION1, GameAction.ACTION4, GameAction.ACTION2, GameAction.ACTION3, GameAction.ACTION1]
        action = sequence[self.action_counter % len(sequence)]
        self.last_action = action
        self.last_status_sig = self._status_signature(latest_frame)
        action.reasoning = {
            "strategy": "neural_bootstrap_exploration",
            "selected_action": action.name,
            "step": self.action_counter,
        }
        return action

    def _stagnation_escape(self, latest_frame: FrameData) -> GameAction:
        sequence = [GameAction.ACTION4, GameAction.ACTION2, GameAction.ACTION3, GameAction.ACTION1]
        action = sequence[self.action_counter % len(sequence)]
        self.last_action = action
        self.last_status_sig = self._status_signature(latest_frame)
        action.reasoning = {
            "strategy": "neural_stagnation_escape",
            "selected_action": action.name,
            "step": self.action_counter,
        }
        return action

    def _repeat_until_change(self, latest_frame: FrameData) -> GameAction:
        if self.last_action is not None:
            self._repeat_counter = getattr(self, "_repeat_counter", 0) + 1
            if self._repeat_counter >= 2:
                self._repeat_counter = 0
                return self._stagnation_escape(latest_frame)
            action = self.last_action
            action.reasoning = {
                "strategy": "repeat_until_change",
                "selected_action": action.name,
            }
            return action
        return self._fallback_policy(latest_frame)

    def _frames_equal(self, prev: FrameData, curr: FrameData) -> bool:
        return bool(prev.frame and curr.frame and str(prev.frame) == str(curr.frame))

    def _is_stagnant(self, recent_frames: list[FrameData]) -> bool:
        return len(recent_frames) == 3 and all(frame.frame for frame in recent_frames) and len(
            {str(frame.frame) for frame in recent_frames}
        ) == 1

    def _status_signature(self, latest_frame: FrameData) -> str:
        arr = np.asarray(latest_frame.frame[0], dtype=np.int32) if latest_frame.frame else np.asarray([])
        status = arr[-4:, :] if arr.size and arr.shape[0] >= 4 else arr
        return str(status.tolist())

    def _status_line_changed(self, latest_frame: FrameData) -> bool:
        sig = self._status_signature(latest_frame)
        changed = self.last_status_sig is not None and sig != self.last_status_sig
        self.last_status_sig = sig
        return changed

    def _prefer_exploration_after_status_change(self, latest_frame: FrameData) -> GameAction:
        action = GameAction.ACTION4 if self.action_counter % 2 == 0 else GameAction.ACTION2
        self.last_action = action
        action.reasoning = {
            "strategy": "status_change_exploration",
            "selected_action": action.name,
        }
        return action

    def _two_step_no_change_loss(self, frames: list[FrameData]) -> float:
        if len(frames) < 3:
            return 0.0
        return 1.0 if self._frames_equal(frames[-2], frames[-1]) else 0.0

    def _score_direction(
        self, latest_frame: FrameData, direction: str, no_change_loss: float = 0.0
    ) -> float:
        features = self._extract_features(latest_frame)
        base = 0.25
        if direction == "up":
            return base + (1.0 - features.center_mass_y) * 0.5 + features.edge_activity * 0.01 - no_change_loss
        if direction == "down":
            return base + features.center_mass_y * 0.5 + features.edge_activity * 0.01 - no_change_loss
        if direction == "left":
            return base + (1.0 - features.center_mass_x) * 0.5 + features.bbox_w * 0.1 - no_change_loss
        return base + features.center_mass_x * 0.5 + features.bbox_h * 0.1 - no_change_loss

    def _ensure_model_dir(self) -> None:
        self.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    def _load_weights(self) -> None:
        if not TORCH_AVAILABLE or not self.MODEL_PATH.exists():
            return
        try:
            self.model.load_state_dict(torch.load(self.MODEL_PATH, map_location="cpu"))
            self.weights_loaded = True
            logger.info("Loaded NN weights from %s", self.MODEL_PATH)
        except Exception as exc:
            logger.warning("Failed to load NN weights: %s", exc)

    def _save_weights(self) -> None:
        if not TORCH_AVAILABLE:
            return
        try:
            torch.save(self.model.state_dict(), self.MODEL_PATH)
            logger.info("Saved NN weights to %s", self.MODEL_PATH)
        except Exception as exc:
            logger.warning("Failed to save NN weights: %s", exc)

    def _train_from_recordings(self) -> None:
        if not TORCH_AVAILABLE:
            return
        recordings_dir = Path(getattr(self.recorder, "filename", "")).parent
        files = sorted(recordings_dir.glob("*.recording.jsonl"))
        if not files:
            return
        samples: list[tuple[np.ndarray, int]] = []
        for path in files:
            try:
                samples.extend(self._trajectory_samples(path))
            except Exception as exc:
                logger.warning("Skipping trajectory %s: %s", path, exc)
        if not samples:
            return

        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        loss_fn = torch.nn.CrossEntropyLoss()
        features = torch.tensor(np.stack([s[0] for s in samples]), dtype=torch.float32)
        labels = torch.tensor([s[1] for s in samples], dtype=torch.long)

        for _ in range(3):
            optimizer.zero_grad()
            logits = self.model(features)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()

        self._save_weights()
        self.model.eval()

    def _log_trajectory_summary(self) -> None:
        recordings_dir = Path(getattr(self.recorder, "filename", "")).parent
        files = sorted(recordings_dir.glob("*.recording.jsonl.action.csv"))
        if not files:
            return
        totals: Counter[str] = Counter()
        for path in files:
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    _, action_name = line.split(",", 1)
                    totals[action_name] += 1
        logger.info("Trajectory action histogram: %s", dict(totals))

    def _trajectory_samples(self, path: Path) -> list[tuple[np.ndarray, int]]:
        events: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    events.append(json.loads(line))

        action_csv = path.with_suffix(path.suffix + ".action.csv")
        actions: list[str] = []
        if action_csv.exists():
            with action_csv.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        _, action_name = line.split(",", 1)
                        actions.append(action_name)

        samples: list[tuple[np.ndarray, int]] = []
        previous_frame: list[list[list[int]]] | None = None
        for idx, event in enumerate(events):
            data = event.get("data", {})
            frame = data.get("frame")
            if not frame:
                continue
            if idx >= len(actions):
                continue
            action_name = actions[idx]
            action = GameAction[action_name] if action_name in GameAction.__members__ else None
            if action is None or action not in [
                GameAction.ACTION1,
                GameAction.ACTION2,
                GameAction.ACTION3,
                GameAction.ACTION4,
            ]:
                previous_frame = frame
                continue
            if previous_frame is not None and str(previous_frame) != str(frame):
                samples.append((
                    self._extract_features_from_raw_frame(previous_frame).normalized(),
                    [
                        GameAction.ACTION1,
                        GameAction.ACTION2,
                        GameAction.ACTION3,
                        GameAction.ACTION4,
                    ].index(action),
                ))
            previous_frame = frame
        return samples

    def _extract_features_from_raw_frame(self, frame: list[list[list[int]]]) -> FrameFeatures:
        latest_frame = FrameData(levels_completed=0, frame=frame)
        return self._extract_features(latest_frame)
