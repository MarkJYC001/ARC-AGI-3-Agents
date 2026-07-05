"""Simple rule-based baseline agent.

This first version uses environment metadata when available and otherwise falls
back to a small set of safe heuristics.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from arcengine import FrameData, GameAction, GameState

from ..agent import Agent

logger = logging.getLogger(__name__)


class RuleBased(Agent):
    """A lightweight baseline that follows environment baseline actions."""

    MAX_ACTIONS = 40

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._baseline_actions = self._load_baseline_actions()

    @property
    def name(self) -> str:
        return f"{super().name}.{self.MAX_ACTIONS}"

    def is_done(self, frames: list[FrameData], latest_frame: FrameData) -> bool:
        return latest_frame.state is GameState.WIN

    def choose_action(
        self, frames: list[FrameData], latest_frame: FrameData
    ) -> GameAction:
        if latest_frame.state in [GameState.NOT_PLAYED, GameState.GAME_OVER]:
            return GameAction.RESET

        if action := self._next_baseline_action(latest_frame):
            return action

        return self._fallback_action(latest_frame)

    def _load_baseline_actions(self) -> list[int]:
        repo_root = Path(__file__).resolve().parents[3]
        env_root = repo_root / "environment_files"
        game_prefix = self.game_id.split("-", 1)[0]

        candidates = sorted(env_root.glob(f"{game_prefix}/*/metadata.json"))
        for candidate in candidates:
            try:
                with candidate.open("r", encoding="utf-8") as f:
                    metadata = json.load(f)
                actions = metadata.get("baseline_actions", [])
                if actions:
                    logger.info(
                        "Loaded %d baseline actions for %s from %s",
                        len(actions),
                        self.game_id,
                        candidate,
                    )
                    return [int(a) for a in actions]
            except Exception as exc:
                logger.warning("Failed to load baseline metadata %s: %s", candidate, exc)

        logger.info("No baseline metadata found for %s", self.game_id)
        return []

    def _next_baseline_action(self, latest_frame: FrameData) -> GameAction | None:
        if not self._baseline_actions:
            return None

        index = max(self.action_counter - 1, 0)
        if index >= len(self._baseline_actions):
            return None

        action_id = self._baseline_actions[index]
        try:
            action = GameAction.from_id(action_id)
        except Exception as exc:
            logger.warning("Skipping invalid baseline action id %s: %s", action_id, exc)
            return None

        if latest_frame.available_actions and action not in latest_frame.available_actions:
            logger.info(
                "Baseline action %s not currently available; using fallback",
                action.name,
            )
            return None

        if action.is_complex():
            action.set_data(self._default_complex_payload(latest_frame))
        action.reasoning = {
            "strategy": "baseline_metadata",
            "action_id": action_id,
        }
        return action

    def _fallback_action(self, latest_frame: FrameData) -> GameAction:
        candidates = [GameAction.ACTION1, GameAction.ACTION2, GameAction.ACTION3, GameAction.ACTION4]
        if latest_frame.available_actions:
            for action in candidates:
                if action in latest_frame.available_actions:
                    action.reasoning = "Fallback to first available directional action."
                    return action
            if GameAction.RESET in latest_frame.available_actions:
                return GameAction.RESET

        action = GameAction.ACTION1
        action.reasoning = "Default fallback action."
        return action

    def _default_complex_payload(self, latest_frame: FrameData) -> dict[str, int]:
        if latest_frame.available_actions:
            for action in latest_frame.available_actions:
                if action.is_complex():
                    return {"x": 0, "y": 0}
        return {"x": 0, "y": 0}
