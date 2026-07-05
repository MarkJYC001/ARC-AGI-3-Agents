"""Dated rule-based baseline agents.

The first dated version is intentionally simple and deterministic:
- reset when needed
- prefer ACTION1 while the game is active
- fall back to the first available directional action
This gives a stable baseline for iterative v2/v3 improvements.
"""

from __future__ import annotations

import logging
from typing import Any

from arcengine import FrameData, GameAction, GameState

from ..agent import Agent

logger = logging.getLogger(__name__)


class RuleBased20260705V1(Agent):
    """First dated baseline for ls20-style trajectories."""

    MAX_ACTIONS = 40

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

        preferred = self._available_action(
            latest_frame, [GameAction.ACTION1, GameAction.ACTION2, GameAction.ACTION3, GameAction.ACTION4]
        )
        if preferred is not None:
            preferred.reasoning = {
                "strategy": "dated_v1_prefer_direction",
                "preferred_action": preferred.name,
            }
            return preferred

        if GameAction.RESET in latest_frame.available_actions:
            return GameAction.RESET

        fallback = GameAction.ACTION1
        fallback.reasoning = "dated_v1 default fallback"
        return fallback

    def _available_action(
        self, latest_frame: FrameData, candidates: list[GameAction]
    ) -> GameAction | None:
        if latest_frame.available_actions:
            for action in candidates:
                if action in latest_frame.available_actions:
                    return action
            return None
        return candidates[0]


class RuleBased20260705V2(RuleBased20260705V1):
    """Second dated baseline with a tiny exploration tweak."""

    def choose_action(
        self, frames: list[FrameData], latest_frame: FrameData
    ) -> GameAction:
        if latest_frame.state in [GameState.NOT_PLAYED, GameState.GAME_OVER]:
            return GameAction.RESET

        # Try a short directional cycle before falling back.
        cycle = [GameAction.ACTION1, GameAction.ACTION4, GameAction.ACTION2, GameAction.ACTION3]
        offset = len(frames) % len(cycle)
        ordered = cycle[offset:] + cycle[:offset]
        preferred = self._available_action(latest_frame, ordered)
        if preferred is not None:
            preferred.reasoning = {
                "strategy": "dated_v2_direction_cycle",
                "cycle_offset": offset,
                "selected_action": preferred.name,
            }
            return preferred

        return super().choose_action(frames, latest_frame)


class RuleBased20260705V3(RuleBased20260705V2):
    """Placeholder for the next iteration."""

    def choose_action(
        self, frames: list[FrameData], latest_frame: FrameData
    ) -> GameAction:
        return super().choose_action(frames, latest_frame)


class RuleBased20260705V4(RuleBased20260705V3):
    """Fourth dated baseline with stagnation-aware action cycling."""

    def choose_action(
        self, frames: list[FrameData], latest_frame: FrameData
    ) -> GameAction:
        if latest_frame.state in [GameState.NOT_PLAYED, GameState.GAME_OVER]:
            return GameAction.RESET

        if latest_frame.levels_completed > 0:
            return GameAction.RESET

        if len(frames) >= 3 and self._looks_stuck(frames[-3:]):
            cycle = [GameAction.ACTION1, GameAction.ACTION2, GameAction.ACTION3, GameAction.ACTION4]
            preferred = self._available_action(
                latest_frame, cycle[(self.action_counter + 1) % 4 :] + cycle[: (self.action_counter + 1) % 4]
            )
            if preferred is not None:
                preferred.reasoning = {
                    "strategy": "dated_v4_stagnation_cycle",
                    "action_counter": self.action_counter,
                    "selected_action": preferred.name,
                }
                return preferred

        return super().choose_action(frames, latest_frame)

    def _looks_stuck(self, recent_frames: list[FrameData]) -> bool:
        if len(recent_frames) < 3:
            return False
        hashes = []
        for frame in recent_frames:
            if not frame.frame:
                continue
            hashes.append(hash(str(frame.frame)))
        return len(hashes) >= 2 and len(set(hashes)) == 1


class RuleBased20260705V5(RuleBased20260705V4):
    """Fifth dated baseline with per-frame stagnation and action rotation."""

    def choose_action(
        self, frames: list[FrameData], latest_frame: FrameData
    ) -> GameAction:
        if latest_frame.state in [GameState.NOT_PLAYED, GameState.GAME_OVER]:
            return GameAction.RESET

        if latest_frame.levels_completed > 0:
            return GameAction.RESET

        if len(frames) >= 2 and self._frame_changed(frames[-2], frames[-1]):
            # Continue the current direction while it still changes the world.
            action = self._available_action(
                latest_frame,
                [GameAction.ACTION1, GameAction.ACTION2, GameAction.ACTION3, GameAction.ACTION4],
            )
            if action is not None:
                action.reasoning = {
                    "strategy": "dated_v5_continue_on_change",
                    "selected_action": action.name,
                }
                return action

        cycle = [GameAction.ACTION1, GameAction.ACTION2, GameAction.ACTION3, GameAction.ACTION4]
        offset = self.action_counter % len(cycle)
        ordered = cycle[offset:] + cycle[:offset]
        preferred = self._available_action(latest_frame, ordered)
        if preferred is not None:
            preferred.reasoning = {
                "strategy": "dated_v5_rotation",
                "rotation_offset": offset,
                "selected_action": preferred.name,
            }
            return preferred

        return super().choose_action(frames, latest_frame)

    def _frame_changed(self, prev: FrameData, curr: FrameData) -> bool:
        return str(prev.frame) != str(curr.frame)
