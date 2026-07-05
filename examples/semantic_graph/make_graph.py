"""Convert one frame into a simple semantic graph example.

The goal is to show how a raw frame can be reduced into a state graph that
preserves the useful structure while ignoring the status line/HUD.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
TRAJECTORY = ROOT / "recordings" / (
    "ls20-9607627b.neuralpolicyagent.100.ee8665fe-f91f-4bba-af32-8cd167f8856b.recording.jsonl"
)
OUT_DIR = Path(__file__).resolve().parent / "output"


def load_first_frame(path: Path) -> list[list[int]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)["data"]
            frame = obj.get("frame")
            if frame:
                return frame[0]
    raise RuntimeError(f"No frame found in {path}")


def simplify_frame(frame: list[list[int]]) -> dict[str, Any]:
    height = len(frame)
    width = len(frame[0]) if frame else 0
    split_row = max(int(height * 0.8), 1)
    board = frame[:split_row]
    status = frame[split_row:]

    counts = Counter(v for row in board for v in row)
    components = [
        {
            "id": "board",
            "kind": "region",
            "rows": split_row,
            "cols": width,
            "dominant_colors": counts.most_common(4),
        },
        {
            "id": "status_line",
            "kind": "hud",
            "rows": len(status),
            "cols": width,
            "unique_colors": sorted({v for row in status for v in row}),
        },
    ]

    edges = [
        {
            "from": "board",
            "to": "status_line",
            "relation": "separated_from",
        }
    ]

    return {
        "source": str(TRAJECTORY.name),
        "frame_shape": [height, width],
        "board_shape": [len(board), width],
        "status_shape": [len(status), width],
        "nodes": components,
        "edges": edges,
        "interpretation": [
            "The upper board encodes actionable state.",
            "The lower strip is a status line / HUD and should be tracked separately.",
            "Use board changes for state transitions; use HUD changes as auxiliary context.",
        ],
    }


def render_text(graph: dict[str, Any]) -> str:
    lines = []
    lines.append(f"source: {graph['source']}")
    lines.append(f"frame_shape: {graph['frame_shape']}")
    lines.append(f"board_shape: {graph['board_shape']}")
    lines.append(f"status_shape: {graph['status_shape']}")
    lines.append("")
    lines.append("nodes:")
    for node in graph["nodes"]:
        lines.append(f"  - {node['id']} ({node['kind']})")
        for k, v in node.items():
            if k not in {"id", "kind"}:
                lines.append(f"      {k}: {v}")
    lines.append("")
    lines.append("edges:")
    for edge in graph["edges"]:
        lines.append(f"  - {edge['from']} -> {edge['to']} [{edge['relation']}]")
    lines.append("")
    lines.append("interpretation:")
    for item in graph["interpretation"]:
        lines.append(f"  - {item}")
    return "\n".join(lines)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frame = load_first_frame(TRAJECTORY)
    graph = simplify_frame(frame)

    (OUT_DIR / "frame_graph.json").write_text(
        json.dumps(graph, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "frame_graph.txt").write_text(render_text(graph), encoding="utf-8")

    print(OUT_DIR / "frame_graph.json")
    print(OUT_DIR / "frame_graph.txt")


if __name__ == "__main__":
    main()
