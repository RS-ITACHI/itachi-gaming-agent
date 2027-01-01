"""
Itachi Generalist Gaming Agent (GGA) — Vision-Motion & Brief-Aware Adaptive Baseline
Team: Itachi_rs (Rhinkar Shah) | Generalist Gaming Agent (Kaggle — $50,000)

Works offline inside Kaggle evaluation harness (using gga.protocol) and locally via lightweight mock protocol classes.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None

try:
    from gga.protocol import Action, Observation, ToolSpec  # type: ignore
except Exception:
    @dataclass
    class Action:
        tool: str
        params: Dict[str, Any] = field(default_factory=dict)

    @dataclass
    class ToolSpec:
        name: str
        description: str = ""
        params: Dict[str, Any] = field(default_factory=dict)

    @dataclass
    class Observation:
        image: Any = None
        frames: List[Any] = field(default_factory=list)
        info: Dict[str, Any] = field(default_factory=dict)


KEY_CANDIDATES = [
    "ArrowRight", "ArrowLeft", "ArrowUp", "ArrowDown",
    "Space", "Enter", "w", "a", "s", "d", "z", "x",
]


def extract_keys_from_brief(text: str) -> List[str]:
    if not text:
        return ["ArrowRight", "ArrowLeft", "Space", "ArrowUp"]
    low = text.lower()
    found: List[str] = []
    if "wasd" in low:
        found.extend(["w", "a", "s", "d"])
    if "arrow" in low:
        found.extend(["ArrowRight", "ArrowLeft", "ArrowUp", "ArrowDown"])
    if "space" in low or "jump" in low or "shoot" in low or "fire" in low:
        found.append("Space")
    if "enter" in low or "start" in low:
        found.append("Enter")
    for k in KEY_CANDIDATES:
        if k.lower() in ("a", "d", "s", "w", "x", "z"):
            continue
        if re.search(rf"\b{re.escape(k.lower())}\b", low) and k not in found:
            found.append(k)
    return list(dict.fromkeys(found)) or ["ArrowRight", "ArrowLeft", "Space", "Enter"]


def _to_gray_array(img: Any):
    if np is None or img is None:
        return None
    try:
        arr = np.asarray(img, dtype=np.float32)
        if arr.ndim == 3:
            return arr[..., :3].mean(axis=-1)
        if arr.ndim == 2:
            return arr
    except Exception:
        return None
    return None


def compute_motion_centroid(prev_img: Any, curr_img: Any) -> Optional[Tuple[int, int, float]]:
    a = _to_gray_array(prev_img)
    b = _to_gray_array(curr_img)
    if a is None or b is None or a.shape != b.shape or a.size == 0:
        return None
    diff = np.abs(b - a)
    mean_diff = float(diff.mean())
    if mean_diff < 1.0:
        return None
    # Weighted centroid of top motion pixels
    thresh = max(12.0, float(np.percentile(diff, 97)))
    ys, xs = np.where(diff >= thresh)
    if len(xs) == 0:
        return None
    h, w = diff.shape
    cx = int(round(float(xs.mean()) / max(1, w - 1) * 1000))
    cy = int(round(float(ys.mean()) / max(1, h - 1) * 1000))
    return cx, cy, mean_diff


class Agent:
    """Adaptive offline agent: start-sweep -> brief-aware key cycle -> motion-guided clicks."""

    def __init__(self):
        self.step_count: int = 0
        self.stagnant_steps: int = 0
        self.last_image: Any = None
        self.brief_keys: List[str] = []
        self.sweep_points: List[Tuple[int, int]] = [
            (500, 500), (500, 620), (500, 720), (500, 400),
            (350, 550), (650, 550), (500, 800), (500, 300),
        ]

    def _available_tools(self, tools: Any) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        if not tools:
            return out
        for t in tools:
            name = getattr(t, "name", None) or (t.get("name") if isinstance(t, dict) else None)
            if name:
                out[str(name)] = t
        return out

    def _get_brief(self, obs: Observation) -> str:
        info = getattr(obs, "info", None) or {}
        if isinstance(info, dict):
            return " ".join(str(info.get(k, "")) for k in ("brief", "description", "instructions", "controls", "title"))
        return str(info)

    def _make_key_action(self, tool_map: Dict[str, Any], key: str) -> Action:
        if "press_key" in tool_map:
            return Action(tool="press_key", params={"key": key})
        if "key" in tool_map:
            return Action(tool="key", params={"key": key})
        if "click" in tool_map:
            pt = self.sweep_points[self.step_count % len(self.sweep_points)]
            return Action(tool="click", params={"x": pt[0], "y": pt[1]})
        return Action(tool="wait", params={"seconds": 0.2})

    def step(self, obs: Observation, tools: List[ToolSpec]) -> Action:
        self.step_count += 1
        tool_map = self._available_tools(tools)

        if not self.brief_keys:
            self.brief_keys = extract_keys_from_brief(self._get_brief(obs))

        curr_img = getattr(obs, "image", None)
        motion = compute_motion_centroid(self.last_image, curr_img)
        self.last_image = curr_img

        if motion is None:
            self.stagnant_steps += 1
        else:
            self.stagnant_steps = 0

        # Early frames or stagnant screen: click through start button sweep
        if (self.step_count <= 3 or self.stagnant_steps >= 4) and "click" in tool_map:
            pt = self.sweep_points[self.step_count % len(self.sweep_points)]
            return Action(tool="click", params={"x": pt[0], "y": pt[1]})

        # If clear motion centroid detected and mouse tool available, interact periodically
        if motion is not None and "click" in tool_map and self.step_count % 3 == 0:
            cx, cy, _ = motion
            return Action(tool="click", params={"x": cx, "y": cy})

        # Cycle through brief-extracted control keys
        key = self.brief_keys[self.step_count % len(self.brief_keys)]
        return self._make_key_action(tool_map, key)
