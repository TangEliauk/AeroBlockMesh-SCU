"""Queue-based planar block decomposition with explicit success/truncation.

All retained parts, including failures and unfinished parts, remain available
for coverage checks. Merely exhausting the queue never turns failures into a
successful episode. Invalid policy actions are not replaced by rule actions.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Tuple

import numpy as np
from shapely.geometry import Polygon

from geometry import (DEFAULT_CUT_ANGLES, build_graph_from_triangulation,
                      compute_aspect_ratio, compute_reward, cut_polygon,
                      get_model_vertices, is_quadrilateral, normalize_polygon,
                      normalize_cut_angles, triangulate_polygon)


@lru_cache(maxsize=8192)
def geometry_state(shape, mesh_max_area):
    vertices, triangles = triangulate_polygon(shape, mesh_max_area)
    model_vertices = get_model_vertices(shape)
    return dict(shape=shape, tri_vertices=vertices, tri_triangles=triangles,
                model_vertices=model_vertices,
                graph=build_graph_from_triangulation(vertices, triangles, model_vertices))


class BlockDecompositionEnv:
    def __init__(self, max_steps: int = 50, max_consecutive_failures: int = 3,
                 mesh_max_area: float | None = None, action_angles=DEFAULT_CUT_ANGLES):
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        if max_consecutive_failures is not None and max_consecutive_failures < 1:
            raise ValueError("max_consecutive_failures must be positive or None")
        self.max_steps = int(max_steps)
        self.max_consecutive_failures = max_consecutive_failures
        self.mesh_max_area = mesh_max_area
        self.action_angles = normalize_cut_angles(action_angles)
        self.current_shape = None
        self.initial_shape = None
        self.shape_queue = []
        self.quadrilaterals = []
        self.failed_shapes = []
        self.episode_history = []
        self.step_count = 0
        self.total_reward = 0.0
        self.consecutive_failures = 0
        self.invalid_cuts = 0
        self.valid_cuts = 0
        self.terminated = False
        self.truncated = False
        self.termination_reason = "not_started"
        self._state_cache = None

    def reset(self, shape: Polygon) -> Dict | None:
        shape = normalize_polygon(shape)
        self.initial_shape = shape
        self.current_shape = shape
        self.shape_queue = []
        self.quadrilaterals = []
        self.failed_shapes = []
        self.episode_history = []
        self.step_count = 0
        self.total_reward = 0.0
        self.consecutive_failures = 0
        self.invalid_cuts = 0
        self.valid_cuts = 0
        self.terminated = False
        self.truncated = False
        self.termination_reason = "running"
        self._state_cache = None
        if is_quadrilateral(shape):
            self.quadrilaterals.append(shape)
            self.current_shape = None
            self.terminated = True
            self.termination_reason = "completed"
        return self._get_state()

    def get_bootstrap_state(self) -> Dict | None:
        """Retain continuation value at a rollout time limit, never after success."""
        return self._get_state(include_truncated=True)

    def _get_state(self, include_truncated: bool = False) -> Dict | None:
        if self.current_shape is None or self.terminated or (self.truncated and not include_truncated):
            return None
        if self._state_cache is None:
            self._state_cache = geometry_state(self.current_shape, self.mesh_max_area)
        return self._state_cache

    def step(self, vertex_idx: int, action: int, deterministic: bool = False) -> Tuple[Dict | None, float, bool, Dict]:
        """Apply one cut and rotate an unsuccessful part to the end of the queue."""
        if self.initial_shape is None:
            raise RuntimeError("Call reset before step")
        if self.terminated or self.truncated:
            return None, 0.0, True, self._info(self.termination_reason)
        state = self._get_state()
        if not isinstance(vertex_idx, (int, np.integer)):
            raise TypeError("vertex_idx must be an integer mesh-node index")
        if vertex_idx < 0 or vertex_idx >= len(state["tri_vertices"]):
            raise IndexError("Mesh-node index out of range")
        if not state["graph"]["is_model_vertex"][vertex_idx]:
            raise ValueError("Actions are allowed only at model vertices")
        if not isinstance(action, (int, np.integer)) or not 0 <= action < len(self.action_angles):
            raise ValueError("Action index is outside the configured angle list")
        angle = self.action_angles[action]
        vertex_pos = state["tri_vertices"][vertex_idx].copy()
        previous_shape = self.current_shape
        parts = cut_polygon(previous_shape, vertex_pos, angle)
        reward = compute_reward(parts, previous_shape.area)
        self.total_reward += reward
        self.step_count += 1
        invalid = len(parts) == 1
        result = "invalid_cut" if invalid else "cut"
        if invalid:
            self.invalid_cuts += 1
            self.consecutive_failures += 1
            if (self.max_consecutive_failures is not None
                    and self.consecutive_failures >= self.max_consecutive_failures):
                self.failed_shapes.append(previous_shape)
                self.consecutive_failures = 0
                result = "part_failed"
            else:
                self.shape_queue.append(previous_shape)
            self.current_shape = self.shape_queue.pop(0) if self.shape_queue else None
            self._state_cache = None
        else:
            self.valid_cuts += 1
            self.consecutive_failures = 0
            for part in parts:
                if is_quadrilateral(part):
                    self.quadrilaterals.append(part)
                else:
                    self.shape_queue.append(part)
            self.current_shape = self.shape_queue.pop(0) if self.shape_queue else None
            self._state_cache = None
        if self.current_shape is None:
            self.terminated = True
            self.termination_reason = "failed" if self.failed_shapes else "completed"
            result = self.termination_reason
        elif self.step_count >= self.max_steps:
            self.truncated = True
            self.termination_reason = "max_steps_reached"
            result = self.termination_reason
        self.episode_history.append({
            "state": state, "vertex_idx": int(vertex_idx), "action": int(action),
            "angle_degrees": angle, "reward": reward, "parts": list(parts), "invalid_cut": invalid,
        })
        info = self._info(result)
        info.update(vertex_idx=int(vertex_idx), action=int(action), angle_degrees=angle, vertex_pos=vertex_pos.tolist(),
                    n_parts=len(parts), reward=reward,
                    n_quads_in_step=sum(is_quadrilateral(part) for part in parts), invalid_cut=invalid)
        done = self.terminated or self.truncated
        return self._get_state(), reward, done, info

    def _info(self, result: str) -> Dict:
        return {
            "result": result, "terminated": self.terminated, "truncated": self.truncated,
            "success": self.terminated and not self.failed_shapes and self.current_shape is None and not self.shape_queue,
        }

    def get_decomposition_result(self) -> List[Polygon]:
        result = list(self.quadrilaterals)
        if self.current_shape is not None:
            result.append(self.current_shape)
        return result + list(self.shape_queue) + list(self.failed_shapes)

    def compute_episode_metrics(self) -> Dict:
        n_quads = len(self.quadrilaterals)
        n_remaining = len(self.shape_queue) + int(self.current_shape is not None)
        n_failed = len(self.failed_shapes)
        parts = self.get_decomposition_result()
        retained_area = sum(part.area for part in parts)
        metrics = {
            "n_quads": n_quads, "n_remaining": n_remaining, "n_failed": n_failed,
            "n_total": len(parts), "total_reward": float(self.total_reward),
            "steps": self.step_count, "quad_ratio": n_quads / max(len(parts), 1),
            "invalid_cuts": self.invalid_cuts, "valid_cuts": self.valid_cuts,
            "terminated": self.terminated, "truncated": self.truncated,
            "termination_reason": self.termination_reason,
            "success": bool(self.terminated and n_remaining == 0 and n_failed == 0),
            "initial_area": float(self.initial_shape.area) if self.initial_shape is not None else 0.0,
            "retained_area": float(retained_area),
        }
        metrics["area_error"] = abs(metrics["initial_area"] - retained_area)
        if self.quadrilaterals:
            ratios = [compute_aspect_ratio(part) for part in self.quadrilaterals]
            metrics.update(avg_aspect_ratio=float(np.mean(ratios)), max_aspect_ratio=float(max(ratios)),
                           min_aspect_ratio=float(min(ratios)))
        return metrics
