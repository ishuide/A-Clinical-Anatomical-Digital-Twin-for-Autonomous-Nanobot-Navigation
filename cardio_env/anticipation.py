"""Experimental steering variants for the resting-flow regime."""

import numpy as np

from .planners import GraphGuidedPlanner, _unit


class AnticipationPlanner(GraphGuidedPlanner):
    def __init__(self, mode="adaptive"):
        super().__init__()
        if mode not in ("early", "adaptive", "clearance"):
            raise ValueError(mode)
        self.mode = mode
        self.name = "Anticipation " + mode

    def reset(self, env, target_tip):
        super().reset(env, target_tip)
        self.lengths = {k: s.length for k, s in env.digital_env.segments.items()}
        self.enabled = env.shift_cfg.flow_scale >= 0.5
        self.first_miss = None
        self.last_fork = None

    def _desired_lateral(self, sensed):
        goal, active = super()._desired_lateral(sensed)
        if not self.enabled or not active:
            return goal, active
        g = sensed.geom
        dist = max(0, self.lengths[g.segment_id] - g.s_arc)
        speed = max(1e-9, float(sensed.v_flow @ g.tangent))
        reach = dist / speed * self._max_force / self._gamma
        plan = self._plans[g.segment_id]
        d = _unit(plan.lateral_dir - (plan.lateral_dir @ g.tangent) * g.tangent)
        offset = float(sensed.radial_vector @ d)
        gap = plan.dividing_offset * g.local_radius - offset
        self.last_fork = dict(
            parent=g.segment_id,
            distance_m=dist,
            speed=speed,
            offset_m=offset,
            time_s=dist / speed,
            gap_m=gap,
            reach_m=reach,
            clearance_m=g.wall_clearance,
        )
        # Prioritise motion across the dividing streamline over centring in its plane.
        urgency = 1.0 if self.mode == "early" else min(1.0, max(0.0, gap) / max(reach, 1e-12))
        orth = sensed.radial_vector - offset * d
        result = goal + urgency * orth
        if self.mode == "clearance":
            limit = max(0.0, 0.85 * g.local_radius - self._bot_radius)
            result *= min(1.0, limit / max(1e-15, np.linalg.norm(result)))
        return result, True

    def act(self, obs, info):
        seg = info["sensed"].geom.segment_id
        if seg not in self._target_edges and self.first_miss is None and self.last_fork:
            self.first_miss = dict(self.last_fork, entered=seg)
        return super().act(obs, info)
