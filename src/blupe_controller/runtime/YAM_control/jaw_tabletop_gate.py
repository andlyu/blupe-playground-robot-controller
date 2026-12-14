"""Jaw-aware swept checks with explicit separation of modeled and bounded travel."""

from dataclasses import dataclass
import math
import os

import mujoco
import numpy as np

from YAM_control.hardware_safety import SafetyViolation


_FULL_TRAVEL = ((0.0, 1.0), (0.0, 1.0))


@dataclass(frozen=True)
class ContactPolicy:
    tabletop_penetration_m: float
    other_penetration_m: float
    block_other_touch: bool = False


def prepare_jaw_packet(operator, snapshot, gripper_targets):
    if os.environ.get("YAM_JAW_TABLETOP_PREFLIGHT") != "1":
        return None
    configured = getattr(operator, "_jaw_clearance", None)
    if configured is None:
        raise SafetyViolation("collision_checker_unavailable")
    geometry, padding_m = configured
    collision_model = getattr(operator, "_collision_model", None)
    if collision_model is None:
        collision_model = operator._safety_data.model
        policy = ContactPolicy(0.0, 0.0, block_other_touch=True)
    else:
        if getattr(operator, "_tabletop_geom_id", None) != collision_model.geom("floor").id:
            raise SafetyViolation("collision_checker_unavailable")
        policy = ContactPolicy(1e-9, .020 + 1e-9)
    clearance = geometry.on_model(collision_model, padding_m=padding_m)
    gate = JawTabletopGate(clearance, collision_model, policy)
    return gate.for_packet((snapshot.left.gripper, snapshot.right.gripper), gripper_targets)


class JawTabletopGate:
    """Evaluate calibrated finger-to-plane clearance alongside legacy contacts.

    The new geometry replaces finger/plane pairs only. Any other contact
    uses its station's existing policy, including contacts of the same
    fingers with arms, bases, or other modeled objects.
    """

    def __init__(self, clearance, model, policy):
        self._clearance = clearance
        self._model = model
        self._policy = policy
        self._plane = model.geom("floor").id

    def for_packet(self, measured, targets, *, dispatch_opening_bounds=None):
        return PacketJawCheck(self, measured, targets, dispatch_opening_bounds)

    def _evaluate(self, data, joints, opening_bounds):
        self._clearance.pose(joints, data)
        legacy_jaw_blocked = False
        for contact in data.contact[:data.ncon]:
            distance = float(contact.dist)
            if not math.isfinite(distance):
                raise ValueError("Nonfinite MuJoCo contact distance")
            if self._clearance.is_legacy_finger_floor_contact(contact.geom1, contact.geom2):
                legacy_jaw_blocked |= (self._policy.block_other_touch
                                       or distance < -self._policy.tabletop_penetration_m)
                continue
            if self._plane in (contact.geom1, contact.geom2):
                if self._policy.block_other_touch or distance < -self._policy.tabletop_penetration_m:
                    return False, legacy_jaw_blocked
            elif self._policy.block_other_touch or distance < -self._policy.other_penetration_m:
                return False, legacy_jaw_blocked
        distance = self._clearance.predicted_floor_distance(data, opening_bounds)
        return (distance >= -self._policy.tabletop_penetration_m), legacy_jaw_blocked


class PacketJawCheck:
    """Keep the earliest conservative rejection and locate any modeled contact."""

    def __init__(self, owner, measured, targets, dispatch_opening_bounds):
        positions = np.asarray([measured, *targets], dtype=float)
        if (positions.ndim != 2 or positions.shape[1] != 2 or positions.shape[0] < 2
                or not np.all(np.isfinite(positions)) or np.any((positions < 0) | (positions > 1))):
            raise ValueError("Expected finite normalized openings for both arms")
        self._owner = owner
        self._data = mujoco.MjData(owner._model)
        lows = np.minimum.accumulate(positions, axis=0)[1:]
        highs = np.maximum.accumulate(positions, axis=0)[1:]
        self._modeled_openings = np.stack((lows, highs), axis=-1)
        if dispatch_opening_bounds is None:
            self._dispatch_openings = None
        else:
            bounds = np.asarray(dispatch_opening_bounds, dtype=float)
            if (bounds.shape != self._modeled_openings.shape or not np.all(np.isfinite(bounds))
                    or np.any(bounds[..., 0] < 0) or np.any(bounds[..., 1] > 1)
                    or np.any(bounds[..., 0] > lows) or np.any(bounds[..., 1] < highs)):
                raise ValueError("Dispatch opening bounds must contain the measured and commanded path")
            self._dispatch_openings = bounds.copy()
        self._first_conservative_rejection = None

    def check(self, joints, waypoint):
        """Return False on known modeled collision, deferring aperture uncertainty."""
        clear, legacy_jaw_blocked = self._owner._evaluate(
            self._data, joints, self._modeled_openings[waypoint])
        if not clear:
            return False
        if self._first_conservative_rejection is None:
            bounds = _FULL_TRAVEL if self._dispatch_openings is None else self._dispatch_openings[waypoint]
            distance = self._owner._clearance.predicted_floor_distance(self._data, bounds)
            unbounded_legacy_contact = self._dispatch_openings is None and legacy_jaw_blocked
            if unbounded_legacy_contact or distance < -self._owner._policy.tabletop_penetration_m:
                self._first_conservative_rejection = waypoint, joints
        return True

    def require_dispatch_clearance(self):
        if self._first_conservative_rejection is not None:
            waypoint, sample = self._first_conservative_rejection
            error = SafetyViolation("predicted_collision", waypoint=waypoint)
            error.collision_sample_rad = sample
            error.jaw_opening_uncertain = self._dispatch_openings is None
            raise error
