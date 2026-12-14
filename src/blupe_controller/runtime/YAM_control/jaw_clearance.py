"""Compare LINEAR_4310 finger geometry to a controller's modeled floor."""

from dataclasses import dataclass
import math
import os
from pathlib import Path

import mujoco
import numpy as np


_ARM_NAMES = ("left", "right")
_JAW_NAMES = ("tip_left", "tip_right")
_FULL_OPENING_RANGE = ((0.0, 1.0), (0.0, 1.0))


def load_jaw_clearance(logger):
    cad_xml = os.environ.get("YAM_JAW_CAD_XML")
    if not cad_xml:
        return None
    try:
        padding_m = float(os.environ.get("YAM_JAW_DIAGNOSTIC_PADDING_M", "0"))
        return LinearJawClearance(cad_xml), padding_m
    except Exception:
        logger.exception("Could not load jaw-clearance diagnostics")
        return None


def jaw_collision_details(operator, violation, snapshot, gripper_targets, logger):
    configured = getattr(operator, "_jaw_clearance", None)
    sample = getattr(violation, "collision_sample_rad", None)
    if configured is None or sample is None or violation.waypoint is None:
        return {}
    try:
        geometry, padding_m = configured
        model = getattr(operator, "_collision_model", None)
        if model is None:
            model = operator._safety_data.model
        measured = (snapshot.left.gripper, snapshot.right.gripper)
        result = geometry.on_model(model, padding_m=padding_m).compare(
            sample, measured, gripper_targets[:violation.waypoint + 1])
        return {"jaw_clearance": result}
    except Exception:
        logger.exception("Could not compare jaw clearance at rejected pose")
        return {}


@dataclass(frozen=True)
class JawShape:
    name: str
    closed_vertices_m: np.ndarray
    full_travel_m: np.ndarray

    def world_low_point(self, wrist, opening_range, padding_rotation, padding_m):
        rotation = wrist.xmat.reshape(3, 3)
        vertical = rotation[2]
        full_travel_z = float(vertical @ self.full_travel_m)
        fraction = opening_range[0] if full_travel_z >= 0 else opening_range[1]
        index = int(np.argmin(self.closed_vertices_m @ vertical))
        local_point = self.closed_vertices_m[index] + fraction * self.full_travel_m
        padding_corner = -padding_m * np.sign(vertical @ padding_rotation)
        local_point += padding_rotation @ padding_corner
        return wrist.xpos + rotation @ local_point, fraction


class LinearJawClearance:
    """Read-only geometry for the existing wrist frame and a horizontal plane.

    Fractions describe travel between the CAD endpoints. Command history and
    motor feedback can be compared here but do not bound physical tracking.
    """

    def __init__(self, cad_xml: str | Path):
        cad = mujoco.MjModel.from_xml_path(str(cad_xml))
        closed = mujoco.MjData(cad)
        opened = mujoco.MjData(cad)
        for name in _JAW_NAMES:
            body = cad.body(name)
            if body.jntnum[0] != 1 or body.geomnum[0] != 1:
                raise ValueError(f"Expected one jaw slide and mesh for {name}")
            joint = cad.joint(int(body.jntadr[0]))
            if joint.type[0] != mujoco.mjtJoint.mjJNT_SLIDE:
                raise ValueError(f"Expected a slide joint for {name}")
            lower, upper = joint.range
            if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
                raise ValueError(f"Invalid jaw travel for {name}")
            closed.qpos[joint.qposadr[0]] = lower
            opened.qpos[joint.qposadr[0]] = upper
        mujoco.mj_kinematics(cad, closed)
        mujoco.mj_kinematics(cad, opened)

        root = closed.body("gripper")
        wrist_rotation = root.xmat.reshape(3, 3)
        grasp = closed.site("grasp_site")
        self._grasp_pos = wrist_rotation.T @ (grasp.xpos - root.xpos)
        self._grasp_rotation = wrist_rotation.T @ grasp.xmat.reshape(3, 3)
        jaws = []
        for name in _JAW_NAMES:
            geom_id = int(cad.body(name).geomadr[0])
            geom = cad.geom(geom_id)
            if geom.type[0] != mujoco.mjtGeom.mjGEOM_MESH:
                raise ValueError(f"Expected a CAD mesh for {name}")
            mesh = cad.mesh(int(geom.dataid[0]))
            start = mesh.vertadr[0]
            vertices = cad.mesh_vert[start:start + mesh.vertnum[0]]
            transform = closed.geom(geom_id)
            world_vertices = vertices @ transform.xmat.reshape(3, 3).T + transform.xpos
            travel_world = opened.geom(geom_id).xpos - transform.xpos
            jaws.append(JawShape(name, (world_vertices - root.xpos) @ wrist_rotation,
                                 wrist_rotation.T @ travel_world))
        self._jaws = tuple(jaws)

    def on_model(self, model, *, padding_m=0.0):
        return StationJawClearance(self, model, padding_m=padding_m)


class StationJawClearance:
    def __init__(self, geometry: LinearJawClearance, model, *, padding_m):
        if not math.isfinite(padding_m) or padding_m < 0:
            raise ValueError("Jaw padding must be finite and non-negative")
        floor = model.geom("floor")
        if floor.type[0] != mujoco.mjtGeom.mjGEOM_PLANE or floor.bodyid[0] != 0:
            raise ValueError("Expected a world-fixed floor plane")
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, floor.quat)
        if not np.allclose(rotation.reshape(3, 3)[:, 2], [0, 0, 1], atol=1e-8):
            raise ValueError("Expected a horizontal floor plane facing up")
        self._floor_z = float(floor.pos[2])
        self._floor_id = floor.id
        self._padding_m = padding_m
        self._padding_rotation = geometry._grasp_rotation
        self._model = model
        self._jaws = geometry._jaws
        bindings = []
        for side in _ARM_NAMES:
            wrist = model.body(f"{side}_link6")
            grasp = model.body(f"{side}_grasp")
            mujoco.mju_quat2Mat(rotation, grasp.quat)
            if (grasp.parentid[0] != wrist.id
                    or not np.allclose(grasp.pos, geometry._grasp_pos, rtol=0, atol=1e-6)
                    or not np.allclose(rotation.reshape(3, 3), geometry._grasp_rotation, rtol=0, atol=1e-6)):
                raise ValueError(f"CAD grasp pose differs from the {side} controller wrist")
            joints = tuple(int(model.joint(f"{side}_joint{index}").qposadr[0]) for index in range(1, 7))
            bindings.append((wrist.id, joints))
        self._bindings = tuple(bindings)
        self._finger_geoms = frozenset(
            model.geom(f"{side}_ee_finger_{finger}").id
            for side in _ARM_NAMES for finger in ("a", "b")
        )

    def pose(self, joints_rad, data):
        joints = np.asarray(joints_rad, dtype=float)
        if joints.shape != (12,) or not np.all(np.isfinite(joints)):
            raise ValueError("Expected twelve finite arm joint positions")
        for arm, (_, addresses) in enumerate(self._bindings):
            data.qpos[list(addresses)] = joints[arm * 6:(arm + 1) * 6]
        data.qvel[:] = 0.0
        mujoco.mj_forward(self._model, data)

    def predicted_floor_distance(self, data, openings=_FULL_OPENING_RANGE):
        """Smallest signed distance over supplied jaw intervals, in metres."""
        ranges = np.asarray(openings, dtype=float)
        if (ranges.shape != (2, 2) or not np.all(np.isfinite(ranges))
                or np.any(ranges[:, 0] < 0) or np.any(ranges[:, 1] > 1)
                or np.any(ranges[:, 0] > ranges[:, 1])):
            raise ValueError("Expected a finite, ordered opening interval for each jaw pair")
        minimum = math.inf
        for arm, (wrist_id, _) in enumerate(self._bindings):
            wrist = data.body(wrist_id)
            vertical = wrist.xmat.reshape(3, 3)[2]
            padding_z = self._padding_m * np.abs(vertical @ self._padding_rotation).sum()
            for jaw in self._jaws:
                slide_z = float(vertical @ jaw.full_travel_m)
                most_downward_slide = min(slide_z * ranges[arm, 0], slide_z * ranges[arm, 1])
                closed_z = float(np.min(jaw.closed_vertices_m @ vertical))
                height = float(wrist.xpos[2] + closed_z + most_downward_slide - padding_z)
                minimum = min(minimum, height - self._floor_z)
        if not math.isfinite(minimum):
            raise ValueError("Nonfinite jaw clearance")
        return minimum

    def is_legacy_finger_floor_contact(self, geom1, geom2):
        return ((geom1 == self._floor_id and geom2 in self._finger_geoms)
                or (geom2 == self._floor_id and geom1 in self._finger_geoms))

    def compare(self, joints_rad, measured, command_prefix):
        """Report the measured pose, command range and full-travel clearances."""
        positions = np.asarray([measured, *command_prefix], dtype=float)
        if (positions.ndim != 2 or positions.shape[1] != 2
                or not np.all(np.isfinite(positions)) or np.any((positions < 0) | (positions > 1))):
            raise ValueError("Expected finite normalized gripper openings")

        data = mujoco.MjData(self._model)
        self.pose(joints_rad, data)
        result = {"mode": "diagnostic", "floor_z_m": self._floor_z,
                  "jaw_padding_m": self._padding_m, "arms": {}}
        for arm, side in enumerate(_ARM_NAMES):
            column = positions[:, arm]
            width = (float(column.min()), float(column.max()))
            wrist = data.body(self._bindings[arm][0])
            result["arms"][side] = {
                "measured_opening": float(column[0]),
                "requested_opening": float(column[-1]),
                "measured_and_requested_range": list(width),
                "jaws": {jaw.name: {
                    "at_measured_opening": self._clearance(jaw, wrist, (column[0], column[0])),
                    "at_requested_opening": self._clearance(jaw, wrist, (column[-1], column[-1])),
                    "over_measured_and_requested_range": self._clearance(jaw, wrist, width),
                    "over_full_travel": self._clearance(jaw, wrist, (0.0, 1.0)),
                } for jaw in self._jaws},
            }
        result["modeled_floor_contacts"] = [
            {"geom": self._model.geom(other).name, "distance_mm": float(contact.dist) * 1000}
            for contact in data.contact[:data.ncon]
            if self._floor_id in (contact.geom1, contact.geom2)
            for other in (contact.geom2 if contact.geom1 == self._floor_id else contact.geom1,)
        ]
        return result

    def _clearance(self, jaw, wrist, opening_range):
        point, fraction = jaw.world_low_point(wrist, opening_range, self._padding_rotation, self._padding_m)
        return {
            "distance_mm": float((point[2] - self._floor_z) * 1000),
            "opening": float(fraction),
            "point_world_m": point.tolist(),
        }
