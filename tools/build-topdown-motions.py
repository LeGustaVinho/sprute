"""Build the bundled top-down motion presets from Template-kun and Quaternius."""

import importlib.util
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "assets/template-kun/template-kun.glb"
MOTIONS = ROOT / "motions"
SOURCE_GAITS = {
    "walk-backward": "jog-bwd",
    "walk-strafe-left": "jog-left",
    "walk-strafe-right": "jog-right",
}

# Rebuilding needs NumPy and SciPy, without loading the ComfyUI node package.
package = importlib.util.module_from_spec(importlib.util.spec_from_loader("sprute_nodes", loader=None, is_package=True))
package.__path__ = [str(ROOT / "custom_nodes/sprute")]
sys.modules[package.__name__] = package
from sprute_nodes import motion_file, retarget


def build_gaits(rig):
    for name, source in SOURCE_GAITS.items():
        _, _, loop, tracks, hips = retarget.retarget(MOTIONS / "quaternius" / f"{source}.glb", "", MODEL)
        # Reduce the jog's vertical bounce and upper-body swing for a slower walk.
        hips[:, 1] = hips[:, 1].mean() + 0.6 * (hips[:, 1] - hips[:, 1].mean())
        for bone in ("Spine", "Spine1", "Spine2", "Neck", "Head", "LeftArm", "RightArm", "LeftForeArm", "RightForeArm"):
            poses = Rotation.from_quat(tracks[bone])
            center = poses.mean()
            tracks[bone] = (center * Rotation.from_rotvec((center.inv() * poses).as_rotvec() * 0.6)).as_quat()
        motion_file.write(MOTIONS / f"{name}.glb", MODEL, name, len(hips) / 1.25, loop,
                          {rig.bone[bone]: poses for bone, poses in tracks.items()}, hips,
                          source=f"Quaternius {source}, slowed and upper-body motion reduced")


def aim_arm(rig, translation, rotations, side, target):
    """Set the upper arm and forearm so the hand reaches a target in world space."""
    arm, forearm, hand = (rig.bone[side + part] for part in ("Arm", "ForeArm", "Hand"))
    world = rig.world(translation, rotations)
    shoulder, elbow, wrist = world[[arm, forearm, hand], :3, 3]
    upper = np.linalg.norm(elbow - shoulder)
    lower = np.linalg.norm(wrist - elbow)
    ray = target - shoulder
    distance = np.linalg.norm(ray)
    heading = ray / distance
    reach = np.clip(distance, abs(upper - lower) + 1e-4, upper + lower - 1e-4)
    target = shoulder + heading * reach
    pole = np.array([0.45 if side == "Left" else -0.45, -1, 0])
    pole -= heading * np.dot(pole, heading)
    pole /= np.linalg.norm(pole)
    along = (upper**2 - lower**2 + reach**2) / (2 * reach)
    bend = shoulder + heading * along + pole * np.sqrt(max(0, upper**2 - along**2))

    for joint, child, goal in ((arm, forearm, bend), (forearm, hand, target)):
        world = rig.world(translation, rotations)
        origin = world[joint, :3, 3]
        turn = retarget.shortest_turn(world[child, :3, 3] - origin, goal - origin)
        parent = retarget.pure(world[rig.parents[joint]])
        current = retarget.pure(world[joint])
        rotations[joint] = Rotation.from_matrix(parent.T @ turn @ current).as_quat()


def build_extinguish(rig):
    _, _, _, idle, hips = motion_file.read(MOTIONS / "idle.glb")
    translation = rig.translation.copy()
    translation[rig.hips] = hips[0]
    base = rig.rotation.copy()
    for bone, track in idle.items():
        base[rig.bone[bone]] = track[0]
    rest = rig.world(translation, base)
    torso = rest[rig.bone["Spine2"], :3, 3]
    tracks = []
    for angle in np.arange(24) * (2 * np.pi / 24):
        sweep = np.sin(angle)
        rotations = base.copy()
        spine = rig.bone["Spine2"]
        rotations[spine] = (Rotation.from_quat(base[spine]) *
                            Rotation.from_euler("y", 8 * sweep, degrees=True)).as_quat()
        aim_arm(rig, translation, rotations, "Left", torso + [0.13, -0.16, 0.09])
        aim_arm(rig, translation, rotations, "Right", torso + [-0.07 + 0.11 * sweep, -0.09, 0.17])
        tracks.append(rotations)
    tracks = np.stack(tracks)
    motion_file.write(MOTIONS / "extinguish-fire.glb", MODEL, "extinguish-fire", 24, True,
                      {index: tracks[:, index] for index in rig.bone.values()},
                      np.repeat(hips[:1], len(tracks), axis=0), source="Template-kun nozzle sweep")


if __name__ == "__main__":
    skeleton = retarget.Skeleton(MODEL)
    build_gaits(skeleton)
    build_extinguish(skeleton)
