"""Kinematic hand-object replay in Genesis.

The 28-DoF MANO-derived URDF is driven directly from ``urdf_dof`` (6 floating-base
+ 22 finger DoF), the object mesh from ``object_{position,rotation}``. Dynamics are
switched off (gravity 0, collisions off): this is playback of recorded kinematics,
not a re-simulation. Overlays: recorded 21 keypoints, contact points and
contact-force arrows. Frame selection follows ``timestamps_s``.

Genesis is imported lazily so the rest of the package works without it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..geometry import PlaybackClock, rotation_angle_between, rotvec_to_quat_wxyz
from ..model import HAND_DOF_NAMES, Trajectory


@dataclass
class ReplayOptions:
    speed: float = 1.0
    start: int = 0
    end: int | None = None
    loop: bool = False
    show_viewer: bool = True
    cpu: bool = False
    show_contacts: bool = True
    show_keypoints: bool = True
    force_scale: float = 0.01      # metres of arrow per newton
    point_radius: float = 0.004
    record: Path | None = None     # mp4 path; renders offscreen at ``fps``
    fps: int = 60
    res: tuple[int, int] = (1280, 720)
    hand_color: tuple = (0.93, 0.76, 0.66, 1.0)
    object_color: tuple = (1.0, 0.85, 0.2, 1.0)


def _np(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def _morph(cls, **kw):
    """Build a Genesis morph, dropping optional kwargs a given version may not accept."""
    optional = ("collision",)
    try:
        return cls(**kw)
    except Exception:  # noqa: BLE001 - pydantic/TypeError differ between versions
        for k in optional:
            kw.pop(k, None)
        return cls(**kw)


class GenesisReplayer:
    def __init__(self, traj: Trajectory, hand_urdf: Path, object_mesh: Path, opts: ReplayOptions):
        self.traj, self.opts = traj, opts
        self.hand_urdf, self.object_mesh = Path(hand_urdf), Path(object_mesh)
        self.clock = PlaybackClock(traj.timestamps_s, opts.speed, opts.start, opts.end, opts.loop)
        self._oquat = rotvec_to_quat_wxyz(traj.object_rotvec)
        self._built = False

    # -- scene ---------------------------------------------------------------
    def build(self) -> None:
        import genesis as gs

        self.gs = gs
        gs.init(backend=gs.cpu if self.opts.cpu else gs.gpu, logging_level="warning")

        centre = self.traj.object_pos[self.clock.start].astype(float)
        cam_pos = tuple(centre + np.array([0.45, -0.45, 0.30]))
        cam_look = tuple(centre)

        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=1.0 / 60.0, gravity=(0.0, 0.0, 0.0)),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=cam_pos, camera_lookat=cam_look, camera_fov=40, refresh_rate=60, ),
            vis_options=gs.options.VisOptions(show_world_frame=True, world_frame_size=0.1),
            show_viewer=self.opts.show_viewer and self.opts.record is None,
        )

        self.hand = self.scene.add_entity(_morph(
            gs.morphs.URDF, file=str(self.hand_urdf), fixed=True, collision=False),
            surface=gs.surfaces.Default(color=self.opts.hand_color))
        self.obj = self.scene.add_entity(_morph(
            gs.morphs.Mesh, file=str(self.object_mesh), collision=False),
            surface=gs.surfaces.Default(color=self.opts.object_color))

        self.cam = None
        if self.opts.record is not None:
            self.cam = self.scene.add_camera(res=self.opts.res, pos=cam_pos, lookat=cam_look,
                                             fov=40, GUI=False)
        self.scene.build()

        self._dof_idx = [self.hand.get_joint(n).dofs_idx_local[0] for n in HAND_DOF_NAMES]
        self._built = True

    # -- per-frame state -----------------------------------------------------
    def apply_frame(self, k: int) -> None:
        t = self.traj
        self.hand.set_dofs_position(t.urdf_dof[k].astype(np.float32), self._dof_idx)
        self.obj.set_pos(t.object_pos[k].astype(np.float32))
        self.obj.set_quat(self._oquat[k])
        self._draw_overlays(k)
        self.scene.step()

    def _draw_overlays(self, k: int) -> None:
        o, scene = self.opts, self.scene
        scene.clear_debug_objects()
        if o.show_keypoints:
            scene.draw_debug_spheres(poss=self.traj.joint_positions[k], radius=o.point_radius,
                                     color=(0.1, 0.6, 1.0, 0.8))
        if not o.show_contacts:
            return
        c = self.traj.contacts
        for r in c.records_at(k):
            pts = c.points_of(r)
            if len(pts) == 0:
                continue
            scene.draw_debug_spheres(poss=pts, radius=o.point_radius * 0.75, color=(1.0, 0.1, 0.1, 0.9))
            vec = c.force_world[r] * o.force_scale
            if np.linalg.norm(vec) > 1e-4:  # zero-length arrows can fail to build
                scene.draw_debug_arrow(pos=pts.mean(axis=0), vec=vec, radius=0.0015,
                                       color=(1.0, 0.45, 0.0, 0.9))

    # -- run modes -----------------------------------------------------------
    def run(self) -> None:
        if not self._built:
            self.build()
        if self.opts.record is not None:
            self._record()
        elif self.opts.show_viewer:
            self._interactive()
        else:
            self.apply_frame(self.clock.start)

    def _interactive(self) -> None:
        t0, last, last_print = time.perf_counter(), -1, 0.0
        try:
            while True:
                now = time.perf_counter() - t0
                k = self.clock.frame_at(now)
                if k is None:
                    break
                if k != last:
                    self.apply_frame(k)
                    last = k
                else:
                    self.scene.step()
                if now - last_print > 0.5:
                    last_print = now
                    print(f"\r{self.traj.trajectory_id}  frame {k}/{self.traj.num_frames}  "
                          f"t={self.traj.timestamps_s[k] - self.traj.timestamps_s[0]:6.2f}s  "
                          f"contacts={len(self.traj.contacts.records_at(k))}", end="", flush=True)
        except KeyboardInterrupt:
            pass
        print()

    def _record(self) -> None:
        frames = self.clock.frames_for_fps(self.opts.fps)
        self.cam.start_recording()
        for k in frames:
            self.apply_frame(k)
            self.cam.render()
        self.opts.record.parent.mkdir(parents=True, exist_ok=True)
        self.cam.stop_recording(save_to_filename=str(self.opts.record), fps=self.opts.fps)
        print(f"wrote {self.opts.record} ({len(frames)} frames @ {self.opts.fps} fps)")

    # -- simulator-side validation --------------------------------------------
    def validate_in_sim(self, frames: list[int] | None = None) -> list[str]:
        """Compare Genesis forward kinematics against the *recorded* keypoints.

        Link names are not mapped to keypoints yet, so each recorded keypoint is
        matched to its nearest link origin; the printed link names are what you need
        to build that mapping (see README, 'Next steps').
        """
        if not self._built:
            self.build()
        t, lines = self.traj, []
        n = self.clock.end - self.clock.start
        frames = frames or [self.clock.start, self.clock.start + n // 2, self.clock.end - 1]

        link_names = [l.name for l in self.hand.links]
        lines.append(f"hand links ({len(link_names)}): {', '.join(link_names)}")
        palm = next((i for i, nme in enumerate(link_names) if "palm" in nme.lower()), None)

        for k in frames:
            self.apply_frame(k)
            pos = _np(self.hand.get_links_pos()).reshape(-1, 3)
            d = np.linalg.norm(t.joint_positions[k][:, None, :] - pos[None, :, :], axis=2).min(axis=1)
            lines.append(f"frame {k}: keypoint -> nearest link origin: mean {d.mean() * 1e3:.1f} mm, "
                         f"max {d.max() * 1e3:.1f} mm")
            if palm is not None:
                lines.append(f"frame {k}: palm link vs global_position_world_m: "
                             f"{np.linalg.norm(pos[palm] - t.hand_pos[k]) * 1e3:.1f} mm")
            q = _np(self.obj.get_quat()).reshape(-1)
            ref = self._oquat[k]
            lines.append(f"frame {k}: object quat error vs recorded: "
                         f"{np.degrees(2 * np.arccos(min(1.0, abs(float(np.dot(q, ref)))))):.2f} deg, "
                         f"pos error {np.linalg.norm(_np(self.obj.get_pos()).reshape(-1) - t.object_pos[k]) * 1e3:.2f} mm")
        return lines
