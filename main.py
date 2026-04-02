"""
main.py - viser 기반 로봇 경로 계획 환경

플래너:   ② Parallel MPPI (실시간)
옵티마이저: ③ B-spline 5차 (MPPI 미리보기 결과에 적용)

브라우저에서 http://localhost:8080 접속
"""

import threading
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
import trimesh
import viser
from scipy.spatial.transform import Rotation

from robot_fk import (fk_body_poses, fk_ee_batch, fk_ee_numpy,
                       fk_ee_pose_numpy, jacobian_numpy, jacobian_full_numpy)
from mppi import CartesianMPPI
from analytical_ik import AnalyticalIK


# ============================================================
# STL 메시 로드 및 전처리
# ============================================================

ASSET_DIR = Path(__file__).parent / "assets"

# (body_index, mesh_file, color_rgb)
# body_index: fk_body_poses 반환값 기준 (0=world, 1=link_1, ..., 6=link_6)
MESH_DEFS = [
    (0, "MF1013_0_0.stl", (0.65, 0.65, 0.65)),  # base - metal
    (1, "MF1013_1_0.stl", (0.90, 0.90, 0.90)),  # link_1 - white
    (2, "MF1013_2_0.stl", (0.90, 0.90, 0.90)),  # link_2a - white
    (2, "MF1013_2_1.stl", (0.65, 0.65, 0.65)),  # link_2b - metal
    (2, "MF1013_2_2.stl", (0.90, 0.90, 0.90)),  # link_2c - white
    (3, "MF1013_3_0.stl", (0.90, 0.90, 0.90)),  # link_3 - white
    (4, "MF1013_4_0.stl", (0.90, 0.90, 0.90)),  # link_4a - white
    (4, "MF1013_4_1.stl", (0.90, 0.90, 0.90)),  # link_4b - white
    (5, "MF1013_5_0.stl", (0.90, 0.90, 0.90)),  # link_5 - white
    (6, "MF1013_6_0.stl", (0.65, 0.65, 0.65)),  # link_6 - metal
]


def load_robot_meshes():
    """STL 파일 로드 및 스케일 변환 (mm → m)."""
    meshes = []
    for body_idx, filename, color in MESH_DEFS:
        m = trimesh.load(str(ASSET_DIR / filename))
        m.apply_scale(0.001)  # mm → m
        meshes.append({
            "body_idx": body_idx,
            "vertices": np.array(m.vertices, dtype=np.float32),
            "faces":    np.array(m.faces,    dtype=np.int32),
            "color":    color,
            "name":     filename.replace(".stl", ""),
        })
    print(f"메시 로드 완료: {len(meshes)}개 파트")
    return meshes


# ============================================================
# viser 로봇 시각화
# ============================================================

def rotmat_to_wxyz(R: np.ndarray) -> np.ndarray:
    """3x3 회전 행렬 → 쿼터니언 (w, x, y, z)."""
    xyzw = Rotation.from_matrix(R).as_quat()
    return np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float32)


def build_robot_vis(server: viser.ViserServer, meshes: list) -> list:
    """
    STL 메시로 로봇 시각화 핸들 생성 (초기 pose = identity).

    Returns:
        handles: list of viser MeshSimpleHandle
    """
    handles = []
    for m in meshes:
        h = server.scene.add_mesh_simple(
            f"/robot/{m['name']}",
            vertices=m["vertices"],
            faces=m["faces"],
            color=m["color"],
            flat_shading=False,
        )
        handles.append(h)
    return handles


def update_robot_vis(handles: list, meshes: list, q: np.ndarray) -> None:
    """
    관절 각도에 따라 각 메시의 pose(position + wxyz)를 업데이트.

    메시 geometry는 재업로드하지 않고 pose만 갱신 → 효율적.
    """
    poses = fk_body_poses(q)  # [I, T_link1, ..., T_link6] (7개의 4x4)

    for handle, m in zip(handles, meshes):
        T = poses[m["body_idx"]]          # 4x4 world transform
        handle.position = tuple(T[:3, 3].astype(float))
        handle.wxyz     = tuple(rotmat_to_wxyz(T[:3, :3]).astype(float))


# ============================================================
# 경유점 관리자
# ============================================================

class WaypointManager:
    """
    드래그 가능한 3D 경유점을 관리하는 클래스.

    각 경유점은 transform controls(3D), 구체 마커, GUI 폴더로 구성된다.
    """

    def __init__(self, server: viser.ViserServer):
        self.server = server
        self._waypoints = []   # list of dicts
        self._next_id = 0

    def add(self, default_pos=(0.4, 0.0, 0.9)):
        """씬과 GUI에 새 드래그 가능 경유점 추가."""
        wp_id = self._next_id
        self._next_id += 1

        # 3D: transform controls + 주황 구체 마커
        ctrl = self.server.scene.add_transform_controls(
            f"/waypoints/wp{wp_id}",
            scale=0.08,
            position=default_pos,
        )
        sphere = self.server.scene.add_icosphere(
            f"/waypoints/sphere{wp_id}",
            radius=0.03,
            color=(1.0, 0.7, 0.0),
            opacity=0.35,
        )

        # GUI: 폴더 + 위치 표시 + 삭제 버튼
        folder = self.server.gui.add_folder(f"경유점 {wp_id + 1}")
        with folder:
            lbl = self.server.gui.add_markdown(f"`{wp_id+1}` — 드래그로 이동")
            del_btn = self.server.gui.add_button(f"삭제")

        entry = dict(
            id=wp_id,
            ctrl=ctrl,
            sphere=sphere,
            folder=folder,
            lbl=lbl,
            del_btn=del_btn,
        )
        self._waypoints.append(entry)

        @del_btn.on_click
        def _del(_, _id=wp_id):
            self.remove(_id)

        return wp_id

    def remove(self, wp_id: int):
        """지정된 ID의 경유점 삭제."""
        for i, wp in enumerate(self._waypoints):
            if wp['id'] == wp_id:
                wp['ctrl'].remove()
                wp['sphere'].remove()
                wp['folder'].remove()
                self._waypoints.pop(i)
                return

    def positions(self) -> list:
        """현재 경유점 위치 목록 반환 (순서 유지)."""
        return [np.array(wp['ctrl'].position) for wp in self._waypoints]

    def poses(self) -> list:
        """현재 경유점의 (위치, wxyz) 목록 반환."""
        return [(np.array(wp['ctrl'].position), np.array(wp['ctrl'].wxyz))
                for wp in self._waypoints]

    def update_spheres(self):
        """구체 위치를 transform controls 위치로 동기화."""
        for wp in self._waypoints:
            pos = wp['ctrl'].position
            wp['sphere'].position = pos

    def count(self) -> int:
        return len(self._waypoints)


# ============================================================
# 장애물 관리자
# ============================================================

class ObstacleManager:
    """드래그 가능한 구체 장애물 관리."""

    def __init__(self, server: viser.ViserServer):
        self.server    = server
        self._obstacles = []
        self._next_id   = 0

    def add(self, default_pos=(0.5, 0.3, 0.8), default_radius=0.08):
        obs_id = self._next_id
        self._next_id += 1

        ctrl = self.server.scene.add_transform_controls(
            f"/obstacles/ctrl{obs_id}", scale=0.08,
            position=default_pos,
        )
        sphere = self.server.scene.add_icosphere(
            f"/obstacles/sphere{obs_id}",
            radius=default_radius,
            color=(1.0, 0.3, 0.1),
            opacity=0.35,
        )

        folder = self.server.gui.add_folder(f"장애물 {obs_id + 1}")
        with folder:
            gui_r  = self.server.gui.add_slider(
                "반지름 (m)", min=0.02, max=0.3, step=0.01, initial_value=default_radius
            )
            del_btn = self.server.gui.add_button("삭제")

        entry = dict(id=obs_id, ctrl=ctrl, sphere=sphere,
                     folder=folder, gui_r=gui_r, del_btn=del_btn)
        self._obstacles.append(entry)

        @del_btn.on_click
        def _del(_, _id=obs_id):
            self.remove(_id)

        return obs_id

    def remove(self, obs_id: int):
        for i, ob in enumerate(self._obstacles):
            if ob['id'] == obs_id:
                ob['ctrl'].remove(); ob['sphere'].remove(); ob['folder'].remove()
                self._obstacles.pop(i)
                return

    def update_spheres(self):
        for ob in self._obstacles:
            r = float(ob['gui_r'].value)
            ob['sphere'].position = ob['ctrl'].position
            ob['sphere'] = self.server.scene.add_icosphere(
                f"/obstacles/sphere{ob['id']}",
                radius=r, color=(1.0, 0.3, 0.1),
                position=ob['ctrl'].position, opacity=0.35,
            )

    def to_list(self) -> list:
        """planners에 전달할 포맷으로 변환."""
        return [
            {
                'center': np.array(ob['ctrl'].position, dtype=np.float64),
                'radius': float(ob['gui_r'].value),
            }
            for ob in self._obstacles
        ]

    def count(self) -> int:
        return len(self._obstacles)


# ============================================================
# 유틸리티
# ============================================================

def _wp_fracs_from_ee_path(traj: np.ndarray, wp_positions: list) -> list:
    """MPPI 궤적처럼 EE 공간 경유점만 있을 때, FK 후 EE 최근접점으로 wp_fracs 계산."""
    if not wp_positions:
        return []
    # 전체 궤적 EE 계산 (벡터화)
    ee_list = np.stack([fk_ee_numpy(q) for q in traj])  # (T, 3)
    fracs = []
    search_from = 0
    for wp_pos in wp_positions:
        wp_np = np.array(wp_pos, dtype=np.float64)
        diffs = ee_list[search_from:] - wp_np
        dists = (diffs * diffs).sum(axis=1)
        rel_idx = int(np.argmin(dists))
        idx = search_from + rel_idx
        fracs.append(float(np.clip(idx / max(len(traj) - 1, 1), 0.01, 0.99)))
        search_from = idx
    return fracs


def check_path_feasibility(path_q: np.ndarray, tol: float = 0.01) -> dict:
    """관절 궤적 연속성 검사."""
    if path_q is None or len(path_q) < 2:
        return {'n_points': 0, 'max_jump': 0.0, 'mean_jump': 0.0, 'ok': False}
    diffs = np.diff(path_q, axis=0)
    jumps = np.linalg.norm(diffs, axis=1)
    max_j  = float(jumps.max())
    mean_j = float(jumps.mean())
    return {
        'n_points':  len(path_q),
        'max_jump':  max_j,
        'mean_jump': mean_j,
        'ok': max_j < tol * 10,
    }


# ============================================================
# 메인
# ============================================================

def main():
    # ── MuJoCo 모델 로드 (관절 한계 추출 전용) ────────────────
    model = mujoco.MjModel.from_xml_path(
        str(Path(__file__).parent / "m1013.xml")
    )
    print(f"MuJoCo 모델 로드: {model.nq}개 관절")
    joint_limits = model.jnt_range[:6].copy()   # (6, 2) [rad]

    robot_meshes = load_robot_meshes()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"사용 디바이스: {device}")

    planner = CartesianMPPI(
        n_samples=2048, horizon=40, dt=0.02,
        temperature=0.02, noise_sigma=0.1,
        control_cost=0.05, goal_cost=100.0,
        device=device,
    )

    jac_stepper = AnalyticalIK(joint_limits)

    def _wxyz_to_rotmat(wxyz) -> np.ndarray:
        """viser wxyz 쿼터니언 → 3×3 회전 행렬."""
        w, x, y, z = float(wxyz[0]), float(wxyz[1]), float(wxyz[2]), float(wxyz[3])
        return Rotation.from_quat([x, y, z, w]).as_matrix()

    state = {
        "q":        np.zeros(6),
        "goal":     np.array([0.5, 0.0, 0.8]),
        "ee_pos":   fk_ee_numpy(np.zeros(6)),
        "ee_trajs": None,
        "costs":    None,
        "lock":     threading.Lock(),
    }

    plan_state = {
        'traj':       None,   # 현재 표시/재생 중인 궤적
        'rrt_result': None,   # MPPI 미리보기 결과 dict (B-spline 입력용)
        'traj_idx':   0,
        'planning':   False,
        'executing':  False,
        'status':     '대기 중',
    }

    # ── viser 서버 ────────────────────────────────────────────
    server = viser.ViserServer(port=8080)
    server.scene.set_up_direction("+z")

    # ══════════════════════════════════════════════════════════
    # GUI
    # ══════════════════════════════════════════════════════════

    # ── ① 환경 설정 ───────────────────────────────────────────
    with server.gui.add_folder("① 환경 설정"):
        server.gui.add_markdown(
            "**시작점**: 파란 핸들 드래그 (IK 자동 적용)\n\n"
            "**끝점**: 빨간 핸들 드래그\n\n"
            "**경유점**: 주황 구체 (추가/삭제 가능)"
        )
        gui_add_wp  = server.gui.add_button("+ 경유점 추가")
        gui_add_obs = server.gui.add_button("+ 장애물 추가")

    wp_manager  = WaypointManager(server)
    obs_manager = ObstacleManager(server)

    # ── ② Parallel MPPI ──────────────────────────────────────────────────────
    with server.gui.add_folder("② Parallel MPPI"):
        server.gui.add_markdown(
            "실시간 receding-horizon 제어.\n"
            "체크박스를 켜면 목표를 향해 즉시 움직입니다."
        )
        gui_mppi_running = server.gui.add_checkbox("MPPI 실행", initial_value=False)
        gui_n_samples    = server.gui.add_slider("샘플 수",         min=64,    max=4096,  step=64,    initial_value=2048)
        gui_horizon      = server.gui.add_slider("Horizon (T)",     min=5,     max=60,    step=5,     initial_value=40)
        gui_temperature  = server.gui.add_slider("Temperature (λ)", min=0.001, max=1.0,   step=0.001, initial_value=0.02)
        gui_noise        = server.gui.add_slider("Noise σ",         min=0.01,  max=1.0,   step=0.01,  initial_value=0.1)
        gui_ctrl_cost    = server.gui.add_slider("제어 비용",        min=0.0,   max=2.0,   step=0.01,  initial_value=1.0)
        server.gui.add_markdown("---")
        gui_mppi_preview_steps = server.gui.add_slider("미리보기 스텝 수", min=50, max=500, step=50, initial_value=200)
        gui_mppi_preview_btn   = server.gui.add_button("경로 미리보기 (오프라인 시뮬)")

    # ── ③ Linear Interpolator ────────────────────────────────────────────────
    with server.gui.add_folder("③ Linear Interpolator"):
        server.gui.add_markdown(
            "**MPPI 미리보기** 결과에 적용합니다.\n"
            "구간별로 N개 포인트를 샘플링하고, 방향은 SLERP으로 보간한 뒤\n"
            "전체 포즈 IK (위치+방향)로 관절 궤적을 생성합니다."
        )
        gui_li_n_per_seg = server.gui.add_slider("구간당 샘플 수",  min=5,  max=60, step=5,  initial_value=20)
        gui_li_restarts  = server.gui.add_slider("IK 재시작 수",    min=1,  max=10, step=1,  initial_value=5)
        gui_li_ik_iters  = server.gui.add_slider("IK 반복 수",      min=30, max=200, step=10, initial_value=100)
        gui_li_btn       = server.gui.add_button("Linear Interpolator 적용")
        gui_li_btn.disabled = True

    # ── ④ B-spline ────────────────────────────────────────────────────────────
    with server.gui.add_folder("④ B-spline (5차, 경로 최적화)"):
        server.gui.add_markdown(
            "**MPPI 미리보기** 결과에 적용합니다.\n"
            "EE 제어점을 **Cartesian 공간**에서 5차 B-spline으로 최적화한 뒤 배치 IK로 관절 궤적을 생성합니다."
        )
        gui_bs_ctrl   = server.gui.add_slider("제어점 수",          min=8,   max=50,   step=2,   initial_value=50)
        gui_bs_out    = server.gui.add_slider("출력 포인트",         min=40,  max=300,  step=10,  initial_value=100)
        gui_bs_iters  = server.gui.add_slider("반복 수",             min=100, max=2000, step=100, initial_value=500)
        gui_bs_wp     = server.gui.add_slider("경유점 가중치 (EE)",  min=10,  max=2000, step=10,  initial_value=1000)
        gui_bs_btn    = server.gui.add_button("B-spline 적용")
        gui_bs_btn.disabled = True

    # ── ④ 결과 시각화 ────────────────────────────────────────────────────────
    with server.gui.add_folder("④ 결과 시각화"):
        gui_vis_traj = server.gui.add_checkbox("궤적 표시", initial_value=True)
        gui_n_vis    = server.gui.add_slider("표시 궤적 수", min=5, max=100, step=5, initial_value=30)

    # ── ⑤ 로봇 실행 ──────────────────────────────────────────────────────────
    with server.gui.add_folder("⑤ 로봇 실행"):
        gui_playback_speed = server.gui.add_slider("재생 속도", min=0.1, max=10.0, step=0.1, initial_value=1.0)
        gui_exec_btn       = server.gui.add_button("실행 / 정지")
        gui_reset_plan_btn = server.gui.add_button("처음으로")
        gui_reset_robot    = server.gui.add_button("로봇 초기화")

    # ── 상태 표시 ─────────────────────────────────────────────
    with server.gui.add_folder("상태"):
        gui_ee_text    = server.gui.add_text("EE 위치",       initial_value="—")
        gui_goal_text  = server.gui.add_text("목표 위치",     initial_value="—")
        gui_error_text = server.gui.add_text("위치 오차 (m)", initial_value="—")
        gui_iter_text  = server.gui.add_text("MPPI 반복",     initial_value="0")
        gui_plan_status = server.gui.add_text("플래너 상태",  initial_value="대기 중")

    # ── 콜백 ─────────────────────────────────────────────────

    @gui_add_wp.on_click
    def _add_waypoint(_):
        default_pos = (0.4, 0.0, 0.9 + wp_manager.count() * 0.05)
        wp_manager.add(default_pos=default_pos)

    @gui_add_obs.on_click
    def _add_obstacle(_):
        default_pos = (0.5, 0.2 + obs_manager.count() * 0.15, 0.8)
        obs_manager.add(default_pos=default_pos)

    # ── 공통 헬퍼 ─────────────────────────────────────────────
    def _make_status_cb():
        def _status(msg: str):
            plan_state['status'] = msg
            print(f"[플래너] {msg}")
        return _status

    def _set_traj(traj, wp_positions):
        """궤적 저장 + 시각화 트리거."""
        plan_state['traj']            = traj
        plan_state['traj_idx']        = 0
        plan_state['_new_traj_ready'] = True
        plan_state['_wp_positions']   = wp_positions

    # ── Linear Interpolator 적용 ─────────────────────────────────
    @gui_li_btn.on_click
    def _apply_linear_interp(_):
        if plan_state['planning'] or plan_state['rrt_result'] is None:
            return
        plan_state['planning'] = True
        gui_li_btn.disabled    = True
        gui_bs_btn.disabled    = True
        plan_state['status']   = 'Linear Interpolator 실행 중...'

        def _li_thread():
            try:
                from planner_linear_interp import LinearInterpolator
                _status = _make_status_cb()
                rr = plan_state['rrt_result']

                wp_positions = rr.get('waypoint_positions', [])
                wp_wxyzs     = rr.get('waypoint_wxyzs', [])
                waypoints    = [
                    (np.array(pos, dtype=float), _wxyz_to_rotmat(wxyz))
                    for pos, wxyz in zip(wp_positions, wp_wxyzs)
                ]

                goal_R  = _wxyz_to_rotmat(np.array(goal_ctrl.wxyz))
                ee_path = rr.get('path_ee')

                interp = LinearInterpolator(
                    joint_limits,
                    n_per_segment=int(gui_li_n_per_seg.value),
                    n_restarts=int(gui_li_restarts.value),
                    ik_iters=int(gui_li_ik_iters.value),
                )
                t0 = time.time()
                traj_q = interp.plan(
                    q_start=rr['q_start'],
                    goal_R=goal_R,
                    waypoints=waypoints,
                    ee_path=ee_path,
                    status_cb=_status,
                )
                elapsed = time.time() - t0

                _set_traj(traj_q, wp_positions)
                feas = check_path_feasibility(traj_q)
                plan_state['status'] = (
                    f"Linear Interp 완료 ({elapsed:.1f}초, {len(traj_q)}점) "
                    f"최대 점프: {feas['max_jump']:.3f} rad — '실행/정지'로 재생"
                )
            except Exception as e:
                plan_state['status'] = f"Linear Interp 오류: {e}"
                import traceback; traceback.print_exc()
            finally:
                plan_state['planning'] = False
                gui_li_btn.disabled    = False
                gui_bs_btn.disabled    = False

        threading.Thread(target=_li_thread, daemon=True).start()

    # ── B-spline 적용 ─────────────────────────────────────────
    @gui_bs_btn.on_click
    def _apply_bspline(_):
        if plan_state['planning'] or plan_state['rrt_result'] is None:
            return
        plan_state['planning'] = True
        gui_bs_btn.disabled    = True
        gui_li_btn.disabled    = True
        plan_state['status']   = 'B-spline 최적화 중...'

        def _bspline_thread():
            try:
                from planner_bspline import BSplineOptimizer
                _status = _make_status_cb()
                rr = plan_state['rrt_result']

                wp_positions = rr.get('waypoint_positions', [])
                wp_fracs     = rr.get('wp_fracs', [])
                path_ee      = rr.get('path_ee')
                wp_wxyzs     = rr.get('waypoint_wxyzs', [])
                waypoints_ee_R = [_wxyz_to_rotmat(wxyz) for wxyz in wp_wxyzs]

                opt = BSplineOptimizer(
                    joint_limits,
                    n_ctrl=int(gui_bs_ctrl.value),
                    n_out=int(gui_bs_out.value),
                    n_iters=int(gui_bs_iters.value),
                    w_wp=float(gui_bs_wp.value),
                )
                goal_R = _wxyz_to_rotmat(np.array(goal_ctrl.wxyz))
                t0 = time.time()
                traj_q = opt.optimize_cartesian(
                    p_start=fk_ee_numpy(rr['q_start']),
                    p_goal=fk_ee_numpy(rr['q_goal']),
                    q_start=rr['q_start'],
                    q_goal=rr['q_goal'],
                    waypoints_ee=wp_positions,
                    waypoint_fracs=wp_fracs,
                    initial_cart_path=path_ee,
                    obstacles=obs_manager.to_list(),
                    status_cb=_status,
                    goal_R=goal_R,
                    waypoints_ee_R=waypoints_ee_R if waypoints_ee_R else None,
                )
                elapsed = time.time() - t0

                plan_state['rrt_result']['path'] = traj_q
                _set_traj(traj_q, wp_positions)
                feas = check_path_feasibility(traj_q)
                plan_state['status'] = (
                    f"B-spline 완료 ({elapsed:.1f}초) "
                    f"최대 점프: {feas['max_jump']:.3f} rad — '실행/정지'로 재생"
                )
            except Exception as e:
                plan_state['status'] = f"B-spline 오류: {e}"
                import traceback; traceback.print_exc()
            finally:
                plan_state['planning'] = False
                gui_bs_btn.disabled    = False
                gui_li_btn.disabled    = False

        threading.Thread(target=_bspline_thread, daemon=True).start()

    # ── MPPI 미리보기 ─────────────────────────────────────────
    @gui_mppi_preview_btn.on_click
    def _mppi_preview(_):
        if plan_state['planning']:
            return
        plan_state['planning'] = True
        gui_mppi_preview_btn.disabled = True
        gui_bs_btn.disabled           = True
        plan_state['status']          = 'MPPI 시뮬레이션 중...'

        def _preview_thread():
            try:
                with state["lock"]:
                    q_cur = state["q"].copy()
                goal_pos = np.array(goal_ctrl.position, dtype=float)
                n_steps  = int(gui_mppi_preview_steps.value)

                wp_poses     = wp_manager.poses()
                wp_positions = [p for p, _ in wp_poses]
                wp_wxyzs     = [wxyz for _, wxyz in wp_poses]
                planner.set_obstacles(obs_manager.to_list())
                t0 = time.time()
                traj = planner.simulate_trajectory(
                    q_cur, goal_pos, n_steps, joint_limits,
                    waypoints=wp_positions if wp_positions else None,
                )
                elapsed = time.time() - t0
                wp_fracs = _wp_fracs_from_ee_path(traj, wp_positions)
                path_ee = np.array([fk_ee_numpy(q) for q in traj])
                plan_state['rrt_result'] = {
                    'path':               traj,
                    'path_ee':            path_ee,
                    'q_start':            traj[0],
                    'q_goal':             traj[-1],
                    'waypoint_positions': wp_positions,
                    'waypoint_wxyzs':     wp_wxyzs,
                    'waypoint_configs':   [],
                    'wp_fracs':           wp_fracs,
                }
                _set_traj(traj, wp_positions)
                plan_state['status'] = (
                    f"MPPI 미리보기 완료 ({elapsed:.1f}초) — Linear Interpolator 또는 B-spline 적용"
                )
                gui_li_btn.disabled = False
                gui_bs_btn.disabled = False
            except Exception as e:
                plan_state['status'] = f"미리보기 오류: {e}"
                import traceback; traceback.print_exc()
            finally:
                plan_state['planning']        = False
                gui_mppi_preview_btn.disabled = False

        threading.Thread(target=_preview_thread, daemon=True).start()

    @gui_exec_btn.on_click
    def _toggle_exec(_):
        if plan_state['traj'] is None:
            plan_state['status'] = "계획된 궤적 없음"
            return
        plan_state['executing'] = not plan_state['executing']
        plan_state['status'] = "궤적 실행 중..." if plan_state['executing'] else "일시 정지"

    @gui_reset_plan_btn.on_click
    def _reset_plan(_):
        plan_state['traj_idx']  = 0
        plan_state['executing'] = False
        if plan_state['traj'] is not None:
            q0 = plan_state['traj'][0].copy()
            with state["lock"]:
                state["q"]      = q0
                state["ee_pos"] = fk_ee_numpy(q0)
        plan_state['status'] = '처음으로 이동됨'

    @gui_reset_robot.on_click
    def _reset_robot(_):
        q_zero = np.zeros(6)
        ee_zero = fk_ee_numpy(q_zero)
        with state["lock"]:
            state["q"]      = q_zero
            state["ee_pos"] = ee_zero
        start_ctrl.position = tuple(float(v) for v in ee_zero)
        planner.reset()
        plan_state.update({'traj': None, 'rrt_result': None, 'traj_idx': 0,
                           'executing': False, 'status': '대기 중'})
        gui_bs_btn.disabled = True
        server.scene.add_line_segments(
            "/plan/ee_path",
            points=np.zeros((1, 2, 3), dtype=np.float32),
            colors=np.zeros((1, 2, 3), dtype=np.float32),
            line_width=1.0,
        )
        print("로봇 초기화")

    # ── 씬 오브젝트 ───────────────────────────────────────────
    server.scene.add_grid("/ground", width=4.0, height=4.0, cell_size=0.2, plane="xy")

    # 끝점: 빨간 핸들
    goal_ctrl = server.scene.add_transform_controls(
        "/goal_ctrl", scale=0.12, position=(0.5, 0.0, 0.8)
    )
    server.scene.add_icosphere("/goal_sphere", radius=0.04, color=(1.0, 0.2, 0.2), opacity=0.35)

    # 시작점: 파란 핸들 (항상 드래그 가능, IK 자동 적용)
    _ee_init = fk_ee_numpy(np.zeros(6))
    start_ctrl = server.scene.add_transform_controls(
        "/start_ctrl", scale=0.12, position=tuple(float(v) for v in _ee_init)
    )
    server.scene.add_icosphere(
        "/start_sphere", radius=0.035, color=(0.2, 0.5, 1.0), opacity=0.35  # 파란 구체
    )

    robot_handles = build_robot_vis(server, robot_meshes)
    update_robot_vis(robot_handles, robot_meshes, np.zeros(6))

    # 현재 EE 위치 마커 (초록 소구체)
    server.scene.add_icosphere("/robot/ee", radius=0.02, color=(0.1, 1.0, 0.3))

    server.scene.add_line_segments(
        "/mppi/trajectories",
        points=np.zeros((1, 2, 3), dtype=np.float32),
        colors=np.zeros((1, 2, 3), dtype=np.float32),
        line_width=1.5,
    )

    # ── EE 드래그 IK 스레드 ───────────────────────────────────
    # start_ctrl을 드래그하면 MPPI와 관계없이 항상 IK로 로봇 이동
    _start_ik_last = [_ee_init.copy()]

    def start_ik_thread():
        while True:
            time.sleep(0.05)
            target = np.array(start_ctrl.position, dtype=float)
            if np.linalg.norm(target - _start_ik_last[0]) < 0.005:
                continue
            _start_ik_last[0] = target.copy()
            if gui_mppi_running.value:
                continue
            with state["lock"]:
                q_init = state["q"].copy()
            try:
                q_new = jac_stepper.ik(q_init, target, n_iters=150, tol=0.005)
                if q_new is None:
                    continue
            except Exception as e:
                print(f"[시작점 IK 오류] {e}")
                continue
            with state["lock"]:
                state["q"]      = q_new
                state["ee_pos"] = fk_ee_numpy(q_new)

    threading.Thread(target=start_ik_thread, daemon=True).start()

    # ── MPPI 스레드 ───────────────────────────────────────────
    mppi_iter    = [0]
    mppi_wp_idx  = [0]   # 현재 추적 중인 경유점 인덱스 (len(wps) = goal)
    _mppi_was_running = [False]

    def mppi_thread():
        while True:
            # ── GUI 파라미터 항상 동기화 (MPPI 실행 여부와 무관) ──
            planner.n_samples      = int(gui_n_samples.value)
            planner.temperature    = float(gui_temperature.value)
            planner.control_cost   = float(gui_ctrl_cost.value)
            new_horizon = int(gui_horizon.value)
            if planner.horizon != new_horizon:
                planner.horizon = new_horizon
                planner.reset()

            if not gui_mppi_running.value:
                _mppi_was_running[0] = False
                time.sleep(0.05)
                continue

            # MPPI가 새로 켜지면 경유점 인덱스 초기화
            if not _mppi_was_running[0]:
                mppi_wp_idx[0] = 0
                _mppi_was_running[0] = True

            with state["lock"]:
                q       = state["q"].copy()
                ee_pos_ = state["ee_pos"].copy()

            goal_pos_  = np.array(goal_ctrl.position, dtype=float)
            wp_list    = wp_manager.positions()

            # 경유점 순차 추적: 현재 경유점 도달 시 다음으로 전환
            if wp_list and mppi_wp_idx[0] < len(wp_list):
                current_target = np.array(wp_list[mppi_wp_idx[0]], dtype=float)
                if float(np.linalg.norm(ee_pos_ - current_target)) < 0.04:
                    mppi_wp_idx[0] += 1
                    planner.reset()
                    current_target = (np.array(wp_list[mppi_wp_idx[0]], dtype=float)
                                      if mppi_wp_idx[0] < len(wp_list) else goal_pos_)
            else:
                current_target = goal_pos_

            ee_error = float(np.linalg.norm(ee_pos_ - current_target))
            if ee_error < 0.001:
                time.sleep(0.05)
                continue

            planner.noise_sigma = float(gui_noise.value)
            planner.set_obstacles(obs_manager.to_list())

            try:
                u_ee, _, costs = planner.plan(ee_pos_, current_target)
            except Exception as e:
                print(f"[MPPI 오류] {e}")
                time.sleep(0.01)
                continue

            # EE 속도 + 방향 오차 → 관절 속도 (전체 6×6 Jacobian J⁺)
            goal_wxyz = np.array(goal_ctrl.wxyz)
            goal_R    = _wxyz_to_rotmat(goal_wxyz)
            _, R_cur  = fk_ee_pose_numpy(q.astype(np.float32))
            R_err  = goal_R @ R_cur.T
            skew   = (R_err - R_err.T) / 2
            omega  = np.array([skew[2, 1], skew[0, 2], skew[1, 0]]) * 0.5

            J_full  = jacobian_full_numpy(q.astype(np.float32))    # (6, 6)
            # DLS: dq = J^T (J J^T + λI)^{-1} err
            A       = J_full @ J_full.T + 1e-4 * np.eye(6)
            u_joint = J_full.T @ np.linalg.solve(A, np.concatenate([u_ee, omega]))  # (6,)

            q_new = np.clip(
                q + u_joint * planner.dt,
                joint_limits[:, 0], joint_limits[:, 1],
            )

            n_vis = int(gui_n_vis.value)
            try:
                ee_trajs = planner.get_ee_trajectories(ee_pos_, n_vis)
            except Exception:
                ee_trajs = None

            with state["lock"]:
                state["q"]        = q_new
                state["ee_pos"]   = fk_ee_numpy(q_new)
                state["ee_trajs"] = ee_trajs
                state["costs"]    = costs.cpu().numpy() if hasattr(costs, "cpu") else costs

            mppi_iter[0] += 1

    threading.Thread(target=mppi_thread, daemon=True).start()
    print("Viser 시작: http://localhost:8080")

    # ── 메인 루프 (~30 fps) ───────────────────────────────────
    while True:
        try:
            with state["lock"]:
                q        = state["q"].copy()
                ee_pos   = state["ee_pos"].copy()
                ee_trajs = state["ee_trajs"]
                costs_np = state["costs"]

            # 목표 위치
            goal_pos = np.array(goal_ctrl.position, dtype=float)
            with state["lock"]:
                state["goal"] = goal_pos

            # 시작점 구체를 start_ctrl 위치에 동기화
            # (MPPI 실행 중이면 start_ctrl을 현재 EE로 고정)
            if gui_mppi_running.value:
                start_ctrl.position = tuple(float(v) for v in ee_pos)
            server.scene.add_icosphere(
                "/start_sphere", radius=0.035, color=(0.2, 0.5, 1.0),
                position=start_ctrl.position, opacity=0.35,
            )

            wp_manager.update_spheres()
            obs_manager.update_spheres()

            # ── 계획된 궤적 재생 모드 (RRT+TrajOpt / MPPI 미리보기) ──
            if not gui_mppi_running.value:
                if plan_state.get('_new_traj_ready', False):
                    plan_state['_new_traj_ready'] = False
                    traj_vis = plan_state['traj']
                    if traj_vis is not None:
                        ee_positions = np.array([fk_ee_numpy(traj_vis[i])
                                                 for i in range(len(traj_vis))])
                        segs = np.stack(
                            [ee_positions[:-1], ee_positions[1:]], axis=1
                        ).astype(np.float32)
                        t_arr = np.linspace(0, 1, len(segs))
                        c_line = np.stack(
                            [1 - t_arr, t_arr, np.full_like(t_arr, 0.3)], axis=1
                        ).astype(np.float32)
                        server.scene.add_line_segments(
                            "/plan/ee_path", points=segs,
                            colors=np.stack([c_line, c_line], axis=1),
                            line_width=3.0,
                        )
                        for i, wp_p in enumerate(plan_state.get('_wp_positions', [])):
                            server.scene.add_icosphere(
                                f"/plan/wp_{i}", radius=0.04, color=(1.0, 0.6, 0.0),
                                position=tuple(float(v) for v in wp_p), opacity=0.35,
                            )

                if plan_state['executing'] and plan_state['traj'] is not None:
                    traj = plan_state['traj']
                    idx  = min(int(plan_state['traj_idx']), len(traj) - 1)
                    q    = traj[idx].copy()
                    ee_pos = fk_ee_numpy(q)
                    with state["lock"]:
                        state["q"]      = q
                        state["ee_pos"] = ee_pos
                    plan_state['traj_idx'] += float(gui_playback_speed.value)
                    if plan_state['traj_idx'] >= len(traj):
                        plan_state['executing'] = False
                        plan_state['traj_idx']  = len(traj) - 1
                        plan_state['status']    = "재생 완료"

                server.scene.add_line_segments(
                    "/mppi/trajectories",
                    points=np.zeros((1, 2, 3), dtype=np.float32),
                    colors=np.zeros((1, 2, 3), dtype=np.float32),
                    line_width=1.0,
                )

            # ── Parallel MPPI 실행 중 ────────────────────────
            else:
                server.scene.add_line_segments(
                    "/plan/ee_path",
                    points=np.zeros((1, 2, 3), dtype=np.float32),
                    colors=np.zeros((1, 2, 3), dtype=np.float32),
                    line_width=1.0,
                )

                if gui_vis_traj.value and ee_trajs is not None:
                    n_vis   = ee_trajs.shape[0]
                    T_steps = ee_trajs.shape[1]
                    n_segs  = n_vis * (T_steps - 1)

                    if costs_np is not None and len(costs_np) >= n_vis:
                        c_norm = costs_np[:n_vis] - costs_np[:n_vis].min()
                        c_norm /= c_norm.max() + 1e-8
                    else:
                        c_norm = np.full(n_vis, 0.5)

                    pts = np.zeros((n_segs, 2, 3), dtype=np.float32)
                    col = np.zeros((n_segs, 2, 3), dtype=np.float32)
                    si  = 0
                    for i in range(n_vis):
                        r = float(c_norm[i])
                        c = np.array([r, 1.0 - r, 0.3], dtype=np.float32)
                        for t in range(T_steps - 1):
                            pts[si, 0] = ee_trajs[i, t]
                            pts[si, 1] = ee_trajs[i, t + 1]
                            col[si]    = c
                            si += 1
                    if si > 0:
                        server.scene.add_line_segments(
                            "/mppi/trajectories",
                            points=pts[:si], colors=col[:si], line_width=1.5,
                        )
                elif not gui_vis_traj.value:
                    server.scene.add_line_segments(
                        "/mppi/trajectories",
                        points=np.zeros((1, 2, 3), dtype=np.float32),
                        colors=np.zeros((1, 2, 3), dtype=np.float32),
                        line_width=1.0,
                    )

            # ── 공통 씬 업데이트 ──────────────────────────────
            server.scene.add_icosphere(
                "/goal_sphere", radius=0.04, color=(1.0, 0.2, 0.2),
                position=tuple(float(v) for v in goal_pos), opacity=0.35,
            )
            update_robot_vis(robot_handles, robot_meshes, q)
            server.scene.add_icosphere(
                "/robot/ee", radius=0.02, color=(0.1, 1.0, 0.3),
                position=tuple(float(v) for v in ee_pos),
            )

            gui_ee_text.value    = f"({ee_pos[0]:.3f}, {ee_pos[1]:.3f}, {ee_pos[2]:.3f})"
            gui_goal_text.value  = f"({goal_pos[0]:.3f}, {goal_pos[1]:.3f}, {goal_pos[2]:.3f})"
            gui_error_text.value = f"{np.linalg.norm(ee_pos - goal_pos):.4f}"

            # MPPI 경유점 추적 상태 표시
            if gui_mppi_running.value:
                wps = wp_manager.positions()
                if wps:
                    idx = mppi_wp_idx[0]
                    if idx < len(wps):
                        gui_iter_text.value = f"iter {mppi_iter[0]}  경유점 {idx+1}/{len(wps)} 추적 중"
                    else:
                        gui_iter_text.value = f"iter {mppi_iter[0]}  최종 목표 추적 중"
                else:
                    gui_iter_text.value = str(mppi_iter[0])
            else:
                gui_iter_text.value = str(mppi_iter[0])

            gui_plan_status.value = plan_state['status']

        except Exception as e:
            print(f"[시각화 오류] {e}")
            import traceback; traceback.print_exc()

        time.sleep(0.033)  # ~30 fps


if __name__ == "__main__":
    main()
