"""
planner_linear_interp.py - 구간별 선형 보간 + 전체 포즈 IK 계획기

흐름:
  1. MPPI EE 경로를 경유점 기준으로 구간 분할
  2. 각 구간에서 N개 점 샘플링
       - 위치: 구간 MPPI 경로를 균일 보간
       - 방향: 구간 시작/끝 방향 사이를 SLERP
  3. 각 점에서 전체 포즈 IK (위치+방향) — 다중 재시작
  4. 이전 구성에서 관절 이동이 가장 적은 IK 해 선택
"""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from robot_fk import fk_ee_pose_numpy
from analytical_ik import AnalyticalIK, solve as _ik_solve


def _full_pose_ik(
    target_pos: np.ndarray,    # (3,) EE 목표 위치
    target_R: np.ndarray,      # (3,3) EE 목표 방향
    q_init: np.ndarray,        # (6,) 초기 관절 구성 (해 선택 기준)
    joint_limits: np.ndarray,  # (6,2)
    **_kwargs,                 # 기존 n_iters/lam 등 무시
) -> tuple:
    """
    전체 포즈 IK: 해석적 closed-form IK.

    Returns:
        q:   (6,) 관절 구성
        err: 최종 위치+방향 오차 norm
    """
    _aik = AnalyticalIK(joint_limits)
    q = _aik._best_candidate(target_pos, target_R, q_init)

    if q is None:
        # 관절 한계 내 해 없음 → 한계 클램핑 후 오차만 반환
        q_raw = _ik_solve(target_pos, target_R)
        if q_raw is None:
            q = np.array(q_init, dtype=np.float64)
        else:
            q = np.clip(q_raw, joint_limits[:, 0], joint_limits[:, 1])

    pos_cur, R_cur = fk_ee_pose_numpy(q)
    R_err  = target_R @ R_cur.T
    skew   = (R_err - R_err.T) / 2.0
    omega  = np.array([skew[2, 1], skew[0, 2], skew[1, 0]])
    err    = float(np.sqrt(np.linalg.norm(target_pos - pos_cur) ** 2
                           + np.linalg.norm(omega) ** 2))
    return q, err


class LinearInterpolator:
    """
    구간별 선형 보간 + 전체 포즈 IK 경로 계획기.

    Args:
        joint_limits:   (6,2) 관절 한계
        n_per_segment:  구간당 샘플 포인트 수
        n_restarts:     포인트당 IK 재시작 횟수 (q_cur + 랜덤)
        ik_iters:       IK 반복 횟수
        ik_tol:         IK 수렴 허용 오차
        max_ik_err:     이 오차 이하의 해만 후보로 인정
    """

    def __init__(
        self,
        joint_limits: np.ndarray,
        n_per_segment: int = 20,
        n_restarts: int = 5,
        ik_iters: int = 100,
        ik_tol: float = 1e-3,
        max_ik_err: float = 0.05,
    ):
        self.jl            = np.array(joint_limits, dtype=np.float64)
        self.n_per_segment = n_per_segment
        self.n_restarts    = n_restarts
        self.ik_iters      = ik_iters
        self.ik_tol        = ik_tol
        self.max_ik_err    = max_ik_err

    def _split_path(
        self,
        ee_path: np.ndarray,   # (T, 3)
        wp_positions: list,    # list of (3,) arrays
    ) -> list:
        """
        MPPI EE 경로를 경유점 위치 기준으로 분할.

        Returns:
            split_idxs: 구간 경계 인덱스 리스트 (길이 = n_segs + 1)
                        [0, idx_wp0, idx_wp1, ..., T-1]
        """
        split_idxs  = [0]
        search_from = 0
        for wp in wp_positions:
            wp_arr = np.array(wp, dtype=np.float64)
            dists  = np.linalg.norm(ee_path[search_from:] - wp_arr, axis=1)
            idx    = search_from + int(np.argmin(dists))
            split_idxs.append(idx)
            search_from = idx
        split_idxs.append(len(ee_path) - 1)
        return split_idxs

    def plan(
        self,
        q_start: np.ndarray,   # (6,)  시작 관절 구성
        goal_R: np.ndarray,    # (3,3) 목표 방향
        waypoints: list,       # [(pos_arr, R_3x3), ...] 경유점 위치+방향
        ee_path: np.ndarray,   # (T, 3) MPPI EE 경로
        status_cb=None,
    ) -> np.ndarray:           # (M, 6) 관절 궤적
        """
        경로 계획.

        각 구간:
          - 위치: MPPI EE 경로의 해당 구간을 균일 보간
          - 방향: 구간 시작 R → 구간 끝 R 사이를 SLERP
          - IK:   위치+방향 목표로 다중 재시작 IK → 최소 관절 이동 해 선택

        Returns:
            traj_q: (M, 6) 관절 궤적 (시작점 포함)
        """
        ee_path = np.array(ee_path, dtype=np.float64)

        # 구간 분할
        wp_positions = [np.array(pos, dtype=np.float64) for pos, _ in waypoints]
        split_idxs   = self._split_path(ee_path, wp_positions)
        n_segs       = len(split_idxs) - 1

        # 구간별 시작/끝 방향 수집
        # seg_Rs[i] = i번 구간 시작 방향, seg_Rs[i+1] = i번 구간 끝 방향
        _, R_start = fk_ee_pose_numpy(q_start)
        seg_Rs = [np.array(R_start, dtype=np.float64)]
        for _, R in waypoints:
            seg_Rs.append(np.array(R, dtype=np.float64))
        seg_Rs.append(np.array(goal_R, dtype=np.float64))

        traj_q = [q_start.copy().astype(np.float64)]
        q_cur  = q_start.copy().astype(np.float64)

        for seg_i in range(n_segs):
            i0, i1   = split_idxs[seg_i], split_idxs[seg_i + 1]
            R_s      = seg_Rs[seg_i]
            R_e      = seg_Rs[seg_i + 1]
            seg_path = ee_path[i0:i1 + 1]          # (L, 3)

            if len(seg_path) < 2:
                continue

            n      = self.n_per_segment
            # t=0 은 구간 시작(현재 q_cur)이므로 제외, t=1(구간 끝) 포함
            t_vals = np.linspace(0.0, 1.0, n + 1)[1:]   # (n,)

            # SLERP: 방향 보간
            key_rots   = Rotation.from_matrix(np.stack([R_s, R_e]))
            slerp_fn   = Slerp([0.0, 1.0], key_rots)
            interp_Rs  = slerp_fn(t_vals).as_matrix()   # (n, 3, 3)

            # 위치 보간: 구간 MPPI 경로를 균일 t로 보간
            t_path     = np.linspace(0.0, 1.0, len(seg_path))
            interp_pos = np.stack([
                np.interp(t_vals, t_path, seg_path[:, j]) for j in range(3)
            ], axis=1)                                   # (n, 3)

            for pt_i in range(n):
                pos_tgt = interp_pos[pt_i]
                R_tgt   = interp_Rs[pt_i]

                # 초기값 후보: 현재 q + (n_restarts-1)개 랜덤
                inits   = [q_cur.copy()]
                for _ in range(self.n_restarts - 1):
                    inits.append(
                        np.random.uniform(self.jl[:, 0], self.jl[:, 1])
                    )

                best_q  = None
                best_dq = float('inf')

                for q_init in inits:
                    q_sol, err = _full_pose_ik(
                        pos_tgt, R_tgt, q_init, self.jl,
                        n_iters=self.ik_iters, tol=self.ik_tol,
                    )
                    if err < self.max_ik_err:
                        dq_norm = float(np.linalg.norm(q_sol - q_cur))
                        if dq_norm < best_dq:
                            best_q  = q_sol
                            best_dq = dq_norm

                if best_q is None:
                    # 모든 재시작 실패 → 현재 구성 유지
                    best_q = q_cur.copy()

                traj_q.append(best_q)
                q_cur = best_q

            if status_cb:
                status_cb(
                    f"Linear Interp: 구간 {seg_i + 1}/{n_segs} 완료 "
                    f"({len(traj_q)}개 포인트)"
                )

        return np.array(traj_q, dtype=np.float64)
