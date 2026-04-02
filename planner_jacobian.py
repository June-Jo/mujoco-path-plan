"""
planner_jacobian.py - Jacobian pseudo-inverse 기반 EE 추적 플래너

용도:
  - 실시간 EE 드래그 IK (빠른 반복 Jacobian IK)
  - 독립 경로 추적 플래너

MPPI나 RRT와 달리 샘플링 없이 현재 위치에서 목표로 직접 수렴.
"""

import numpy as np
import torch


class JacobianStepper:
    """
    Jacobian pseudo-inverse 기반 반복 IK / EE 추적기.

    각 스텝: dq = J^+(q) · (target_ee - FK(q))
    damped least-squares: J^+ = J^T (J J^T + λI)^{-1}
    장애물 인식: set_obstacles()로 설정된 구체 장애물과 선분-구체 충돌 검사.
    """

    def __init__(
        self,
        joint_limits: np.ndarray,
        device: str = 'cpu',
        damp: float = 1e-4,
        step_limit: float = 0.1,   # 스텝당 최대 관절 변화량 (rad)
    ):
        self.jl         = np.array(joint_limits, dtype=np.float64)
        self.device     = device
        self.damp       = damp
        self.step_limit = step_limit
        self._obstacles = []   # list of {'center': np.ndarray(3,), 'radius': float}

        self._q_min = torch.tensor(self.jl[:, 0], dtype=torch.float32, device=device)
        self._q_max = torch.tensor(self.jl[:, 1], dtype=torch.float32, device=device)

    def set_obstacles(self, obstacles):
        """obstacles: list of {'center': array-like(3,), 'radius': float}"""
        self._obstacles = [
            {'center': np.array(o['center'], dtype=np.float64),
             'radius': float(o['radius'])}
            for o in obstacles
        ]

    def _collides(self, q: np.ndarray) -> bool:
        """관절 구성에서 링크 선분-구체 충돌 검사. 장애물 없으면 즉시 False."""
        if not self._obstacles:
            return False
        from robot_fk import fk_body_poses, EE_OFFSET
        poses = fk_body_poses(q)
        pts = [np.array([0.0, 0.0, 0.0])]
        for i in range(1, 7):
            pts.append(poses[i][:3, 3].copy())
        T6 = poses[6]
        ee = (T6 @ np.array([EE_OFFSET[0], EE_OFFSET[1], EE_OFFSET[2], 1.0]))[:3]
        pts.append(ee)
        for obs in self._obstacles:
            c = obs['center']
            r = obs['radius'] + 0.04   # 4 cm 안전 마진
            for i in range(len(pts) - 1):
                a = pts[i]; b = pts[i + 1]; ab = b - a
                len2 = float(np.dot(ab, ab))
                if len2 < 1e-10:
                    if float(np.linalg.norm(a - c)) < r: return True
                    continue
                t = float(np.clip(np.dot(c - a, ab) / len2, 0.0, 1.0))
                if float(np.linalg.norm(a + t * ab - c)) < r: return True
        return False

    def _jac_dls(self, q_t: torch.Tensor) -> torch.Tensor:
        """DLS pseudo-inverse: J^+ = J^T (J J^T + λI)^{-1}, q_t: (6,) → (6, 3)"""
        from robot_fk import jacobian_batch_numerical
        J   = jacobian_batch_numerical(q_t.unsqueeze(0), self.device)[0]   # (3, 6)
        A   = J @ J.T + self.damp * torch.eye(3, device=self.device)       # (3, 3)
        # solve A X = J  →  X = (JJ^T + λI)^{-1} J  →  J^+ = X^T
        J_pinv = torch.linalg.solve(A, J).T                                 # (6, 3)
        return J_pinv

    def step(self, q: np.ndarray, target_ee: np.ndarray) -> np.ndarray:
        """
        Jacobian IK 한 스텝. 새 관절 각도 반환.

        Args:
            q:         현재 관절 각도 (6,)
            target_ee: 목표 EE 위치 (3,)
        Returns:
            q_new: 업데이트된 관절 각도 (6,), 관절 한계 클램핑 적용
        """
        from robot_fk import fk_ee_numpy

        ee  = fk_ee_numpy(q)
        err = target_ee - ee                # (3,) Cartesian 오차

        q_t    = torch.tensor(q, dtype=torch.float32, device=self.device)
        err_t  = torch.tensor(err, dtype=torch.float32, device=self.device)
        J_pinv = self._jac_dls(q_t)
        dq     = (J_pinv @ err_t).cpu().numpy()                             # (6,)

        # 스텝 크기 제한
        norm = float(np.linalg.norm(dq))
        if norm > self.step_limit:
            dq = dq * (self.step_limit / norm)

        q_new = np.clip(q + dq, self.jl[:, 0], self.jl[:, 1])
        return q_new.astype(np.float64)

    def ik(
        self,
        q_init: np.ndarray,
        target_ee: np.ndarray,
        n_iters: int = 100,
        tol: float = 0.005,
    ) -> np.ndarray | None:
        """
        반복 Jacobian IK. 수렴 실패 또는 충돌 회피 불가 시 None 반환.

        장애물이 설정된 경우 각 스텝 후 충돌 검사를 수행한다.
        새 구성이 충돌하면 해당 스텝을 건너뛰고 이전 구성을 유지한다.

        Args:
            q_init:    초기 관절 각도 (6,)
            target_ee: 목표 EE 위치 (3,)
            n_iters:   최대 반복 횟수
            tol:       수렴 임계값 (m)
        Returns:
            q: 수렴된 관절 각도 (6,), 실패 시 None
        """
        from robot_fk import fk_ee_numpy
        q = np.array(q_init, dtype=np.float64)
        stall        = 0   # 연속 충돌로 진전 없는 횟수
        escape_count = 0   # 탈출 시도 횟수

        for _ in range(n_iters):
            ee  = fk_ee_numpy(q)
            err = float(np.linalg.norm(target_ee - ee))
            if err < tol:
                return q
            q_new = self.step(q, target_ee)
            if self._collides(q_new):
                stall += 1
                # 장애물에 막혔을 때 랜덤 탈출 시도 (최대 5회)
                if stall >= 10 and escape_count < 5:
                    for _ in range(20):  # 무충돌 탈출 방향 탐색
                        q_esc = np.clip(
                            q + np.random.randn(len(q)) * self.step_limit,
                            self.jl[:, 0], self.jl[:, 1],
                        )
                        if not self._collides(q_esc):
                            q = q_esc
                            stall = 0
                            escape_count += 1
                            break
                    else:
                        if stall > 30:
                            return None
                elif stall > 30:   # 탈출도 소진 → 실패
                    return None
                continue
            stall = 0
            q = q_new

        # 최종 오차 확인
        ee  = fk_ee_numpy(q)
        err = float(np.linalg.norm(target_ee - ee))
        return q if err < tol * 3 else None
