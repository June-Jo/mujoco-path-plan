"""
analytical_ik.py – Doosan M1013 해석적 역기구학 (Closed-form IK)

기구학 도출 요약
────────────────
각 body의 고정 변환(quaternion)을 풀어 보면:

  R_fixed_2 @ Rz(q2) @ R_fixed_3 @ Rz(q3) @ R_fixed_4 = Ry(q2+q3)

따라서 관절 1~4까지의 회전은:
  R_arm = Rz(q1) @ Ry(q2+q3)

손목 회전 (R_fixed_5 @ Rz(q5) @ R_fixed_6 = Ry(q5)):
  R_wrist = Rz(q4) @ Ry(q5) @ Rz(q6)   ← ZYZ 오일러

전체:
  R_total = R_arm @ R_wrist

손목 중심(WC) ↔ EE:
  EE = WC + 0.0615 * R_target[:,2]
  (link_6 y-offset 0.121 + EE z-offset -0.0595 합산 결과)

위치 IK (Pieper 분해):
  q1 = atan2(WC_y, WC_x) − arcsin(DS / r_xy)
  c3 = (P² + Z² − L1² − L2²) / (2 L1 L2),  q3 = atan2(±s3, c3)
  q2 = atan2(P, Z) − atan2(L2·s3, L1 + L2·c3)

방향 IK (ZYZ Euler 분해):
  M  = R_arm^T @ R_target
  q5 = arccos(M[2,2])
  q4 = atan2(M[1,2], M[0,2])
  q6 = atan2(M[2,1], −M[2,0])
"""

import numpy as np

# ── M1013 기구학 상수 ──────────────────────────────────────────
D1   = 0.1525   # 베이스 높이: 관절 1 z 오프셋 [m]
DS   = 0.0345   # 어깨 측면 오프셋: 관절 2 y 오프셋 [m]
L1   = 0.62     # 상완: 관절 2 → 관절 3 [m]
L2   = 0.559    # 하완: 관절 3 → 손목 중심 [m]
D_WC = 0.0615   # 손목 중심 → EE [m]
                # EE = WC + D_WC * R_target[:,2]


# ── 유틸리티 ──────────────────────────────────────────────────
def _rz(t: float) -> np.ndarray:
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0.0],
                     [s,  c, 0.0],
                     [0., 0., 1.0]])


def _ry(t: float) -> np.ndarray:
    c, s = np.cos(t), np.sin(t)
    return np.array([[ c, 0., s],
                     [ 0., 1., 0.],
                     [-s, 0., c]])


# ── 핵심 해석적 IK ────────────────────────────────────────────
def solve(
    target_pos: np.ndarray,   # (3,) EE 목표 위치
    target_R:   np.ndarray,   # (3,3) EE 목표 방향 행렬
    elbow_up:   bool = True,  # True: 팔꿈치 위 / False: 아래
    flip_base:  bool = False, # True: q1 두 번째 해 (로봇 반대 방향)
    flip_wrist: bool = False, # True: q5 음수 해 (손목 반전, q4/q6 π 보정)
) -> np.ndarray | None:
    """
    M1013 6-DOF 해석적 IK (단일 해).

    Args:
        target_pos: (3,) EE 목표 위치
        target_R:   (3,3) EE 목표 방향
        elbow_up:   팔꿈치 방향
        flip_base:  베이스 회전 두 번째 해 사용
    Returns:
        q: (6,) 관절 각도 [rad], 도달 불가 시 None
    """
    # ── 1. 손목 중심 계산 ─────────────────────────────────────
    WC = target_pos - D_WC * target_R[:, 2]

    # ── 2. q1 (베이스 회전) ───────────────────────────────────
    # 제약: WC_y·cos(q1) − WC_x·sin(q1) = DS
    r_xy = float(np.hypot(WC[0], WC[1]))
    if r_xy < DS + 1e-6:
        return None                        # WC가 수직 축에 너무 가까움

    phi   = float(np.arctan2(WC[1], WC[0]))
    delta = float(np.arcsin(np.clip(DS / r_xy, -1.0, 1.0)))
    q1    = phi - delta if not flip_base else phi - (np.pi - delta)

    # ── 3. 팔 평면 좌표 ───────────────────────────────────────
    P     = float(WC[0] * np.cos(q1) + WC[1] * np.sin(q1))  # 수평 도달 거리
    Z_arm = float(WC[2] - D1)                                 # 수직 도달 거리

    # ── 4. q3 (팔꿈치) ────────────────────────────────────────
    D2 = P ** 2 + Z_arm ** 2
    c3 = (D2 - L1 ** 2 - L2 ** 2) / (2.0 * L1 * L2)
    if abs(c3) > 1.0 + 1e-3:
        return None                        # 도달 범위 초과
    c3 = float(np.clip(c3, -1.0, 1.0))
    s3 = float(np.sqrt(max(0.0, 1.0 - c3 ** 2)))
    if not elbow_up:
        s3 = -s3
    q3 = float(np.arctan2(s3, c3))

    # ── 5. q2 (어깨) ─────────────────────────────────────────
    q2 = float(np.arctan2(P, Z_arm) - np.arctan2(L2 * s3, L1 + L2 * c3))

    # ── 6. 팔 회전 행렬 ───────────────────────────────────────
    R_arm = _rz(q1) @ _ry(q2 + q3)

    # ── 7. 손목 ZYZ 오일러 분해 ───────────────────────────────
    # M = R_arm^T @ R_target = Rz(q4) @ Ry(q5) @ Rz(q6)
    M = R_arm.T @ target_R

    q5 = float(np.arccos(np.clip(M[2, 2], -1.0, 1.0)))
    if flip_wrist:
        q5 = -q5
    if abs(np.sin(q5)) < 1e-6:
        # 손목 특이점 (q5 ≈ 0 or π): q4±q6 만 결정 가능 → q4=0 가정
        q4 = 0.0
        q6 = float(np.arctan2(-M[0, 1], M[0, 0]))
    else:
        q4 = float(np.arctan2(M[1, 2], M[0, 2]))
        q6 = float(np.arctan2(M[2, 1], -M[2, 0]))
        if flip_wrist:
            q4 += np.pi
            q6 += np.pi

    return np.array([q1, q2, q3, q4, q5, q6])


# ── 래퍼 클래스 ───────────────────────────────────────────────
class AnalyticalIK:
    """
    Doosan M1013 해석적 IK 클래스.

    ik():  위치만 지정 → 현재 EE 방향 유지
    """

    def __init__(self, joint_limits: np.ndarray):
        self.jl = np.array(joint_limits, dtype=np.float64)

    def _in_limits(self, q: np.ndarray) -> bool:
        return bool(np.all(q >= self.jl[:, 0]) and np.all(q <= self.jl[:, 1]))

    def _best_candidate(
        self,
        target_pos: np.ndarray,
        target_R:   np.ndarray,
        q_ref:      np.ndarray,
    ) -> np.ndarray | None:
        """
        8가지 해(2 flip_base × 2 elbow × 2 flip_wrist) 중 관절 한계 내에서
        q_ref에 가장 가까운 해를 반환.
        """
        best_q, best_dist = None, float('inf')
        for flip_base in (False, True):
            for elbow_up in (True, False):
                for flip_wrist in (False, True):
                    q = solve(target_pos, target_R,
                              elbow_up=elbow_up, flip_base=flip_base,
                              flip_wrist=flip_wrist)
                    if q is None:
                        continue
                    if not self._in_limits(q):
                        continue
                    dist = float(np.linalg.norm(q - q_ref))
                    if dist < best_dist:
                        best_q, best_dist = q, dist
        return best_q

    def ik(
        self,
        q_init:    np.ndarray,
        target_ee: np.ndarray,
        tol:       float = 0.005,
        **kwargs,                # n_iters 등 기존 인터페이스 호환
    ) -> np.ndarray | None:
        """
        위치 IK: 현재 EE 방향을 유지하면서 target_ee 위치로 이동.

        Args:
            q_init:    현재 관절 각도 (6,) — 방향 참조 및 해 선택 기준
            target_ee: 목표 EE 위치 (3,)
            tol:       위치 허용 오차 [m]
        Returns:
            q: (6,) 관절 각도, 실패 시 None
        """
        from robot_fk import fk_ee_numpy, fk_ee_pose_numpy
        _, R_cur = fk_ee_pose_numpy(q_init)
        q = self._best_candidate(target_ee, R_cur, q_init)
        if q is None:
            return None
        if float(np.linalg.norm(fk_ee_numpy(q) - target_ee)) > tol * 3:
            return None
        return q
