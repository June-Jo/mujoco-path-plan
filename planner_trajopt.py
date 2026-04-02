"""
planner_trajopt.py - PyTorch autograd 기반 궤적 최적화 (TrajOpt)

기능:
  - ik_numerical: 수치적 역기구학 (Adam 옵티마이저, 다중 재시작)
  - TrajOpt: 경유점 소프트 제약 조건을 이용한 궤적 최적화
"""

import numpy as np
import torch
import torch.nn.functional as F

from robot_fk import (fk_ee_batch, fk_ee_numpy, fk_ee_pose_batch,
                       fk_ee_pose_numpy, jacobian_batch_numerical, jacobian_full_numpy)


# ============================================================
# 수치적 역기구학
# ============================================================

def ik_numerical(
    target_pos: np.ndarray,
    joint_limits: np.ndarray,
    device: str,
    q_init: np.ndarray = None,
    n_iters: int = 400,
    lr: float = 0.05,
) -> np.ndarray:
    """
    수치적 역기구학 (IK): Adam 옵티마이저로 EE 위치 오차 최소화.

    비용 함수:
        L = ||FK(q) - target||^2 + joint_limit_penalty

    Args:
        target_pos:   목표 EE 위치 (3,)
        joint_limits: (6, 2) 관절 한계 [rad]
        device:       'cuda' 또는 'cpu'
        q_init:       초기 구성 (6,). None이면 랜덤 초기화
        n_iters:      최적화 반복 횟수
        lr:           Adam 학습률
    Returns:
        q_best: 최적 관절 구성 (6,), numpy
    """
    target_pos = np.array(target_pos, dtype=np.float32)
    joint_limits = np.array(joint_limits, dtype=np.float32)

    target_t = torch.tensor(target_pos, dtype=torch.float32, device=device)
    q_min = torch.tensor(joint_limits[:, 0], dtype=torch.float32, device=device)
    q_max = torch.tensor(joint_limits[:, 1], dtype=torch.float32, device=device)

    best_q    = None
    best_err  = float('inf')

    # 3번 재시작 (다양한 초기값으로 수렴 실패 방지)
    n_restarts = 3
    for restart in range(n_restarts):
        # 초기 구성 설정
        if restart == 0 and q_init is not None:
            q_np = np.array(q_init, dtype=np.float32)
        else:
            # 관절 한계 내 랜덤 초기화
            lo = joint_limits[:, 0]
            hi = joint_limits[:, 1]
            q_np = lo + np.random.rand(6).astype(np.float32) * (hi - lo)

        q = torch.tensor(q_np, dtype=torch.float32, device=device,
                         requires_grad=True)
        optimizer = torch.optim.Adam([q], lr=lr)

        for _ in range(n_iters):
            optimizer.zero_grad()

            # FK: q를 (1, 6) 배치로 처리
            ee_pos = fk_ee_batch(q.unsqueeze(0), device)[0]  # (3,)

            # EE 위치 오차
            err = ((ee_pos - target_t) ** 2).sum()

            # 관절 한계 소프트 페널티
            margin = 0.05
            penalty = (
                F.relu(q_min + margin - q) +
                F.relu(q - q_max + margin)
            ).sum() * 10.0

            loss = err + penalty
            loss.backward()
            optimizer.step()

            # 관절 한계 클램핑
            with torch.no_grad():
                q.data.clamp_(q_min, q_max)

        # 최종 EE 오차 계산
        with torch.no_grad():
            ee_final = fk_ee_batch(q.unsqueeze(0), device)[0]
            final_err = float(((ee_final - target_t) ** 2).sum().sqrt())

        if final_err < best_err:
            best_err = final_err
            best_q = q.detach().cpu().numpy().copy()

    return best_q


def ik_sequential(
    ee_traj: np.ndarray,
    joint_limits: np.ndarray,
    device: str,
    q_start: np.ndarray,
    q_goal: np.ndarray = None,
    n_iters: int = 300,
    lr: float = 0.01,
    w_cont: float = 10.0,
    obstacles: list = None,
    goal_R: np.ndarray = None,   # (3, 3) 목표 지점 회전 행렬
    w_orient: float = 5.0,       # 방향 비용 가중치
) -> np.ndarray:
    """
    연속 배치 IK: N개 EE 포인트를 GPU에서 한 번에 최적화.

    비용 = EE 추적 오차 + w_cont * 관절 연속성
    → 인접 포인트가 같은 IK 솔루션 브랜치에 수렴 → 관절 궤적 연속성 보장.
    배치 처리이므로 순차 IK 대비 N배 빠름.

    Args:
        ee_traj:      (N, 3) EE 위치 배열
        joint_limits: (6, 2)
        device:       'cuda' or 'cpu'
        q_start:      시작 관절 구성 (6,) — 첫 포인트 고정
        q_goal:       끝 관절 구성 (6,) — 마지막 포인트 고정. None이면 미고정
        n_iters:      Adam 반복 수
        lr:           Adam 학습률
        w_cont:       관절 연속성 가중치
    Returns:
        traj_q: (N, 6) numpy float64
    """
    N = len(ee_traj)
    q_min_t = torch.tensor(joint_limits[:, 0], dtype=torch.float32, device=device)
    q_max_t = torch.tensor(joint_limits[:, 1], dtype=torch.float32, device=device)
    targets = torch.tensor(np.array(ee_traj, dtype=np.float32), device=device)  # (N, 3)

    q_start_t = torch.tensor(np.array(q_start, dtype=np.float32), device=device)
    q_goal_t  = (torch.tensor(np.array(q_goal, dtype=np.float32), device=device)
                 if q_goal is not None else None)

    # 초기값: q_start → q_goal 선형 보간
    q_goal_np = np.array(q_goal, dtype=np.float32) if q_goal is not None else np.array(q_start, dtype=np.float32)
    q_init = np.linspace(np.array(q_start, dtype=np.float32), q_goal_np, N)  # (N, 6)

    # 최적화 변수: 내부 포인트 (시작/끝 고정)
    q_mid = torch.tensor(q_init[1:-1], device=device, requires_grad=True)  # (N-2, 6)
    optimizer = torch.optim.Adam([q_mid], lr=lr)

    # 목표 방향 텐서 (없으면 None)
    goal_R_t = (torch.tensor(np.array(goal_R, dtype=np.float32), device=device)
                if goal_R is not None else None)

    for _ in range(n_iters):
        optimizer.zero_grad()

        # 전체 궤적 조립 (시작/끝 고정)
        end_pt = q_goal_t.unsqueeze(0) if q_goal_t is not None else q_mid[-1:].detach().unsqueeze(0)
        q_full = torch.cat([
            q_start_t.unsqueeze(0),
            q_mid,
            end_pt,
        ], dim=0)  # (N, 6)

        # EE 추적 오차 (+ 방향 비용이 필요하면 pose_batch 사용)
        if goal_R_t is not None:
            ee_pred, R_pred = fk_ee_pose_batch(q_full, device)   # (N,3), (N,3,3)
            loss_orient = ((R_pred[-1] - goal_R_t) ** 2).sum() * w_orient
        else:
            ee_pred = fk_ee_batch(q_full, device)                 # (N, 3)
            loss_orient = torch.tensor(0.0, device=device)
        loss_ee = ((ee_pred - targets) ** 2).sum()

        # 관절 연속성 페널티
        loss_cont = ((q_full[1:] - q_full[:-1]) ** 2).sum() * w_cont

        # 장애물 회피
        loss_obs = torch.tensor(0.0, device=device)
        if obstacles:
            for obs in obstacles:
                obs_c = torch.tensor(
                    np.array(obs['center'], dtype=np.float32), device=device)
                margin = float(obs['radius']) + 0.10
                dist = torch.norm(ee_pred - obs_c.unsqueeze(0), dim=1)  # (N,)
                loss_obs += F.relu(margin - dist).pow(2).sum() * 300.0

        loss = loss_ee + loss_cont + loss_obs + loss_orient
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            q_mid.data.clamp_(q_min_t, q_max_t)

    # 최종 궤적
    with torch.no_grad():
        end_pt = q_goal_t.unsqueeze(0) if q_goal_t is not None else q_mid[-1:].unsqueeze(0)
        q_full = torch.cat([
            q_start_t.unsqueeze(0),
            q_mid,
            end_pt,
        ], dim=0)
    return q_full.cpu().numpy().astype(np.float64)


def ik_chain_newton(
    ee_traj: np.ndarray,
    joint_limits: np.ndarray,
    device: str,
    q_start: np.ndarray,
    q_goal: np.ndarray = None,
    n_iters: int = 15,
    step_size: float = 0.5,
    lam: float = 1e-2,
    w_cont: float = 0.2,
    goal_R: np.ndarray = None,
    n_orient_steps: int = 40,
    waypoint_constraints: list = None,  # [(frac, R_3x3), ...] 경유점 방향 제약
) -> np.ndarray:
    """
    배치 Newton-Raphson IK 체인.

    ik_sequential(Adam) 대비 ~10-20배 빠름 (~20-50ms vs 1-2s).

    Args:
        ee_traj:        (N, 3) 목표 EE 위치 배열
        joint_limits:   (6, 2)
        device:         'cuda' or 'cpu'
        q_start:        시작 관절 구성 (6,) — 첫 포인트 고정
        q_goal:         끝 관절 구성 힌트 (6,). goal_R 없을 때는 고정.
        n_iters:        Newton-Raphson 반복 횟수
        step_size:      NR 스텝 크기 (0 < α ≤ 1)
        lam:            댐핑 계수 (J @ J^T + λI)
        w_cont:         Laplacian 연속성 가중치
        goal_R:         (3,3) 목표 회전 행렬. 주어지면 마지막 포인트에
                        Null-space 투영으로 방향 보정 적용.
                        주어지면 q_goal을 초기값 힌트로만 사용 (고정 안 함).
        n_orient_steps: 방향 보정 반복 횟수
    Returns:
        traj_q: (N, 6) float64 numpy
    """
    N = len(ee_traj)
    jl = np.array(joint_limits, dtype=np.float32)
    q_min_t = torch.tensor(jl[:, 0], dtype=torch.float32, device=device)
    q_max_t = torch.tensor(jl[:, 1], dtype=torch.float32, device=device)
    targets = torch.tensor(np.array(ee_traj, dtype=np.float32), device=device)  # (N, 3)

    q_start_np = np.array(q_start, dtype=np.float32)
    q_goal_np  = np.array(q_goal,  dtype=np.float32) if q_goal is not None else q_start_np

    # goal_R 없으면 마지막 포인트를 q_goal로 고정
    pin_last = (goal_R is None and q_goal is not None)

    q_start_t = torch.tensor(q_start_np, dtype=torch.float32, device=device)
    q_goal_t  = torch.tensor(q_goal_np,  dtype=torch.float32, device=device)
    eye3 = torch.eye(3, dtype=torch.float32, device=device).unsqueeze(0)  # (1, 3, 3)

    # ── 초기화: 순차 warm-start IK (branch 일관성 확보) ──────────────
    # 선형 보간 초기화는 인접 포인트가 서로 다른 IK branch로 수렴할 수 있음.
    # 앞 포인트의 해를 다음 포인트의 초기값으로 사용해 branch 전파를 방지.
    n_seq_iters = 8
    q_seq = np.zeros((N, 6), dtype=np.float32)
    q_seq[0] = q_start_np
    eye3_single = torch.eye(3, dtype=torch.float32, device=device)

    with torch.no_grad():
        for i in range(1, N):
            q_i = torch.tensor(q_seq[i - 1], dtype=torch.float32, device=device)
            target_i = targets[i]
            for _ in range(n_seq_iters):
                J_i, ee_i = jacobian_batch_numerical(
                    q_i.unsqueeze(0), device, return_ee=True)   # (1,3,6), (1,3)
                err_i  = target_i - ee_i[0]                     # (3,)
                JJT_i  = J_i[0] @ J_i[0].T + lam * eye3_single # (3,3)
                J_pinv_i = J_i[0].T @ torch.linalg.inv(JJT_i)  # (6,3)
                dq_i   = J_pinv_i @ err_i                       # (6,)
                q_i    = (q_i + step_size * dq_i).clamp(q_min_t, q_max_t)
            q_seq[i] = q_i.cpu().numpy()

    q_batch = torch.tensor(q_seq, dtype=torch.float32, device=device)  # (N, 6)

    # ── Newton-Raphson 위치 반복 ──────────────────────────────────────
    for _ in range(n_iters):
        with torch.no_grad():
            J, ee_pred = jacobian_batch_numerical(              # (N,3,6), (N,3)
                q_batch, device, return_ee=True)
            err = targets - ee_pred                            # (N, 3)
            JJT  = torch.bmm(J, J.transpose(1, 2)) + lam * eye3 # (N, 3, 3)
            JJT_inv  = torch.linalg.inv(JJT)                    # (N, 3, 3)
            J_pinv   = torch.bmm(J.transpose(1, 2), JJT_inv)    # (N, 6, 3)
            dq       = torch.bmm(J_pinv, err.unsqueeze(-1)).squeeze(-1)  # (N, 6)

            # Laplacian 연속성 (내부 포인트만)
            if N > 2 and w_cont > 0:
                lap = q_batch[:-2] + q_batch[2:] - 2.0 * q_batch[1:-1]  # (N-2, 6)
                dq[1:-1] = dq[1:-1] + w_cont * lap

            q_batch = (q_batch + step_size * dq).clamp(q_min_t, q_max_t)

            # 끝점 고정
            q_batch[0] = q_start_t
            if pin_last:
                q_batch[-1] = q_goal_t

    jl64 = jl.astype(np.float64)

    def _null_space_orient_correct(q_np, target_R, steps):
        """EE 위치를 유지하면서 Null-space 투영으로 방향 보정."""
        q = q_np.copy()
        for _ in range(steps):
            _, R_cur = fk_ee_pose_numpy(q)
            R_err  = target_R @ R_cur.T
            skew   = (R_err - R_err.T) / 2.0
            omega  = np.array([skew[2, 1], skew[0, 2], skew[1, 0]])
            if np.linalg.norm(omega) < 5e-4:
                break
            J_full    = jacobian_full_numpy(q)
            J_pos     = J_full[:3, :]
            J_orient  = J_full[3:, :]
            JpT       = J_pos.T
            J_pos_pinv = JpT @ np.linalg.inv(J_pos @ JpT + 1e-4 * np.eye(3))
            N_pos     = np.eye(6) - J_pos_pinv @ J_pos
            JoT       = J_orient.T
            J_or_pinv = JoT @ np.linalg.inv(J_orient @ JoT + 1e-4 * np.eye(3))
            dq_orient = N_pos @ J_or_pinv @ omega
            q = np.clip(q + 0.5 * dq_orient, jl64[:, 0], jl64[:, 1])
        return q

    # ── 경유점 방향 보정 (Null-space 투영) ────────────────────────────
    if waypoint_constraints:
        for frac, wp_R in sorted(waypoint_constraints, key=lambda x: x[0]):
            idx   = int(np.clip(round(frac * (N - 1)), 0, N - 1))
            q_wp  = q_batch[idx].cpu().numpy().astype(np.float64)
            q_wp  = _null_space_orient_correct(q_wp, wp_R, n_orient_steps)
            q_batch[idx] = torch.tensor(q_wp.astype(np.float32), device=device)

    # ── 마지막 포인트 방향 보정 (Null-space 투영) ─────────────────────
    if goal_R is not None:
        q_last = q_batch[-1].cpu().numpy().astype(np.float64)
        q_last = _null_space_orient_correct(q_last, goal_R, n_orient_steps)
        q_batch[-1] = torch.tensor(q_last.astype(np.float32), device=device)

    return q_batch.cpu().numpy().astype(np.float64)


def ik_numerical_batch(
    target_pos_list: list,
    joint_limits: np.ndarray,
    device: str,
    q_inits: list = None,
    n_iters: int = 400,
    lr: float = 0.05,
    n_restarts: int = 3,
) -> list:
    """
    여러 목표에 대한 병렬 배치 IK.
    모든 목표 × 재시작을 GPU에서 동시에 최적화.

    Args:
        target_pos_list: 목표 EE 위치 리스트, 각 원소 (3,)
        joint_limits:    (6, 2) 관절 한계
        device:          'cuda' 또는 'cpu'
        q_inits:         초기 구성 힌트 리스트 (None이면 랜덤)
        n_iters:         최적화 반복 횟수
        lr:              Adam 학습률
        n_restarts:      재시작 횟수 (per target, 병렬)
    Returns:
        q_results: list of (6,) numpy arrays, len = len(target_pos_list)
    """
    n_targets  = len(target_pos_list)
    total_batch = n_targets * n_restarts

    targets_np = np.array(target_pos_list, dtype=np.float32)          # (n_targets, 3)
    targets_t  = torch.tensor(targets_np, dtype=torch.float32, device=device)
    targets_rep = targets_t.repeat_interleave(n_restarts, dim=0)       # (total_batch, 3)

    jl = np.array(joint_limits, dtype=np.float32)
    q_min = torch.tensor(jl[:, 0], dtype=torch.float32, device=device)
    q_max = torch.tensor(jl[:, 1], dtype=torch.float32, device=device)

    # 초기 관절 구성 설정
    q_init_np = np.empty((total_batch, 6), dtype=np.float32)
    for i in range(n_targets):
        for r in range(n_restarts):
            idx = i * n_restarts + r
            if r == 0 and q_inits is not None and q_inits[i] is not None:
                q_init_np[idx] = np.array(q_inits[i], dtype=np.float32)
            else:
                q_init_np[idx] = (jl[:, 0] + np.random.rand(6).astype(np.float32)
                                  * (jl[:, 1] - jl[:, 0]))

    q = torch.tensor(q_init_np, dtype=torch.float32, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([q], lr=lr)

    for _ in range(n_iters):
        optimizer.zero_grad()
        ee = fk_ee_batch(q, device)                           # (total_batch, 3)
        err = ((ee - targets_rep) ** 2).sum(dim=1)            # (total_batch,)
        margin = 0.05
        penalty = (
            F.relu(q_min + margin - q) + F.relu(q - q_max + margin)
        ).sum(dim=1) * 10.0
        loss = (err + penalty).sum()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            q.data.clamp_(q_min, q_max)

    # 각 타겟에서 최적 재시작 선택
    with torch.no_grad():
        ee_final = fk_ee_batch(q, device)
        errs = ((ee_final - targets_rep) ** 2).sum(dim=1).sqrt()  # (total_batch,)

    q_results = []
    for i in range(n_targets):
        best_err, best_q = float('inf'), None
        for r in range(n_restarts):
            idx = i * n_restarts + r
            e = float(errs[idx].item())
            if e < best_err:
                best_err = e
                best_q = q[idx].detach().cpu().numpy().copy()
        q_results.append(best_q)

    return q_results


# ============================================================
# 궤적 최적화
# ============================================================

class TrajOpt:
    """
    PyTorch autograd 기반 궤적 최적화.

    고정된 시작/끝 구성과 경유점 소프트 제약 조건으로
    부드러운 관절 공간 궤적을 생성한다.

    비용 함수:
        L = w_smooth    * velocity_smoothness
          + w_accel     * acceleration_smoothness
          + w_waypoint  * waypoint_constraint
          + w_limit     * joint_limit_penalty
          + w_obstacle  * obstacle_avoidance   (EE 기반 소프트 페널티)
    """

    def __init__(
        self,
        joint_limits: np.ndarray,
        n_points: int = 60,
        n_iters: int = 300,
        lr: float = 0.01,
        w_smooth: float = 1.0,
        w_accel: float = 0.5,
        w_waypoint: float = 200.0,
        w_limit: float = 50.0,
        w_reg: float = 10.0,
        w_ee_smooth: float = 5.0,
        w_obstacle: float = 500.0,
        device: str = 'cuda',
        constraint_mode: str = 'soft',
    ):
        """
        Args:
            joint_limits:     (6, 2) 관절 한계 [rad]
            n_points:         궤적의 총 포인트 수 (시작+중간+끝)
            n_iters:          최적화 반복 횟수
            lr:               Adam 학습률
            w_smooth:         속도 부드러움 가중치
            w_accel:          가속도 부드러움 가중치
            w_waypoint:       경유점 위치 제약 가중치 (소프트 전용)
            w_limit:          관절 한계 페널티 가중치
            w_reg:            초기 경로 정규화 가중치 (이탈 방지)
            w_ee_smooth:      EE Cartesian 속도 부드러움 가중치 (joint smooth만으론 Cartesian이 튀는 현상 방지)
            w_obstacle:       장애물 회피 페널티 가중치 (EE 기반 소프트 제약)
            device:           'cuda' 또는 'cpu'
            constraint_mode:  'soft' — 비용 함수에 경유점 항 추가
                              'hard' — 경유점 인덱스를 IK 구성으로 고정 (매 스텝 핀)
        """
        self.joint_limits    = np.array(joint_limits, dtype=np.float32)
        self.n_points        = n_points
        self.n_iters         = n_iters
        self.lr              = lr
        self.w_smooth        = w_smooth
        self.w_accel         = w_accel
        self.w_waypoint      = w_waypoint
        self.w_limit         = w_limit
        self.w_reg           = w_reg
        self.w_ee_smooth     = w_ee_smooth
        self.w_obstacle      = w_obstacle
        self.device          = device
        self.constraint_mode = constraint_mode  # 'soft' | 'hard'

    def optimize(
        self,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        waypoints_pos: list,
        waypoint_fracs: list,
        initial_path: np.ndarray = None,
        waypoint_configs: list = None,
        obstacles: list = None,
        status_cb=None,
    ) -> np.ndarray:
        """
        궤적 최적화 실행.

        Args:
            q_start:          고정 시작 구성 (6,)
            q_goal:           고정 끝 구성 (6,)
            waypoints_pos:    EE 목표 위치 리스트, 각 원소 (3,) — 소프트 전용
            waypoint_fracs:   각 경유점의 궤적 내 위치 (0, 1) 리스트
            initial_path:     초기 경로 (M, 6). None이면 선형 보간
            waypoint_configs: IK 풀린 관절 구성 리스트 — 하드 제약 전용
            status_cb:        진행 콜백 (str) → None
        Returns:
            traj: (n_points, 6) 최적화된 궤적
        """
        device = self.device
        n = self.n_points

        q_start_t = torch.tensor(q_start, dtype=torch.float32, device=device)
        q_goal_t  = torch.tensor(q_goal,  dtype=torch.float32, device=device)
        q_min = torch.tensor(self.joint_limits[:, 0], dtype=torch.float32, device=device)
        q_max = torch.tensor(self.joint_limits[:, 1], dtype=torch.float32, device=device)

        # ── 초기 중간 구성 설정 ───────────────────────────────────
        if initial_path is not None and len(initial_path) >= 2:
            # 입력 경로를 n-2개 점으로 재샘플링 (시작/끝 제외)
            init_np = np.array(initial_path, dtype=np.float32)
            # 호 길이 기반 보간
            diffs = np.diff(init_np, axis=0)
            seg_lens = np.linalg.norm(diffs, axis=1)
            cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
            total = cum[-1]
            if total < 1e-12:
                targets = np.linspace(0.0, 1.0, n - 2)
                init_mid = np.tile(init_np[0], (n - 2, 1))
            else:
                targets = np.linspace(0.0, total, n)[1:-1]  # n-2개 내부 점
                init_mid = np.zeros((n - 2, 6), dtype=np.float32)
                for i, tl in enumerate(targets):
                    idx = np.searchsorted(cum, tl, side='right') - 1
                    idx = np.clip(idx, 0, len(init_np) - 2)
                    seg_s = cum[idx]
                    seg_e = cum[idx + 1]
                    seg_l = seg_e - seg_s
                    t = 0.0 if seg_l < 1e-12 else np.clip((tl - seg_s) / seg_l, 0, 1)
                    init_mid[i] = (1.0 - t) * init_np[idx] + t * init_np[idx + 1]
        else:
            # 선형 보간으로 초기화
            init_mid = np.linspace(q_start, q_goal, n, dtype=np.float32)[1:-1]

        # 최적화 변수: 중간 n-2개 점 (시작/끝은 고정)
        q_mid = torch.tensor(init_mid, dtype=torch.float32,
                             device=device, requires_grad=True)

        # 정규화 기준점 (초기 경로에서 이탈 방지)
        q_init_mid_t = torch.tensor(init_mid, dtype=torch.float32, device=device)

        optimizer = torch.optim.Adam([q_mid], lr=self.lr)

        # 경유점 텐서 변환 (소프트 전용)
        wp_positions = [
            torch.tensor(np.array(wp, dtype=np.float32), dtype=torch.float32, device=device)
            for wp in waypoints_pos
        ]

        # 하드 제약용 경유점 구성 텐서
        hard_mode = (self.constraint_mode == 'hard'
                     and waypoint_configs is not None
                     and len(waypoint_configs) == len(waypoint_fracs))
        wp_configs_t = []
        if hard_mode:
            for qwp in waypoint_configs:
                wp_configs_t.append(
                    torch.tensor(np.array(qwp, dtype=np.float32),
                                 dtype=torch.float32, device=device)
                )

        # 경유점 궤적 인덱스 (소프트/하드 공통)
        wp_indices = [int(np.clip(frac * (n - 1), 1, n - 2))
                      for frac in waypoint_fracs] if waypoint_fracs else []

        # 장애물 텐서 준비
        obs_list = []
        if obstacles:
            for o in obstacles:
                obs_list.append({
                    'center': torch.tensor(
                        np.array(o['center'], dtype=np.float32),
                        dtype=torch.float32, device=device),
                    'radius': float(o['radius']),
                })

        best_loss = float('inf')
        best_mid  = init_mid.copy()

        # ── 최적화 루프 ───────────────────────────────────────────
        for it in range(self.n_iters):
            optimizer.zero_grad()

            # 전체 궤적 조립: (n, 6)
            q_traj = torch.cat([
                q_start_t.unsqueeze(0),   # (1, 6)
                q_mid,                     # (n-2, 6)
                q_goal_t.unsqueeze(0),    # (1, 6)
            ], dim=0)  # (n, 6)

            # ── 1. 속도 부드러움 ──────────────────────────────────
            vel = q_traj[1:] - q_traj[:-1]              # (n-1, 6)
            cost_smooth = (vel ** 2).mean() * self.w_smooth

            # ── 2. 가속도 부드러움 ────────────────────────────────
            accel = q_traj[2:] - 2 * q_traj[1:-1] + q_traj[:-2]  # (n-2, 6)
            cost_accel = (accel ** 2).mean() * self.w_accel

            # ── 3. 경유점 제약 ────────────────────────────────────
            cost_wp = torch.tensor(0.0, device=device)
            if not hard_mode and wp_positions and wp_indices:
                # 소프트: EE 위치 오차 비용
                q_at_wps  = q_traj[wp_indices]               # (W, 6)
                ee_at_wps = fk_ee_batch(q_at_wps, device)    # (W, 3)
                wp_targets = torch.stack(wp_positions)        # (W, 3)
                cost_wp   = self.w_waypoint * ((ee_at_wps - wp_targets) ** 2).sum()

            # ── 4. 관절 한계 페널티 ───────────────────────────────
            margin = 0.05
            lower_viol = F.relu(q_min + margin - q_traj)   # (n, 6)
            upper_viol = F.relu(q_traj - q_max + margin)   # (n, 6)
            cost_limit = (lower_viol + upper_viol).sum() * self.w_limit

            # ── 5. 초기 경로 정규화 (이탈 방지) ──────────────────────
            cost_reg = self.w_reg * ((q_mid - q_init_mid_t) ** 2).mean()

            # ── 6. Cartesian EE 부드러움 (FK 비선형성으로 인한 튐 방지) ──
            ee_traj = fk_ee_batch(q_traj, device)             # (n, 3)
            ee_vel_c = ee_traj[1:] - ee_traj[:-1]            # (n-1, 3)
            cost_ee_smooth = self.w_ee_smooth * (ee_vel_c ** 2).mean()

            # ── 7. 장애물 회피 (EE 기반 소프트 페널티) ───────────────
            cost_obs = torch.tensor(0.0, device=device)
            if obs_list:
                # ee_traj는 위에서 이미 계산됨 (n, 3)
                for obs in obs_list:
                    dist = torch.norm(ee_traj - obs['center'].unsqueeze(0), dim=1)  # (n,)
                    penalty = F.relu(obs['radius'] + 0.10 - dist) ** 2
                    cost_obs = cost_obs + penalty.sum() * self.w_obstacle

            # ── 총 비용 ───────────────────────────────────────────
            total_cost = cost_smooth + cost_accel + cost_wp + cost_limit + cost_reg + cost_ee_smooth + cost_obs

            total_cost.backward()
            optimizer.step()

            # 관절 한계 클램핑 (requires_grad 유지)
            with torch.no_grad():
                q_mid.data.clamp_(q_min, q_max)

                # 하드 제약: 경유점 인덱스를 IK 구성으로 고정
                if hard_mode:
                    for k, (abs_idx, qwp_t) in enumerate(zip(wp_indices, wp_configs_t)):
                        mid_idx = abs_idx - 1   # q_mid는 q_traj[1:-1]에 대응
                        if 0 <= mid_idx < q_mid.shape[0]:
                            q_mid.data[mid_idx] = qwp_t

            # 최적 결과 추적
            loss_val = float(total_cost.item())
            if loss_val < best_loss:
                best_loss = loss_val
                best_mid  = q_mid.detach().cpu().numpy().copy()

            # 진행 상황 보고
            if status_cb and (it + 1) % 50 == 0:
                mode_str = "하드" if hard_mode else "소프트"
                status_cb(f"TrajOpt [{it+1}/{self.n_iters}] 손실: {loss_val:.4f} "
                          f"({mode_str}, jnt:{float(cost_smooth):.3f}, "
                          f"EE:{float(cost_ee_smooth):.3f}, wp:{float(cost_wp):.3f})")

        # 최적 궤적 조립
        traj = np.concatenate([
            q_start[np.newaxis, :].astype(np.float32),
            best_mid,
            q_goal[np.newaxis, :].astype(np.float32),
        ], axis=0)  # (n, 6)

        return traj.astype(np.float64)

    def optimize_cartesian(
        self,
        p_start: np.ndarray,
        p_goal: np.ndarray,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        waypoints_pos: list,
        waypoint_fracs: list,
        initial_cart_path: np.ndarray = None,
        obstacles: list = None,
        status_cb=None,
    ) -> tuple:
        """
        Cartesian 공간에서 EE 경로를 최적화한 뒤 배치 IK로 관절 궤적을 생성.

        최적화 변수: p_mid (n-2, 3) EE 위치
        비용: Cartesian 속도 부드러움 + Cartesian 가속도 부드러움 + 경유점 제약 + 정규화

        최적화 완료 후 n개 EE 위치에 대해 배치 IK를 실행하여 관절 궤적 반환.

        Args:
            p_start:          시작 EE 위치 (3,)
            p_goal:           목표 EE 위치 (3,)
            q_start:          시작 관절 구성 (6,) — IK warm-start용
            q_goal:           목표 관절 구성 (6,) — IK warm-start용
            waypoints_pos:    EE 경유점 위치 리스트
            waypoint_fracs:   경유점 궤적 내 위치 (0~1)
            initial_cart_path: 초기 Cartesian 경로 (M, 3). None이면 선형 보간
            status_cb:        진행 콜백

        Returns:
            (traj_q, traj_ee): joint 궤적 (n, 6), EE 궤적 (n, 3)
        """
        device = self.device
        n = self.n_points

        p_start_np = np.array(p_start, dtype=np.float32)
        p_goal_np  = np.array(p_goal,  dtype=np.float32)

        p_start_t = torch.tensor(p_start_np, dtype=torch.float32, device=device)
        p_goal_t  = torch.tensor(p_goal_np,  dtype=torch.float32, device=device)

        # ── 초기 중간 EE 위치 설정 ────────────────────────────────
        if initial_cart_path is not None and len(initial_cart_path) >= 2:
            init_np = np.array(initial_cart_path, dtype=np.float32)
            diffs = np.diff(init_np, axis=0)
            seg_lens = np.linalg.norm(diffs, axis=1)
            cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
            total = cum[-1]
            if total < 1e-12:
                init_mid = np.tile(init_np[0], (n - 2, 1))
            else:
                targets = np.linspace(0.0, total, n)[1:-1]
                init_mid = np.zeros((n - 2, 3), dtype=np.float32)
                for i, tl in enumerate(targets):
                    idx = np.clip(np.searchsorted(cum, tl, 'right') - 1, 0, len(init_np) - 2)
                    sl = cum[idx + 1] - cum[idx]
                    t_ = 0.0 if sl < 1e-12 else float(np.clip((tl - cum[idx]) / sl, 0, 1))
                    init_mid[i] = (1 - t_) * init_np[idx] + t_ * init_np[idx + 1]
        else:
            init_mid = np.linspace(p_start_np, p_goal_np, n, dtype=np.float32)[1:-1]

        # 경유점과 가장 가까운 init_mid 점을 WP 위치로 스냅 (reg 앵커 강화)
        for wp_snap in waypoints_pos:
            wp_arr = np.array(wp_snap, dtype=np.float32)
            d_snap = np.linalg.norm(init_mid - wp_arr, axis=1)
            ci = int(np.argmin(d_snap))
            if d_snap[ci] < 0.15:
                init_mid[ci] = wp_arr

        p_mid = torch.tensor(init_mid, dtype=torch.float32, device=device, requires_grad=True)
        p_init_mid_t = torch.tensor(init_mid, dtype=torch.float32, device=device)

        # 경유점 텐서 (고정 인덱스 대신 전역 최소 거리 비용 사용)
        wp_targets_t = [
            torch.tensor(np.array(wp, dtype=np.float32), dtype=torch.float32, device=device)
            for wp in waypoints_pos
        ]

        # 장애물 텐서 준비
        obs_list = []
        if obstacles:
            for o in obstacles:
                obs_list.append({
                    'center': torch.tensor(
                        np.array(o['center'], dtype=np.float32),
                        dtype=torch.float32, device=device),
                    'radius': float(o['radius']),
                })

        optimizer = torch.optim.Adam([p_mid], lr=self.lr)
        best_loss = float('inf')
        best_mid  = init_mid.copy()

        for it in range(self.n_iters):
            optimizer.zero_grad()

            p_traj = torch.cat([
                p_start_t.unsqueeze(0),
                p_mid,
                p_goal_t.unsqueeze(0),
            ], dim=0)  # (n, 3)

            # Cartesian 속도 부드러움
            vel   = p_traj[1:] - p_traj[:-1]          # (n-1, 3)
            cost_smooth = (vel ** 2).mean() * self.w_smooth

            # Cartesian 가속도 부드러움
            accel = p_traj[2:] - 2 * p_traj[1:-1] + p_traj[:-2]  # (n-2, 3)
            cost_accel = (accel ** 2).mean() * self.w_accel

            # 경유점 제약 — 전역 최소 거리 비용:
            # 경유점을 경로의 최근접 점에서만 패널티 부과 → 최적 통과 시점을 자유롭게 결정
            cost_wp = torch.tensor(0.0, device=device)
            for pwp in wp_targets_t:
                dists_sq = ((p_traj - pwp.unsqueeze(0)) ** 2).sum(dim=1)  # (n,)
                cost_wp = cost_wp + (dists_sq.min() + 1e-8).sqrt() * self.w_waypoint

            # 정규화
            cost_reg = self.w_reg * ((p_mid - p_init_mid_t) ** 2).mean()

            # 장애물 회피 (Cartesian EE 직접 비교, 0.12m 안전 마진)
            cost_obs = torch.tensor(0.0, device=device)
            if obs_list:
                for obs in obs_list:
                    dist    = torch.norm(p_traj - obs['center'].unsqueeze(0), dim=1)  # (n,)
                    penalty = F.relu(obs['radius'] + 0.12 - dist) ** 2
                    cost_obs = cost_obs + penalty.sum() * self.w_obstacle

            total_cost = cost_smooth + cost_accel + cost_wp + cost_reg + cost_obs
            total_cost.backward()
            optimizer.step()

            loss_val = float(total_cost.item())
            if loss_val < best_loss:
                best_loss = loss_val
                best_mid  = p_mid.detach().cpu().numpy().copy()

            if status_cb and (it + 1) % 50 == 0:
                status_cb(f"CartTrajOpt [{it+1}/{self.n_iters}] 손실: {loss_val:.4f} "
                          f"(smooth:{float(cost_smooth):.3f}, wp:{float(cost_wp):.3f}, "
                          f"obs:{float(cost_obs):.3f})")

        # 최적 Cartesian 경로 조립
        best_cart = np.concatenate([
            p_start_np[np.newaxis, :],
            best_mid,
            p_goal_np[np.newaxis, :],
        ], axis=0)  # (n, 3)

        # 연속 배치 IK — w_cont를 낮춰 각 포인트가 올바른 IK 솔루션에 수렴 가능하게 함
        # (높은 w_cont는 linspace 초기값에 고정시켜 경유점 IK 수렴을 방해)
        if status_cb: status_cb("연속 배치 IK 변환 중...")
        traj_q = ik_sequential(best_cart, self.joint_limits, device,
                               q_start=q_start, q_goal=q_goal,
                               n_iters=500, lr=0.01, w_cont=0.5,
                               obstacles=obstacles)
        traj_ee = best_cart.astype(np.float64)
        return traj_q, traj_ee


# ============================================================
# 테스트
# ============================================================
if __name__ == "__main__":
    import sys
    sys.path.insert(0, '/home/june/mujoco-path-plan')

    print("=== TrajOpt / IK 테스트 ===")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"사용 디바이스: {device}")

    # 두산 M1013 관절 한계 (근사값)
    limits = np.array([
        [-3.14, 3.14],
        [-1.92, 1.92],
        [-1.22, 3.67],
        [-3.14, 3.14],
        [-1.92, 1.92],
        [-3.14, 3.14],
    ])

    # IK 테스트
    target = np.array([0.5, 0.2, 0.7])
    print(f"\n목표 EE 위치: {target}")
    q_ik = ik_numerical(target, limits, device)
    from robot_fk import fk_ee_numpy
    ee_result = fk_ee_numpy(q_ik)
    print(f"IK 결과: q={q_ik}")
    print(f"FK 검증: EE={ee_result}, 오차={np.linalg.norm(ee_result - target):.4f} m")

    # TrajOpt 테스트
    print("\n=== TrajOpt 테스트 ===")
    q_start = np.zeros(6)
    q_goal  = q_ik.copy()
    wp_pos  = [np.array([0.4, 0.0, 0.9])]
    wp_frac = [0.5]

    def status_print(s):
        print(f"  [TrajOpt] {s}")

    opt = TrajOpt(limits, n_points=40, n_iters=200, device=device)
    traj = opt.optimize(
        q_start, q_goal,
        waypoints_pos=wp_pos,
        waypoint_fracs=wp_frac,
        status_cb=status_print,
    )
    print(f"최적화 궤적 형태: {traj.shape}")
    print(f"시작: {traj[0]}")
    print(f"끝:   {traj[-1]}")
