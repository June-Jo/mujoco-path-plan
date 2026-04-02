"""
planner_bspline.py - 5차 B-spline 궤적 최적화

입력: joint-space 경로 (RRT 또는 MPPI 미리보기 결과)
출력: 부드러운 joint-space 궤적

5차 B-spline의 특성:
  - 위치(0차), 속도(1차), 가속도(2차) 연속성 보장
  - 시작/끝 위치·속도·가속도 = 0 (정지 조건) 자동 적용
  - 제어점 최적화로 waypoint 통과 및 관절 한계 준수
"""

import numpy as np


def _bspline_basis(t: np.ndarray, knots: np.ndarray, i: int, k: int) -> np.ndarray:
    """Cox-de Boor 재귀 공식으로 B-spline 기저 함수 B_{i,k}(t) 계산."""
    if k == 1:
        return ((knots[i] <= t) & (t < knots[i + 1])).astype(float)
    b1 = _bspline_basis(t, knots, i, k - 1)
    b2 = _bspline_basis(t, knots, i + 1, k - 1)
    d1 = knots[i + k - 1] - knots[i]
    d2 = knots[i + k] - knots[i + 1]
    out = np.zeros_like(t)
    if d1 > 1e-12:
        out += (t - knots[i]) / d1 * b1
    if d2 > 1e-12:
        out += (knots[i + k] - t) / d2 * b2
    return out


def _bspline_basis_deriv(t: np.ndarray, knots: np.ndarray, i: int, k: int,
                          deriv: int) -> np.ndarray:
    """B-spline 기저 함수의 deriv차 미분."""
    if deriv == 0:
        return _bspline_basis(t, knots, i, k)
    b1 = _bspline_basis_deriv(t, knots, i, k - 1, deriv - 1)
    b2 = _bspline_basis_deriv(t, knots, i + 1, k - 1, deriv - 1)
    d1 = knots[i + k - 1] - knots[i]
    d2 = knots[i + k] - knots[i + 1]
    out = np.zeros_like(t)
    if d1 > 1e-12:
        out += (k - 1) / d1 * b1
    if d2 > 1e-12:
        out -= (k - 1) / d2 * b2
    return out


class BSplineOptimizer:
    """
    5차 B-spline 궤적 최적화기.

    제어점을 최적화해 waypoint를 통과하는 부드러운 궤적 생성.
    시작/끝 속도·가속도 = 0 경계 조건 포함.

    비용 함수:
        L = w_wp   * waypoint 통과 오차 (경유점 제약)
          + w_vel  * 속도 크기 (부드러움)
          + w_acc  * 가속도 크기 (부드러움)
          + w_jerk * jerk 크기 (부드러움)
          + w_lim  * 관절 한계 위반 페널티
    """

    def __init__(
        self,
        joint_limits: np.ndarray,
        n_ctrl: int = 20,        # 제어점 수 (degree+1 이상이어야 함, 최소 8)
        n_out: int = 100,        # 출력 궤적 포인트 수
        degree: int = 5,         # B-spline 차수 (5차 = 위치~가속도 C² 연속)
        w_wp: float = 500.0,     # 경유점 제약 가중치
        w_vel: float = 1.0,      # 속도 부드러움
        w_acc: float = 2.0,      # 가속도 부드러움
        w_jerk: float = 0.5,     # jerk 부드러움
        w_lim: float = 100.0,    # 관절 한계 페널티
        n_iters: int = 500,      # 최적화 반복 횟수
        lr: float = 0.01,
    ):
        self.jl      = np.array(joint_limits, dtype=np.float64)
        self.n_dof   = self.jl.shape[0]
        self.n_ctrl  = max(n_ctrl, degree + 3)  # 최소 제어점 수 보장
        self.n_out   = n_out
        self.degree  = degree
        self.w_wp    = w_wp
        self.w_vel   = w_vel
        self.w_acc   = w_acc
        self.w_jerk  = w_jerk
        self.w_lim   = w_lim
        self.n_iters = n_iters
        self.lr      = lr

        # 매듭 벡터: clamped uniform knots
        k = degree + 1
        n = self.n_ctrl
        inner = np.linspace(0.0, 1.0, n - k + 2)
        self._knots = np.concatenate([
            np.zeros(degree),
            inner,
            np.ones(degree),
        ])

        # 평가점 t (출력 궤적용)
        self._t_out = np.linspace(0.0, 1.0 - 1e-9, n_out)

        # 기저 행렬 사전 계산 (n_out, n_ctrl)
        self._B0 = self._basis_matrix(self._t_out, deriv=0)
        self._B1 = self._basis_matrix(self._t_out, deriv=1)
        self._B2 = self._basis_matrix(self._t_out, deriv=2)
        self._B3 = self._basis_matrix(self._t_out, deriv=3)

        # GPU/float32 텐서 사전 준비 (optimize_cartesian 호출 시 변환 비용 제거)
        import torch as _torch
        _dev = 'cuda' if _torch.cuda.is_available() else 'cpu'
        self.device = _dev
        _f32 = _torch.float32
        self._B0_t = _torch.tensor(self._B0, dtype=_f32, device=_dev)
        self._B1_t = _torch.tensor(self._B1, dtype=_f32, device=_dev)
        self._B2_t = _torch.tensor(self._B2, dtype=_f32, device=_dev)
        self._B3_t = _torch.tensor(self._B3, dtype=_f32, device=_dev)

    def _basis_matrix(self, t: np.ndarray, deriv: int = 0) -> np.ndarray:
        """(len(t), n_ctrl) 기저 행렬."""
        B = np.zeros((len(t), self.n_ctrl))
        for i in range(self.n_ctrl):
            B[:, i] = _bspline_basis_deriv(t, self._knots, i, self.degree + 1, deriv)
        return B

    def _boundary_constraints(self, q_start: np.ndarray, q_goal: np.ndarray):
        """
        경계 조건 행렬 반환.
        시작: 위치=q_start, 속도=0, 가속도=0
        끝:   위치=q_goal,  속도=0, 가속도=0

        Returns:
            A: (6, n_ctrl) 제약 행렬
            b: (6, n_dof) 목표값
        """
        t_s = np.array([0.0])
        t_e = np.array([1.0 - 1e-9])

        rows = []
        for t_pt, deriv in [(t_s, 0), (t_s, 1), (t_s, 2),
                             (t_e, 0), (t_e, 1), (t_e, 2)]:
            rows.append(self._basis_matrix(t_pt, deriv=deriv)[0])  # (n_ctrl,)

        A = np.stack(rows)              # (6, n_ctrl)
        b = np.zeros((6, self.n_dof))
        b[0] = q_start
        b[3] = q_goal
        # 속도·가속도 경계조건 = 0 (이미 zeros)
        return A, b

    def optimize(
        self,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        waypoints_q: list,
        waypoint_fracs: list,
        initial_path: np.ndarray = None,
        obstacles: list = None,
        status_cb=None,
    ) -> np.ndarray:
        """
        B-spline 제어점 최적화.

        Args:
            q_start:       시작 관절 구성 (n_dof,)
            q_goal:        목표 관절 구성 (n_dof,)
            waypoints_q:   경유점 관절 구성 리스트 [(n_dof,), ...]
            waypoint_fracs: 각 경유점의 궤적 내 위치 (0~1)
            initial_path:  초기 경로 힌트 (M, n_dof). None이면 선형 보간
            status_cb:     진행 콜백

        Returns:
            traj: (n_out, n_dof) 최적화된 궤적
        """
        import torch
        import torch.nn.functional as F

        n_dof   = self.n_dof
        n_ctrl  = self.n_ctrl
        n_out   = self.n_out
        device  = 'cpu'

        q_start = np.array(q_start, dtype=np.float64)
        q_goal  = np.array(q_goal,  dtype=np.float64)
        jl_min  = self.jl[:, 0]
        jl_max  = self.jl[:, 1]

        # ── 초기 제어점: 입력 경로 리샘플 또는 선형 보간 ──────────
        if initial_path is not None and len(initial_path) >= 2:
            path_np = np.array(initial_path, dtype=np.float64)
            t_src   = np.linspace(0.0, 1.0, len(path_np))
            t_dst   = np.linspace(0.0, 1.0, n_ctrl)
            ctrl_init = np.stack([
                np.interp(t_dst, t_src, path_np[:, j]) for j in range(n_dof)
            ], axis=1)  # (n_ctrl, n_dof)
        else:
            ctrl_init = np.linspace(q_start, q_goal, n_ctrl)

        # ── 경계 조건: 시작/끝 핀 ─────────────────────────────────
        # 앞 3개 제어점 = 시작 조건, 뒤 3개 = 끝 조건 (고정)
        n_fixed = self.degree - 2   # 앞/뒤 각 n_fixed개 제어점 고정
        n_fixed = max(n_fixed, 1)

        # 고정 제어점 (경계 조건 근사)
        ctrl_fixed_start = np.tile(q_start, (n_fixed, 1))
        ctrl_fixed_end   = np.tile(q_goal,  (n_fixed, 1))

        # 최적화 변수: 중간 제어점
        ctrl_mid_np = ctrl_init[n_fixed:-n_fixed].copy()
        ctrl_mid    = torch.tensor(ctrl_mid_np, dtype=torch.float64, requires_grad=True)
        ctrl_start_t = torch.tensor(ctrl_fixed_start, dtype=torch.float64)
        ctrl_end_t   = torch.tensor(ctrl_fixed_end,   dtype=torch.float64)

        B0 = torch.tensor(self._B0, dtype=torch.float64)  # (n_out, n_ctrl)
        B1 = torch.tensor(self._B1, dtype=torch.float64)
        B2 = torch.tensor(self._B2, dtype=torch.float64)
        B3 = torch.tensor(self._B3, dtype=torch.float64)

        jl_min_t = torch.tensor(jl_min, dtype=torch.float64)
        jl_max_t = torch.tensor(jl_max, dtype=torch.float64)

        # 경유점 텐서 및 평가 인덱스
        wp_tensors = [torch.tensor(np.array(q, dtype=np.float64), dtype=torch.float64)
                      for q in waypoints_q]
        wp_indices = [int(np.clip(f * (n_out - 1), 0, n_out - 1))
                      for f in waypoint_fracs]

        # 장애물 텐서 준비
        from robot_fk import fk_ee_batch
        obs_list = []
        if obstacles:
            for o in obstacles:
                obs_list.append({
                    'center': torch.tensor(
                        np.array(o['center'], dtype=np.float64), dtype=torch.float64),
                    'radius': float(o['radius']),
                })

        optimizer = torch.optim.Adam([ctrl_mid], lr=self.lr)
        best_loss = float('inf')
        best_mid  = ctrl_mid_np.copy()

        for it in range(self.n_iters):
            optimizer.zero_grad()

            # 전체 제어점 조립
            ctrl = torch.cat([ctrl_start_t, ctrl_mid, ctrl_end_t], dim=0)  # (n_ctrl, n_dof)

            pos   = B0 @ ctrl   # (n_out, n_dof)
            vel   = B1 @ ctrl
            acc   = B2 @ ctrl
            jerk  = B3 @ ctrl

            # 부드러움 비용
            cost_vel  = (vel  ** 2).mean() * self.w_vel
            cost_acc  = (acc  ** 2).mean() * self.w_acc
            cost_jerk = (jerk ** 2).mean() * self.w_jerk

            # 경유점 제약
            cost_wp = torch.tensor(0.0, dtype=torch.float64)
            for idx, qwp in zip(wp_indices, wp_tensors):
                cost_wp = cost_wp + ((pos[idx] - qwp) ** 2).sum() * self.w_wp

            # 관절 한계 페널티
            margin   = 0.02
            cost_lim = (
                F.relu(jl_min_t + margin - pos) +
                F.relu(pos - jl_max_t + margin)
            ).sum() * self.w_lim

            # 장애물 회피 (EE 기반 소프트 페널티)
            cost_obs = torch.tensor(0.0, dtype=torch.float64)
            if obs_list:
                ee_traj = fk_ee_batch(pos.float(), 'cpu').double()  # (n_out, 3)
                for obs in obs_list:
                    dist = torch.norm(ee_traj - obs['center'].unsqueeze(0), dim=1)
                    penalty = F.relu(obs['radius'] + 0.10 - dist) ** 2
                    cost_obs = cost_obs + penalty.sum() * self.w_lim * 5.0

            loss = cost_vel + cost_acc + cost_jerk + cost_wp + cost_lim + cost_obs
            loss.backward()
            optimizer.step()

            loss_val = float(loss.item())
            if loss_val < best_loss:
                best_loss = loss_val
                best_mid  = ctrl_mid.detach().numpy().copy()

            if status_cb and (it + 1) % 100 == 0:
                status_cb(f"B-spline [{it+1}/{self.n_iters}] 손실: {loss_val:.4f}")

        # 최적 제어점으로 최종 궤적 생성
        ctrl_best = np.concatenate([ctrl_fixed_start, best_mid, ctrl_fixed_end], axis=0)
        traj = self._B0 @ ctrl_best  # (n_out, n_dof)

        # 관절 한계 클램핑
        traj = np.clip(traj, jl_min, jl_max)
        return traj.astype(np.float64)

    def optimize_cartesian(
        self,
        p_start: np.ndarray,       # EE 시작 위치 (3,)
        p_goal: np.ndarray,        # EE 끝 위치 (3,)
        q_start: np.ndarray,       # 시작 관절 구성 (n_dof,) — IK warm-start
        q_goal: np.ndarray,        # 끝 관절 구성 (n_dof,) — IK warm-start
        waypoints_ee: list,        # EE 경유점 위치 리스트 [(3,), ...]
        waypoint_fracs: list,
        initial_cart_path: np.ndarray = None,  # 초기 EE 경로 (M, 3)
        obstacles: list = None,
        status_cb=None,
        goal_R: np.ndarray = None,        # (3,3) 목표 지점 회전 행렬
        waypoints_ee_R: list = None,      # 경유점별 회전 행렬 리스트 [(3,3), ...]
    ) -> np.ndarray:               # (n_out, n_dof) joint 궤적
        """
        Cartesian EE 공간에서 B-spline 제어점 최적화.

        최적화 변수: EE 위치 제어점 (n_ctrl, 3)
        비용: Cartesian 속도/가속도/jerk 부드러움 + EE 경유점 오차 + 장애물 회피

        최적화 완료 후 배치 IK로 관절 궤적 생성.
        """
        import torch
        import torch.nn.functional as F

        n_ctrl  = self.n_ctrl
        n_out   = self.n_out

        p_start = np.array(p_start, dtype=np.float64)
        p_goal  = np.array(p_goal,  dtype=np.float64)

        # ── 경계 고정 제어점 ────────────────────────────────────────
        n_fixed = max(self.degree - 2, 1)
        ctrl_fixed_start = np.tile(p_start, (n_fixed, 1))
        ctrl_fixed_end   = np.tile(p_goal,  (n_fixed, 1))
        n_mid = n_ctrl - 2 * n_fixed

        # 경유점 스냅 인덱스: 직선 거리 비율 기반 (경로 독립적, 일정)
        wp_arc_fracs = []
        snap_mid_indices = []
        for wp_ee in waypoints_ee:
            wp_arr  = np.array(wp_ee, dtype=np.float64)
            d_s_wp  = float(np.linalg.norm(wp_arr - p_start))
            d_wp_g  = float(np.linalg.norm(p_goal  - wp_arr))
            total_d = d_s_wp + d_wp_g
            wf      = d_s_wp / total_d if total_d > 1e-12 else 0.5
            wp_arc_fracs.append(wf)
            cidx    = int(np.clip(int(np.round(wf * (n_ctrl - 1))),
                                  n_fixed, n_ctrl - n_fixed - 1))
            snap_mid_indices.append(cidx - n_fixed)

        # ── 초기 제어점 ─────────────────────────────────────────────
        # 기본: 시간 기반 리샘플링 (Jacobian/RRT에 적합 — WP 시간 비율 ≈ snap_idx)
        # MPPI 감지: 시간 기반 WP ctrl이 snap_idx에서 멀리 떨어진 경우 → 분할 경로 리샘플링
        if initial_cart_path is not None and len(initial_cart_path) >= 2:
            path_np = np.array(initial_cart_path, dtype=np.float64)
            t_src   = np.linspace(0.0, 1.0, len(path_np))
            t_dst   = np.linspace(0.0, 1.0, n_ctrl)
            ctrl_init_time = np.stack([
                np.interp(t_dst, t_src, path_np[:, j]) for j in range(3)
            ], axis=1)
            ctrl_mid_np = ctrl_init_time[n_fixed:-n_fixed].copy()

            # MPPI 감지: 초기 경로에서 WP 최근접 ctrl이 snap_idx와 멀리 있는지 확인
            # 조건 추가: 경로가 충분히 길어야 함 (RRT 5-8점 경로 오탐 방지)
            if waypoints_ee and snap_mid_indices and len(path_np) > 50:
                wp_arr = np.array(waypoints_ee[0], dtype=np.float64)
                snap_idx = snap_mid_indices[0]
                mid_dists = np.linalg.norm(ctrl_mid_np - wp_arr, axis=1)
                time_wp_mid = int(np.argmin(mid_dists))
                if mid_dists[time_wp_mid] < 0.15 and time_wp_mid < snap_idx - 4:
                    # 시간 기반 WP ctrl이 snap_idx에서 멀리 있음 (MPPI 패턴)
                    # → 분할 경로 리샘플링으로 교체
                    dists_to_wp = np.linalg.norm(path_np - wp_arr, axis=1)
                    i_wp = int(np.argmin(dists_to_wp))
                    i_wp = max(1, min(i_wp, len(path_np) - 2))
                    ctrl_mid_np = np.zeros((n_mid, 3))
                    seg1 = path_np[:i_wp + 1]
                    t1s  = np.linspace(0.0, 1.0, len(seg1))
                    t1d  = np.linspace(0.0, 1.0, snap_idx + 1)
                    for j in range(snap_idx + 1):
                        ctrl_mid_np[j] = [np.interp(t1d[j], t1s, seg1[:, k]) for k in range(3)]
                    seg2 = path_np[i_wp:]
                    t2s  = np.linspace(0.0, 1.0, len(seg2))
                    t2d  = np.linspace(0.0, 1.0, n_mid - snap_idx)
                    for j in range(n_mid - snap_idx):
                        ctrl_mid_np[snap_idx + j] = [np.interp(t2d[j], t2s, seg2[:, k]) for k in range(3)]
        else:
            ctrl_mid_np = np.linspace(p_start, p_goal, n_ctrl)[n_fixed:-n_fixed].copy()

        # WP 스냅: 직선 거리 비율 제어점에 WP 고정
        for wp_ee, mid_idx in zip(waypoints_ee, snap_mid_indices):
            wp_arr = np.array(wp_ee, dtype=np.float64)
            if 0 <= mid_idx < n_mid:
                ctrl_mid_np[mid_idx] = wp_arr
        # ── float32 GPU 텐서 (사전 계산된 기저 행렬 재사용) ──────────────────
        device = self.device
        dtype  = torch.float32

        ctrl_mid     = torch.tensor(ctrl_mid_np, dtype=dtype, device=device, requires_grad=True)
        ctrl_start_t = torch.tensor(ctrl_fixed_start, dtype=dtype, device=device)
        ctrl_end_t   = torch.tensor(ctrl_fixed_end,   dtype=dtype, device=device)

        B0, B1, B2, B3 = self._B0_t, self._B1_t, self._B2_t, self._B3_t

        # 경유점 텐서 + 궤적 윈도우 인덱스
        wp_tensors = [torch.tensor(np.array(wp, dtype=np.float32), dtype=dtype, device=device)
                      for wp in waypoints_ee]
        wp_win_indices = []
        for wp_arc_f in wp_arc_fracs:
            t_lo   = max(0.0, wp_arc_f - 0.25)
            t_hi   = min(1.0, wp_arc_f + 0.25)
            idx_lo = int(t_lo * (n_out - 1))
            idx_hi = min(int(t_hi * (n_out - 1)) + 1, n_out)
            wp_win_indices.append((idx_lo, idx_hi))

        # 장애물 텐서
        obs_list = []
        if obstacles:
            for o in obstacles:
                obs_list.append({
                    'center': torch.tensor(np.array(o['center'], dtype=np.float32),
                                           dtype=dtype, device=device),
                    'radius': float(o['radius']),
                })

        optimizer = torch.optim.Adam([ctrl_mid], lr=self.lr)
        best_loss  = float('inf')
        best_mid   = ctrl_mid_np.copy()

        # 조기 종료
        patience   = 60
        no_improve = 0
        prev_best  = float('inf')

        for it in range(self.n_iters):
            optimizer.zero_grad()

            ctrl = torch.cat([ctrl_start_t, ctrl_mid, ctrl_end_t], dim=0)

            pos  = B0 @ ctrl
            vel  = B1 @ ctrl
            acc  = B2 @ ctrl
            jerk = B3 @ ctrl

            cost_vel  = (vel  ** 2).mean() * self.w_vel
            cost_acc  = (acc  ** 2).mean() * self.w_acc
            cost_jerk = (jerk ** 2).mean() * self.w_jerk

            cost_wp = torch.tensor(0.0, dtype=dtype, device=device)
            for pwp, (idx_lo, idx_hi) in zip(wp_tensors, wp_win_indices):
                pos_win  = pos[idx_lo:idx_hi]
                dists_sq = ((pos_win - pwp.unsqueeze(0)) ** 2).sum(dim=1)
                cost_wp  = cost_wp + (dists_sq.min() + 1e-8).sqrt() * self.w_wp

            cost_obs = torch.tensor(0.0, dtype=dtype, device=device)
            for obs in obs_list:
                dist    = torch.norm(pos - obs['center'].unsqueeze(0), dim=1)
                penalty = F.relu(obs['radius'] + 0.10 - dist) ** 2
                cost_obs = cost_obs + penalty.sum() * self.w_lim * 5.0

            loss = cost_vel + cost_acc + cost_jerk + cost_wp + cost_obs
            loss.backward()
            optimizer.step()

            loss_val = float(loss.item())
            if loss_val < best_loss:
                best_loss = loss_val
                best_mid  = ctrl_mid.detach().cpu().numpy().copy()

            # 조기 종료 판정
            if loss_val < prev_best - 1e-4:
                prev_best  = loss_val
                no_improve = 0
            else:
                no_improve += 1
            if no_improve >= patience:
                if status_cb:
                    status_cb(f"B-spline Cart [조기종료 {it+1}] 손실: {loss_val:.4f}")
                break

            if status_cb and (it + 1) % 100 == 0:
                status_cb(f"B-spline Cart [{it+1}/{self.n_iters}] 손실: {loss_val:.4f}")

        # 최적 EE 궤적 (numpy float64)
        ctrl_best = np.concatenate([ctrl_fixed_start, best_mid, ctrl_fixed_end], axis=0)
        ee_traj   = self._B0 @ ctrl_best.astype(np.float64)

        # 경유점 방향 제약 조립: (arc_frac, R_3x3) 리스트
        waypoint_constraints = None
        if waypoints_ee_R and wp_arc_fracs:
            waypoint_constraints = [
                (frac, R)
                for frac, R in zip(wp_arc_fracs, waypoints_ee_R)
            ]

        # 연속 배치 IK (Newton-Raphson, ~20-50ms)
        if status_cb: status_cb("연속 배치 IK 변환 중...")
        from planner_trajopt import ik_chain_newton
        return ik_chain_newton(ee_traj, self.jl, device,
                               q_start=q_start, q_goal=q_goal,
                               n_iters=15, step_size=0.5, lam=1e-2,
                               w_cont=0.2,
                               goal_R=goal_R, n_orient_steps=40,
                               waypoint_constraints=waypoint_constraints)


# ============================================================
# 테스트
# ============================================================
if __name__ == "__main__":
    import sys
    sys.path.insert(0, '/home/june/mujoco-path-plan')

    print("=== B-spline 최적화 테스트 ===")

    limits = np.array([
        [-3.14, 3.14], [-1.92, 1.92], [-1.22, 3.67],
        [-3.14, 3.14], [-1.92, 1.92], [-3.14, 3.14],
    ])

    q_s = np.zeros(6)
    q_g = np.array([0.5, 0.3, 0.8, -0.2, 0.4, 0.1])

    opt = BSplineOptimizer(limits, n_ctrl=16, n_out=80, n_iters=300)

    def cb(s): print(f"  {s}")

    traj = opt.optimize(q_s, q_g, [], [], status_cb=cb)
    print(f"궤적 형태: {traj.shape}")
    print(f"시작: {traj[0].round(4)}")
    print(f"끝:   {traj[-1].round(4)}")

    # 연속성 확인
    diffs = np.diff(traj, axis=0)
    print(f"최대 관절 점프: {np.abs(diffs).max():.4f} rad")
