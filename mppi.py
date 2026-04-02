"""
mppi.py - GPU 병렬 MPPI 플래너

ParallelMPPI: 관절 공간 MPPI (main.py에서 사용)
  상태:  관절 각도 (n_dof)
  제어:  관절 속도 (n_dof)
  롤아웃: q_{t+1} = clip(q_t + u_t * dt, q_min, q_max)
  비용:  FK(q) - goal 거리 + 제어 노력 + 관절 한계 + 장애물 회피

CartesianMPPI: Cartesian 공간 MPPI (레거시)
  상태:  EE 위치 (3D)
  제어:  EE 속도 (3D)
"""

import numpy as np
import torch
import torch.nn.functional as F


class CartesianMPPI:
    """
    Cartesian 공간 MPPI 플래너.

    상태 공간이 EE 3D이므로 롤아웃에서 FK를 전혀 사용하지 않는다.
    비용 함수도 Cartesian 거리만 사용 → 대용량 샘플링 가능.

    실시간 제어 흐름:
        1. plan(ee_current, goal) → u_ee (3D EE 속도)
        2. q_dot = J⁺(q_current) @ u_ee
        3. q_new = clip(q + q_dot * dt, q_min, q_max)
    """

    def __init__(
        self,
        n_samples: int = 1024,
        horizon: int = 30,
        dt: float = 0.05,
        temperature: float = 0.05,
        noise_sigma: float = 0.1,     # EE 속도 노이즈 (m/s)
        control_cost: float = 0.05,
        goal_cost: float = 100.0,
        obstacle_cost: float = 200.0,
        device: str = 'cuda',
    ):
        self.n_samples    = n_samples
        self.horizon      = horizon
        self.dt           = dt
        self.temperature  = temperature
        self.noise_sigma  = noise_sigma
        self.control_cost = control_cost
        self.goal_cost    = goal_cost
        self.obstacle_cost = obstacle_cost
        self.device       = device
        self._obstacles   = []

        # 명목 EE 속도 시퀀스 (horizon, 3)
        self.U_nominal = torch.zeros(
            (horizon, 3), dtype=torch.float32, device=device
        )

    # ── 초기화 / 설정 ──────────────────────────────────────────────────────

    def reset(self):
        self.U_nominal = torch.zeros(
            (self.horizon, 3), dtype=torch.float32, device=self.device
        )

    def set_obstacles(self, obstacles):
        self._obstacles = [
            {
                'center': torch.tensor(
                    np.array(o['center']), dtype=torch.float32, device=self.device
                ),
                'radius': float(o['radius']),
            }
            for o in obstacles
        ]

    def _ensure_nominal_size(self):
        if self.U_nominal.shape != (self.horizon, 3):
            T_old = self.U_nominal.shape[0]
            U_new = torch.zeros((self.horizon, 3), dtype=torch.float32, device=self.device)
            copy_len = min(T_old, self.horizon)
            U_new[:copy_len] = self.U_nominal[:copy_len]
            self.U_nominal = U_new

    # ── 롤아웃 ────────────────────────────────────────────────────────────

    def _rollout(
        self,
        ee_init: torch.Tensor,   # (3,)
        U_samples: torch.Tensor, # (N, T, 3)
    ) -> torch.Tensor:           # (N, T+1, 3)
        """
        순수 Cartesian 적분. FK 불필요.

        ee_{t+1} = ee_t + u_t * dt
        """
        N, T, _ = U_samples.shape
        ee = ee_init.unsqueeze(0).expand(N, -1).clone()   # (N, 3)
        trajs = [ee.unsqueeze(1)]

        for t in range(T):
            ee = ee + U_samples[:, t, :] * self.dt
            trajs.append(ee.unsqueeze(1))

        return torch.cat(trajs, dim=1)  # (N, T+1, 3)

    # ── 비용 함수 ──────────────────────────────────────────────────────────

    def _compute_costs(
        self,
        trajectories: torch.Tensor,  # (N, T+1, 3)  — EE 위치
        U_samples: torch.Tensor,     # (N, T, 3)
        goal_pos: torch.Tensor,      # (3,)
    ) -> torch.Tensor:               # (N,)
        N, T_plus1, _ = trajectories.shape
        T = T_plus1 - 1

        # 제어 노력 비용
        control_cost = (U_samples ** 2).sum(dim=(1, 2)) * self.control_cost

        ee_traj = trajectories[:, 1:, :]                          # (N, T, 3)
        goal    = goal_pos.view(1, 1, 3).expand(N, T, -1)
        dist_sq = ((ee_traj - goal) ** 2).sum(dim=2)              # (N, T)

        terminal_cost = dist_sq[:, -1] * self.goal_cost * 5.0
        running_cost  = dist_sq[:, :-1].mean(dim=1) * self.goal_cost * 0.5

        # 장애물 회피 비용
        obs_cost = torch.zeros(N, dtype=torch.float32, device=self.device)
        if self._obstacles:
            for obs in self._obstacles:
                dist    = torch.norm(ee_traj - obs['center'].view(1, 1, 3), dim=2)
                penalty = F.relu(obs['radius'] + 0.10 - dist) ** 2
                obs_cost = obs_cost + penalty.sum(dim=1) * self.obstacle_cost

        return control_cost + terminal_cost + running_cost + obs_cost

    # ── 계획 ──────────────────────────────────────────────────────────────

    def plan(self, ee_current: np.ndarray, goal_pos: np.ndarray):
        """
        MPPI 한 스텝 실행.

        Args:
            ee_current: 현재 EE 위치 (3,) numpy
            goal_pos:   목표 EE 위치 (3,) numpy

        Returns:
            u_ee:    최적 EE 속도 (3,) numpy — J⁺로 관절 속도로 변환해서 사용
            weights: MPPI 가중치 (N,) torch.Tensor
            costs:   각 샘플 비용 (N,) torch.Tensor
        """
        self._ensure_nominal_size()

        N      = self.n_samples
        T      = self.horizon
        device = self.device

        ee_init = torch.tensor(ee_current, dtype=torch.float32, device=device)
        goal_t  = torch.tensor(goal_pos,   dtype=torch.float32, device=device)

        eps       = torch.randn(N, T, 3, device=device) * self.noise_sigma
        U_samples = self.U_nominal.unsqueeze(0) + eps             # (N, T, 3)

        trajectories = self._rollout(ee_init, U_samples)          # (N, T+1, 3)
        costs        = self._compute_costs(trajectories, U_samples, goal_t)

        J_min   = costs.min()
        weights = torch.softmax(-(costs - J_min) / self.temperature, dim=0)

        weighted_eps   = (weights.unsqueeze(1).unsqueeze(2) * eps).sum(dim=0)
        self.U_nominal = self.U_nominal + weighted_eps

        u_ee           = self.U_nominal[0].cpu().numpy()
        self.U_nominal = torch.roll(self.U_nominal, -1, dims=0)
        self.U_nominal[-1] = 0.0

        return u_ee, weights, costs

    def simulate_trajectory(
        self,
        q_start: np.ndarray,
        goal_pos: np.ndarray,
        n_steps: int,
        joint_limits: np.ndarray,
        waypoints: list = None,
        wp_reach_thresh: float = 0.05,
        sim_n_samples: int = 128,
        sim_horizon: int = 20,
    ) -> np.ndarray:
        """
        오프라인 MPPI 시뮬레이션. 관절 궤적 반환.

        각 스텝:
          1. Cartesian MPPI → 최적 EE 속도
          2. J⁺(q_current) → 관절 속도
          3. 관절 적분

        Returns: (n_steps+1, 6) numpy
        """
        from robot_fk import fk_ee_numpy, jacobian_numpy

        jl_min = joint_limits[:, 0]
        jl_max = joint_limits[:, 1]

        N      = sim_n_samples
        T      = sim_horizon
        device = self.device

        U_sim = torch.zeros(T, 3, dtype=torch.float32, device=device)

        targets = list(waypoints) + [goal_pos] if waypoints else [goal_pos]
        wp_idx  = 0

        q    = np.array(q_start, dtype=np.float64)
        traj = [q.copy()]

        for _ in range(n_steps):
            current_target = np.array(targets[wp_idx], dtype=np.float64)
            ee = fk_ee_numpy(q)

            # Cartesian MPPI 계획 (로컬 U_sim 사용)
            ee_t  = torch.tensor(ee,             dtype=torch.float32, device=device)
            goal_t = torch.tensor(current_target, dtype=torch.float32, device=device)

            eps       = torch.randn(N, T, 3, device=device) * self.noise_sigma
            U_samples = U_sim.unsqueeze(0) + eps
            trajs_c   = self._rollout(ee_t, U_samples)
            costs     = self._compute_costs(trajs_c, U_samples, goal_t)

            weights      = torch.softmax(-(costs - costs.min()) / self.temperature, dim=0)
            weighted_eps = (weights.unsqueeze(1).unsqueeze(2) * eps).sum(dim=0)
            U_sim        = U_sim + weighted_eps

            u_ee  = U_sim[0].cpu().numpy()
            U_sim = torch.roll(U_sim, -1, dims=0)
            U_sim[-1] = 0.0

            # J⁺로 관절 속도 변환
            J      = jacobian_numpy(q.astype(np.float32))     # (3, 6)
            JT     = J.T
            J_pinv = JT @ np.linalg.inv(J @ JT + 1e-4 * np.eye(3))  # (6, 3)
            q_dot  = J_pinv @ u_ee                            # (6,)

            q = np.clip(q + q_dot * self.dt, jl_min, jl_max)
            traj.append(q.copy())

            if wp_idx < len(targets) - 1:
                if float(np.linalg.norm(fk_ee_numpy(q) - current_target)) < wp_reach_thresh:
                    wp_idx += 1

        return np.array(traj, dtype=np.float64)

    def get_ee_trajectories(
        self,
        ee_current: np.ndarray,
        n_vis: int,
    ) -> np.ndarray:
        """
        시각화용 EE 샘플 궤적 반환. shape: (n_vis, T+1, 3)

        Cartesian 롤아웃이므로 FK 불필요.
        """
        self._ensure_nominal_size()

        device = self.device
        T      = self.horizon
        n_vis  = min(n_vis, self.n_samples)

        ee_init  = torch.tensor(ee_current, dtype=torch.float32, device=device)
        eps_vis  = torch.randn(n_vis, T, 3, device=device) * self.noise_sigma
        U_vis    = self.U_nominal.unsqueeze(0) + eps_vis           # (n_vis, T, 3)

        trajectories = self._rollout(ee_init, U_vis)               # (n_vis, T+1, 3)
        return trajectories.cpu().numpy()                           # (n_vis, T+1, 3)


# ============================================================
# ParallelMPPI — 관절 공간 GPU 병렬 MPPI (main.py 전용)
# ============================================================

class ParallelMPPI:
    """
    관절 공간 MPPI 플래너.

    상태: 관절 각도 (n_dof=6)
    제어: 관절 속도 (n_dof=6)
    롤아웃: q_{t+1} = clip(q_t + u_t * dt, q_min, q_max)
    비용: FK(q)→EE 거리 + 제어 노력 + 관절 한계 페널티 + 장애물 회피

    실시간 제어 흐름 (main.py):
        1. plan(q, target_ee, fk_fn) → u_opt (n_dof 관절 속도)
        2. q_new = clip(q + u_opt * dt, q_min, q_max)
    """

    def __init__(
        self,
        n_dof: int = 6,
        n_samples: int = 2048,
        horizon: int = 40,
        dt: float = 0.05,
        temperature: float = 0.02,
        noise_sigma: float = 0.3,
        joint_limits: np.ndarray = None,
        control_cost: float = 0.05,
        goal_cost: float = 100.0,
        joint_limit_cost: float = 50.0,
        obstacle_cost: float = 200.0,
        device: str = 'cuda',
    ):
        self.n_dof          = n_dof
        self.n_samples      = n_samples
        self.horizon        = horizon
        self.dt             = dt
        self.temperature    = temperature
        self.noise_sigma    = noise_sigma
        self.control_cost   = control_cost
        self.goal_cost      = goal_cost
        self.joint_limit_cost = joint_limit_cost
        self.obstacle_cost  = obstacle_cost
        self.device         = device
        self._obstacles     = []

        if joint_limits is not None:
            self.jl = np.array(joint_limits, dtype=np.float64)
        else:
            self.jl = np.tile([-np.pi, np.pi], (n_dof, 1))

        self._q_min = torch.tensor(self.jl[:, 0], dtype=torch.float32, device=device)
        self._q_max = torch.tensor(self.jl[:, 1], dtype=torch.float32, device=device)

        # 명목 관절 속도 시퀀스 (horizon, n_dof)
        self.U_nominal = torch.zeros(
            (horizon, n_dof), dtype=torch.float32, device=device
        )

    # ── 초기화 / 설정 ──────────────────────────────────────────────────────

    def reset(self):
        self.U_nominal = torch.zeros(
            (self.horizon, self.n_dof), dtype=torch.float32, device=self.device
        )

    def set_obstacles(self, obstacles):
        self._obstacles = [
            {
                'center': torch.tensor(
                    np.array(o['center']), dtype=torch.float32, device=self.device
                ),
                'radius': float(o['radius']),
            }
            for o in obstacles
        ]

    def _ensure_nominal_size(self):
        if self.U_nominal.shape != (self.horizon, self.n_dof):
            T_old = self.U_nominal.shape[0]
            U_new = torch.zeros(
                (self.horizon, self.n_dof), dtype=torch.float32, device=self.device
            )
            copy_len = min(T_old, self.horizon)
            U_new[:copy_len] = self.U_nominal[:copy_len]
            self.U_nominal = U_new

    # ── 롤아웃 ────────────────────────────────────────────────────────────

    def _rollout(
        self,
        q_init: torch.Tensor,    # (n_dof,)
        U_samples: torch.Tensor, # (N, T, n_dof)
    ) -> torch.Tensor:           # (N, T+1, n_dof)
        """관절 공간 적분. q_{t+1} = clip(q_t + u_t * dt, q_min, q_max)."""
        N, T, _ = U_samples.shape
        q = q_init.unsqueeze(0).expand(N, -1).clone()  # (N, n_dof)
        trajs = [q.unsqueeze(1)]

        for t in range(T):
            q = torch.clamp(
                q + U_samples[:, t, :] * self.dt,
                self._q_min, self._q_max,
            )
            trajs.append(q.unsqueeze(1))

        return torch.cat(trajs, dim=1)  # (N, T+1, n_dof)

    # ── 비용 함수 ──────────────────────────────────────────────────────────

    def _compute_costs(
        self,
        q_trajs: torch.Tensor,   # (N, T+1, n_dof)
        U_samples: torch.Tensor, # (N, T, n_dof)
        goal_ee: torch.Tensor,   # (3,)
        fk_fn,                   # callable: (M, n_dof) → (M, 3)
    ) -> torch.Tensor:           # (N,)
        N, T_plus1, n_dof = q_trajs.shape
        T = T_plus1 - 1

        # 제어 노력 비용
        control_cost = (U_samples ** 2).sum(dim=(1, 2)) * self.control_cost

        # FK 일괄 계산: (N*T, n_dof) → (N*T, 3) → (N, T, 3)
        q_flat  = q_trajs[:, 1:, :].reshape(N * T, n_dof)  # (N*T, n_dof)
        ee_flat = fk_fn(q_flat)                              # (N*T, 3)
        ee_traj = ee_flat.reshape(N, T, 3)                  # (N, T, 3)

        goal = goal_ee.view(1, 1, 3).expand(N, T, -1)
        dist_sq = ((ee_traj - goal) ** 2).sum(dim=2)        # (N, T)

        terminal_cost = dist_sq[:, -1] * self.goal_cost * 5.0
        running_cost  = dist_sq[:, :-1].mean(dim=1) * self.goal_cost * 0.5 if T > 1 else torch.zeros(N, device=self.device)

        # 관절 한계 소프트 페널티
        q_mid = q_trajs[:, 1:, :]  # (N, T, n_dof)
        margin = 0.05
        jl_cost = (
            F.relu(self._q_min.view(1, 1, -1) + margin - q_mid) +
            F.relu(q_mid - self._q_max.view(1, 1, -1) + margin)
        ).sum(dim=(1, 2)) * self.joint_limit_cost

        # 장애물 회피 비용
        obs_cost = torch.zeros(N, dtype=torch.float32, device=self.device)
        if self._obstacles:
            for obs in self._obstacles:
                dist    = torch.norm(ee_traj - obs['center'].view(1, 1, 3), dim=2)
                penalty = F.relu(obs['radius'] + 0.10 - dist) ** 2
                obs_cost = obs_cost + penalty.sum(dim=1) * self.obstacle_cost

        return control_cost + terminal_cost + running_cost + jl_cost + obs_cost

    # ── 계획 ──────────────────────────────────────────────────────────────

    def plan(self, q: np.ndarray, target_ee: np.ndarray, fk_fn):
        """
        MPPI 한 스텝 실행.

        Args:
            q:         현재 관절 각도 (n_dof,) numpy
            target_ee: 목표 EE 위치 (3,) numpy
            fk_fn:     callable (N, n_dof) torch.Tensor → (N, 3) torch.Tensor

        Returns:
            u_opt:   최적 관절 속도 (n_dof,) numpy
            weights: MPPI 가중치 (N,) torch.Tensor
            costs:   각 샘플 비용 (N,) torch.Tensor
        """
        self._ensure_nominal_size()

        N      = self.n_samples
        T      = self.horizon
        device = self.device

        q_init  = torch.tensor(q,         dtype=torch.float32, device=device)
        goal_t  = torch.tensor(target_ee, dtype=torch.float32, device=device)

        eps       = torch.randn(N, T, self.n_dof, device=device) * self.noise_sigma
        U_samples = self.U_nominal.unsqueeze(0) + eps           # (N, T, n_dof)

        q_trajs = self._rollout(q_init, U_samples)              # (N, T+1, n_dof)
        costs   = self._compute_costs(q_trajs, U_samples, goal_t, fk_fn)

        J_min   = costs.min()
        weights = torch.softmax(-(costs - J_min) / self.temperature, dim=0)

        weighted_eps   = (weights.unsqueeze(1).unsqueeze(2) * eps).sum(dim=0)
        self.U_nominal = self.U_nominal + weighted_eps

        u_opt          = self.U_nominal[0].cpu().numpy()        # (n_dof,)
        self.U_nominal = torch.roll(self.U_nominal, -1, dims=0)
        self.U_nominal[-1] = 0.0

        return u_opt, weights, costs

    def simulate_trajectory(
        self,
        q_start: np.ndarray,
        goal_pos: np.ndarray,
        n_steps: int,
        fk_fn,
        waypoints: list = None,
        wp_reach_thresh: float = 0.05,
        sim_n_samples: int = 128,
        sim_horizon: int = None,
    ) -> np.ndarray:
        """
        오프라인 MPPI 시뮬레이션. 관절 궤적 반환.

        Args:
            q_start:  시작 관절 구성 (n_dof,) numpy
            goal_pos: 목표 EE 위치 (3,) numpy
            n_steps:  시뮬레이션 스텝 수
            fk_fn:    FK 함수

        Returns:
            traj: (n_steps+1, n_dof) numpy
        """
        from robot_fk import fk_ee_numpy

        T      = sim_horizon if sim_horizon is not None else self.horizon
        N      = sim_n_samples
        device = self.device
        n_dof  = self.n_dof

        targets = list(waypoints) + [goal_pos] if waypoints else [goal_pos]
        wp_idx  = 0

        q    = np.array(q_start, dtype=np.float64)
        traj = [q.copy()]

        # 시뮬레이션 전용 명목 시퀀스 (로컬, U_nominal과 독립)
        U_sim = torch.zeros(T, n_dof, dtype=torch.float32, device=device)

        for _ in range(n_steps):
            current_target = np.array(targets[wp_idx], dtype=np.float64)

            q_t    = torch.tensor(q,              dtype=torch.float32, device=device)
            goal_t = torch.tensor(current_target, dtype=torch.float32, device=device)

            eps       = torch.randn(N, T, n_dof, device=device) * self.noise_sigma
            U_samples = U_sim.unsqueeze(0) + eps
            q_trajs   = self._rollout(q_t, U_samples)
            costs     = self._compute_costs(q_trajs, U_samples, goal_t, fk_fn)

            weights      = torch.softmax(-(costs - costs.min()) / self.temperature, dim=0)
            weighted_eps = (weights.unsqueeze(1).unsqueeze(2) * eps).sum(dim=0)
            U_sim        = U_sim + weighted_eps

            u_opt = U_sim[0].cpu().numpy()
            U_sim = torch.roll(U_sim, -1, dims=0)
            U_sim[-1] = 0.0

            q = np.clip(q + u_opt * self.dt, self.jl[:, 0], self.jl[:, 1])
            traj.append(q.copy())

            if wp_idx < len(targets) - 1:
                if float(np.linalg.norm(fk_ee_numpy(q) - current_target)) < wp_reach_thresh:
                    wp_idx += 1

        return np.array(traj, dtype=np.float64)

    def get_ee_trajectories(
        self,
        q: np.ndarray,
        n_vis: int,
        fk_fn,
    ) -> np.ndarray:
        """
        시각화용 EE 샘플 궤적 반환. shape: (n_vis, T+1, 3)

        fk_fn을 사용해 관절 궤적을 Cartesian EE 궤적으로 변환.
        """
        self._ensure_nominal_size()

        device = self.device
        T      = self.horizon
        n_dof  = self.n_dof
        n_vis  = min(n_vis, self.n_samples)

        q_init   = torch.tensor(q, dtype=torch.float32, device=device)
        eps_vis  = torch.randn(n_vis, T, n_dof, device=device) * self.noise_sigma
        U_vis    = self.U_nominal.unsqueeze(0) + eps_vis         # (n_vis, T, n_dof)

        q_trajs  = self._rollout(q_init, U_vis)                  # (n_vis, T+1, n_dof)

        # 전체 포인트 일괄 FK
        N, T_plus1, _ = q_trajs.shape
        q_flat  = q_trajs.reshape(N * T_plus1, n_dof)
        ee_flat = fk_fn(q_flat)                                   # (N*(T+1), 3)
        ee_trajs = ee_flat.reshape(N, T_plus1, 3)

        return ee_trajs.cpu().numpy()                             # (n_vis, T+1, 3)
