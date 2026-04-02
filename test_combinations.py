"""
test_combinations.py
Planner × Optimizer 전 조합 자동 테스트

환경:
  시작: q=zeros  → EE ≈ (0, 0.035, 1.352)
  경유점: EE = (0.4, 0.2, 0.8)
  장애물: center=(0.50, 0.00, 0.72), radius=0.10  ← 경유점→끝점 직선 상
  끝점: EE = (0.5, -0.2, 0.6)
"""

import time
import numpy as np
import torch

from robot_fk import fk_ee_numpy, fk_ee_batch

# ── 공통 설정 ────────────────────────────────────────────────────────────────
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
LIMITS = np.array([
    [-3.14, 3.14], [-1.92, 1.92], [-1.22, 3.67],
    [-3.14, 3.14], [-1.92, 1.92], [-3.14, 3.14],
])

Q_START       = np.zeros(6)
WP_EE         = np.array([0.4,  0.2,  0.8])
GOAL_EE       = np.array([0.5, -0.2,  0.6])
OBS_CENTER    = np.array([0.50, 0.00, 0.72])
OBS_RADIUS    = 0.10
OBSTACLE      = [{'center': OBS_CENTER, 'radius': OBS_RADIUS}]

def fk_fn(q_batch: torch.Tensor) -> torch.Tensor:
    return fk_ee_batch(q_batch, DEVICE)

def log(label, msg):
    print(f"  [{label}] {msg}")


# ── 품질 지표 계산 ────────────────────────────────────────────────────────────

def path_metrics(path_q: np.ndarray, wp_ee, goal_ee, obs_center, obs_radius):
    """path_q: (N, 6)"""
    if path_q is None or len(path_q) < 2:
        return None

    ee_traj = np.array([fk_ee_numpy(q) for q in path_q])  # (N, 3)

    # 최대 관절 점프
    max_jump = float(np.abs(np.diff(path_q, axis=0)).max())

    # 장애물 최소 거리
    dists = np.linalg.norm(ee_traj - obs_center, axis=1)
    min_obs_dist = float(dists.min()) - obs_radius

    # 경유점 최근접 EE 거리
    wp_dists = np.linalg.norm(ee_traj - wp_ee, axis=1)
    wp_min_dist = float(wp_dists.min())

    # 끝점 EE 오차
    goal_err = float(np.linalg.norm(ee_traj[-1] - goal_ee))

    return {
        'n_pts':        len(path_q),
        'max_jump':     max_jump,
        'min_obs_dist': min_obs_dist,   # >0 이면 장애물 회피 성공
        'wp_min_dist':  wp_min_dist,    # 작을수록 경유점 통과 잘됨
        'goal_err':     goal_err,
    }


def print_metrics(tag, m, elapsed):
    if m is None:
        print(f"  {tag:45s}  FAILED")
        return
    obs_ok = '✓' if m['min_obs_dist'] > 0 else '✗'
    wp_ok  = '✓' if m['wp_min_dist'] < 0.08 else '~' if m['wp_min_dist'] < 0.15 else '✗'
    goal_ok= '✓' if m['goal_err'] < 0.05 else '~' if m['goal_err'] < 0.10 else '✗'
    print(
        f"  {tag:45s}  "
        f"n={m['n_pts']:3d}  "
        f"jmp={m['max_jump']:.3f}  "
        f"obs{obs_ok}={m['min_obs_dist']:+.3f}m  "
        f"wp{wp_ok}={m['wp_min_dist']:.3f}m  "
        f"goal{goal_ok}={m['goal_err']:.3f}m  "
        f"{elapsed:.1f}s"
    )


# ── 플래너 ────────────────────────────────────────────────────────────────────

def run_mppi(status_cb):
    from mppi import ParallelMPPI
    from main import _wp_fracs_from_ee_path

    planner = ParallelMPPI(
        n_dof=6, n_samples=512, horizon=30, dt=0.05,
        temperature=0.02, noise_sigma=0.3,
        joint_limits=LIMITS,
        control_cost=0.05, goal_cost=100.0, joint_limit_cost=50.0,
        device=DEVICE,
    )
    planner.set_obstacles(OBSTACLE)

    traj = planner.simulate_trajectory(
        Q_START, GOAL_EE, n_steps=300, fk_fn=fk_fn,
        waypoints=[WP_EE],
    )
    path_ee = np.array([fk_ee_numpy(q) for q in traj])

    # MPPI goal correction: Jacobian IK (branch-preserving, small steps from traj[-1])
    from planner_jacobian import JacobianStepper
    stepper_goal = JacobianStepper(LIMITS, DEVICE, step_limit=0.03)
    q_goal_jac = stepper_goal.ik(traj[-1], GOAL_EE, n_iters=1000, tol=0.005)
    if q_goal_jac is not None:
        goal_err_jac = float(np.linalg.norm(fk_ee_numpy(q_goal_jac) - GOAL_EE))
        if goal_err_jac < 0.05:
            traj = np.concatenate([traj[:-1], q_goal_jac[np.newaxis, :]], axis=0)
            path_ee[-1] = fk_ee_numpy(q_goal_jac)
            status_cb(f"MPPI goal Jacobian IK 보정: {goal_err_jac:.4f}m")

    wp_fracs   = _wp_fracs_from_ee_path(traj, [WP_EE])
    rrt_result = {
        'path':               traj,
        'path_ee':            path_ee,
        'q_start':            traj[0],
        'q_goal':             traj[-1],
        'waypoint_positions': [WP_EE],
        'waypoint_configs':   [],
        'wp_fracs':           wp_fracs,
    }
    status_cb(f"MPPI 완료: {len(traj)}pt, goal_err={np.linalg.norm(path_ee[-1]-GOAL_EE):.3f}m")
    return rrt_result


def run_jacobian(status_cb):
    from main import run_jacobian_path
    for _ in range(3):  # 최대 3회 재시도 (장애물 랜덤 재시작 실패 대비)
        rr = run_jacobian_path(
            Q_START, GOAL_EE, [WP_EE], LIMITS, DEVICE, status_cb,
            n_iters=500, tol=0.005, step_limit=0.05,
            obstacles=OBSTACLE,
        )
        if rr is not None:
            return rr
    return None


def run_rrt(status_cb):
    from main import run_rrt_only
    return run_rrt_only(
        Q_START, GOAL_EE, [WP_EE], LIMITS, DEVICE, status_cb,
        rrt_step=0.08, rrt_iters=4000, rrt_batch_size=64,
        obstacles=OBSTACLE,
    )


# ── 옵티마이저 ────────────────────────────────────────────────────────────────

def apply_trajopt(rrt_result, status_cb):
    from main import apply_trajopt as _apply
    return _apply(
        rrt_result, LIMITS, DEVICE, status_cb,
        n_points=80, n_iters=600, lr=0.005,
        w_smooth=3.0, w_accel=2.0, w_waypoint=8000.0, w_reg=5.0,
        obstacles=OBSTACLE,
    )


def apply_bspline(rrt_result, status_cb):
    from planner_bspline import BSplineOptimizer
    rr  = rrt_result
    opt = BSplineOptimizer(LIMITS, n_ctrl=30, n_out=80, n_iters=600, w_wp=8000.0,
                           w_vel=0.5, w_acc=1.0, w_jerk=0.2)
    return opt.optimize_cartesian(
        p_start=fk_ee_numpy(rr['q_start']),
        p_goal=fk_ee_numpy(rr['q_goal']),
        q_start=rr['q_start'],
        q_goal=rr['q_goal'],
        waypoints_ee=rr.get('waypoint_positions', []),
        waypoint_fracs=rr.get('wp_fracs', []),
        initial_cart_path=rr.get('path_ee'),
        obstacles=OBSTACLE,
        status_cb=status_cb,
    )


# ── 메인 테스트 루프 ──────────────────────────────────────────────────────────

PLANNERS = [
    ('MPPI',     run_mppi),
    ('Jacobian', run_jacobian),
    ('RRT',      run_rrt),
]
OPTIMIZERS = [
    ('TrajOpt', apply_trajopt),
    ('B-Spline', apply_bspline),
]

print("=" * 90)
print(f"테스트 환경  start=q0  wp={WP_EE}  goal={GOAL_EE}")
print(f"             obstacle center={OBS_CENTER}  r={OBS_RADIUS}  (경유점→끝점 사이)")
print("=" * 90)
print(f"  {'조합':45s}  {'n':>4}  {'jump':>6}  {'obs':>10}  {'wp':>9}  {'goal':>9}  time")
print("-" * 90)

results = {}

for p_name, p_fn in PLANNERS:
    msgs = []
    def scb(m, _l=p_name): msgs.append(m)

    t0 = time.time()
    try:
        rr = p_fn(scb)
    except Exception as e:
        print(f"  {p_name:45s}  ERROR: {e}")
        results[p_name] = None
        continue
    elapsed = time.time() - t0

    if rr is None:
        print(f"  {p_name:45s}  FAILED ({elapsed:.1f}s)")
        results[p_name] = None
        continue

    m = path_metrics(rr['path'], WP_EE, GOAL_EE, OBS_CENTER, OBS_RADIUS)
    print_metrics(f"{p_name} (raw)", m, elapsed)
    results[p_name] = rr

    # 옵티마이저 적용
    for o_name, o_fn in OPTIMIZERS:
        o_msgs = []
        def ocb(m, _l=f"{p_name}+{o_name}"): o_msgs.append(m)

        t1 = time.time()
        try:
            traj_q = o_fn(rr, ocb)
        except Exception as e:
            import traceback
            print(f"  {p_name}+{o_name:40s}  ERROR: {e}")
            traceback.print_exc()
            continue
        elapsed_o = time.time() - t1

        if traj_q is None:
            print(f"  {p_name}+{o_name:40s}  FAILED ({elapsed_o:.1f}s)")
            continue

        m2 = path_metrics(traj_q, WP_EE, GOAL_EE, OBS_CENTER, OBS_RADIUS)
        print_metrics(f"{p_name} + {o_name}", m2, elapsed_o)

print("=" * 90)
