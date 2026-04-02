"""
robot_fk.py - 두산 M1013 로봇의 해석적 순방향 기구학(FK)
NumPy(단일 쿼리)와 PyTorch(배치/GPU) 두 가지 버전 제공
"""

import numpy as np
import torch

# ============================================================
# 기구학 파라미터 (MuJoCo XML과 동일)
# 각 body의 (위치, 쿼터니언_wxyz) in 부모 프레임
# ============================================================
BODIES = [
    ([0.0, 0.0, 0.1525],   [1.0, 0.0, 0.0, 0.0]),            # link_1
    ([0.0, 0.0345, 0.0],   [0.499898, -0.500102, -0.5, -0.5]),# link_2
    ([0.62, 0.0, 0.0],     [0.707035, 0.0, 0.0, 0.707179]),   # link_3
    ([0.0, -0.559, 0.0],   [0.707035, 0.707179, 0.0, 0.0]),   # link_4
    ([0.0, 0.0, 0.0],      [0.707035, -0.707179, 0.0, 0.0]),  # link_5
    ([0.0, -0.121, 0.0],   [0.707035, 0.707179, 0.0, 0.0]),   # link_6
]

# 엔드 이펙터 오프셋 (link_6 프레임 기준)
EE_OFFSET = np.array([0.0, 0.0, -0.0595])


# ============================================================
# NumPy 유틸리티
# ============================================================

def quat_to_rotmat(q_wxyz: np.ndarray) -> np.ndarray:
    """
    쿼터니언(w, x, y, z)을 3x3 회전 행렬로 변환 (NumPy, 단일 쿼터니언).

    Args:
        q_wxyz: shape (4,), [w, x, y, z] 순서
    Returns:
        R: shape (3, 3) 회전 행렬
    """
    w, x, y, z = q_wxyz
    # 정규화
    n = np.sqrt(w*w + x*x + y*y + z*z)
    w, x, y, z = w/n, x/n, y/n, z/n

    R = np.array([
        [1 - 2*(y*y + z*z),     2*(x*y - w*z),       2*(x*z + w*y)],
        [    2*(x*y + w*z),  1 - 2*(x*x + z*z),       2*(y*z - w*x)],
        [    2*(x*z - w*y),      2*(y*z + w*x),   1 - 2*(x*x + y*y)],
    ], dtype=np.float64)
    return R


def _make_transform(pos: list, q_wxyz: list) -> np.ndarray:
    """
    body의 고정 변환 행렬 T_fixed (4x4) 생성.
    관절 회전 없이 body 위치/자세만 반영.
    """
    T = np.eye(4)
    T[:3, :3] = quat_to_rotmat(np.array(q_wxyz, dtype=np.float64))
    T[:3, 3] = np.array(pos, dtype=np.float64)
    return T


def _rz_numpy(theta: float) -> np.ndarray:
    """Z축 회전 행렬 (4x4, NumPy)."""
    c, s = np.cos(theta), np.sin(theta)
    T = np.eye(4)
    T[0, 0] = c;  T[0, 1] = -s
    T[1, 0] = s;  T[1, 1] =  c
    return T


# ============================================================
# 모듈 로드 시 고정 변환 행렬 사전 계산
# ============================================================
# 각 body의 위치/자세만 담은 4x4 행렬 (관절 회전 제외)
_BODY_FIXED_TRANSFORMS = [_make_transform(pos, q) for pos, q in BODIES]


# ============================================================
# NumPy FK (단일 쿼리)
# ============================================================

def fk_body_poses(q: np.ndarray) -> list:
    """
    NumPy 순방향 기구학: 월드 프레임에서 각 body의 4x4 변환 행렬 반환.

    T_local_i = T_fixed_i @ Rz(q_i)
    T_i = T_{i-1} @ T_local_i

    Args:
        q: shape (6,), 관절 각도 [rad]
    Returns:
        poses: list of 7개 4x4 행렬
               [월드(항등행렬), T_link1, T_link2, ..., T_link6]
    """
    assert len(q) == 6, "관절 각도는 6개여야 합니다."

    poses = [np.eye(4)]  # 월드 프레임 (항등 변환)
    T_world = np.eye(4)

    for i in range(6):
        # T_local = 고정 body 변환 @ Z축 관절 회전
        T_local = _BODY_FIXED_TRANSFORMS[i] @ _rz_numpy(q[i])
        T_world = T_world @ T_local
        poses.append(T_world.copy())

    return poses  # 7개: [I, T1, T2, T3, T4, T5, T6]


def fk_ee_numpy(q: np.ndarray) -> np.ndarray:
    """
    NumPy EE 위치 계산 (단일 쿼리).

    Args:
        q: shape (6,), 관절 각도
    Returns:
        ee_pos: shape (3,), 월드 프레임의 EE 위치
    """
    poses = fk_body_poses(q)
    T6 = poses[6]  # link_6의 변환 행렬
    # EE 오프셋 적용: 동차 좌표로 변환 후 곱
    ee_h = T6 @ np.array([EE_OFFSET[0], EE_OFFSET[1], EE_OFFSET[2], 1.0])
    return ee_h[:3]


def fk_ee_pose_numpy(q: np.ndarray):
    """
    NumPy EE 위치 + 회전 행렬 계산.

    Returns:
        pos: (3,) EE 위치
        R:   (3, 3) EE 회전 행렬 (link_6 프레임 기준)
    """
    poses = fk_body_poses(q)
    T6 = poses[6]
    ee_h = T6 @ np.array([EE_OFFSET[0], EE_OFFSET[1], EE_OFFSET[2], 1.0])
    return ee_h[:3], T6[:3, :3].copy()


# ============================================================
# PyTorch 배치 FK (GPU 사용 가능)
# ============================================================

# body_fixed 텐서 캐시 (dtype, device) → list of (1,4,4) tensors + ee_local (1,4,1)
_BODY_FIXED_CACHE: dict = {}

def _get_body_fixed_cache(dtype: torch.dtype, device: str):
    """body_fixed 텐서를 (dtype, device)별로 캐싱하여 재사용."""
    key = (dtype, device)
    if key not in _BODY_FIXED_CACHE:
        body_fixed = [
            torch.tensor(T, dtype=dtype, device=device).unsqueeze(0)
            for T in _BODY_FIXED_TRANSFORMS
        ]
        ee_local = torch.tensor(
            [EE_OFFSET[0], EE_OFFSET[1], EE_OFFSET[2], 1.0],
            dtype=dtype, device=device,
        ).view(1, 4, 1)
        _BODY_FIXED_CACHE[key] = (body_fixed, ee_local)
    return _BODY_FIXED_CACHE[key]


def _rz_batch_torch(thetas: torch.Tensor) -> torch.Tensor:
    """
    배치 Z축 회전 행렬 생성 (PyTorch).

    Args:
        thetas: shape (N,), 회전 각도 [rad]
    Returns:
        R: shape (N, 4, 4) 동차 변환 행렬
    """
    N = thetas.shape[0]
    c = torch.cos(thetas)  # (N,)
    s = torch.sin(thetas)  # (N,)
    zeros = torch.zeros(N, dtype=thetas.dtype, device=thetas.device)
    ones  = torch.ones(N,  dtype=thetas.dtype, device=thetas.device)

    # 4x4 행렬을 직접 구성
    # [[c, -s, 0, 0],
    #  [s,  c, 0, 0],
    #  [0,  0, 1, 0],
    #  [0,  0, 0, 1]]
    row0 = torch.stack([c,     -s,    zeros, zeros], dim=1)  # (N, 4)
    row1 = torch.stack([s,      c,    zeros, zeros], dim=1)
    row2 = torch.stack([zeros, zeros, ones,  zeros], dim=1)
    row3 = torch.stack([zeros, zeros, zeros, ones],  dim=1)

    R = torch.stack([row0, row1, row2, row3], dim=1)  # (N, 4, 4)
    return R


def fk_ee_batch(q: torch.Tensor, device: str = 'cuda') -> torch.Tensor:
    """
    PyTorch 배치 순방향 기구학: EE 위치 계산.

    전체 롤아웃을 GPU에서 행렬 곱으로 계산하여 속도 극대화.

    Args:
        q: shape (N, 6), 배치 관절 각도
        device: 'cuda' 또는 'cpu'
    Returns:
        ee_pos: shape (N, 3), 월드 프레임의 EE 위치
    """
    q = q.to(device)
    N = q.shape[0]
    dtype = q.dtype

    body_fixed, ee_local = _get_body_fixed_cache(dtype, device)

    # 월드 변환 초기화: 항등 행렬 (N, 4, 4)
    T_world = torch.eye(4, dtype=dtype, device=device).unsqueeze(0).expand(N, -1, -1).clone()

    for i in range(6):
        Rz = _rz_batch_torch(q[:, i])                              # (N, 4, 4)
        T_local = torch.bmm(body_fixed[i].expand(N, -1, -1), Rz)  # (N, 4, 4)
        T_world = torch.bmm(T_world, T_local)

    ee_h = torch.bmm(T_world, ee_local.expand(N, -1, -1))  # (N, 4, 1)
    return ee_h[:, :3, 0]  # (N, 3)


def fk_ee_pose_batch(q: torch.Tensor, device: str = 'cuda'):
    """
    PyTorch 배치 FK: EE 위치 + 회전 행렬 반환.

    Returns:
        pos: (N, 3) EE 위치
        R:   (N, 3, 3) EE 회전 행렬
    """
    q = q.to(device)
    N = q.shape[0]
    dtype = q.dtype

    body_fixed, ee_local = _get_body_fixed_cache(dtype, device)
    T_world = torch.eye(4, dtype=dtype, device=device).unsqueeze(0).expand(N, -1, -1).clone()

    for i in range(6):
        Rz = _rz_batch_torch(q[:, i])
        T_local = torch.bmm(body_fixed[i].expand(N, -1, -1), Rz)
        T_world = torch.bmm(T_world, T_local)

    ee_h = torch.bmm(T_world, ee_local.expand(N, -1, -1))
    pos = ee_h[:, :3, 0]       # (N, 3)
    R   = T_world[:, :3, :3]   # (N, 3, 3)
    return pos, R


# ============================================================
# 야코비안 (수치 미분)
# ============================================================

def jacobian_numpy(q: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """수치적 포지션 야코비안 (3×6, NumPy).

    J_ij = d(EE_i) / d(q_j)
    """
    ee0 = fk_ee_numpy(q)
    J = np.zeros((3, 6), dtype=np.float64)
    for j in range(6):
        dq = q.copy()
        dq[j] += eps
        J[:, j] = (fk_ee_numpy(dq) - ee0) / eps
    return J


def jacobian_full_numpy(q: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """수치적 전체 기하학적 야코비안 (6×6, NumPy).

    상위 3행: 위치 야코비안 (d pos / d q_j)
    하위 3행: 각속도 야코비안 (ω per unit q_j_dot)

    Returns:
        J: (6, 6) 야코비안 행렬
    """
    pos0, R0 = fk_ee_pose_numpy(q)
    J = np.zeros((6, 6), dtype=np.float64)
    for j in range(6):
        dq = q.copy()
        dq[j] += eps
        pos_p, R_p = fk_ee_pose_numpy(dq)
        # 위치 열
        J[:3, j] = (pos_p - pos0) / eps
        # 회전 열: R_rel ≈ I + eps * skew(ω_j)
        R_rel = R_p @ R0.T
        skew = (R_rel - R_rel.T) / 2   # skew(ω_j) * eps
        J[3, j] = skew[2, 1] / eps     # ωx
        J[4, j] = skew[0, 2] / eps     # ωy
        J[5, j] = skew[1, 0] / eps     # ωz
    return J


def jacobian_batch_numerical(
    q_batch: torch.Tensor,
    device: str,
    eps: float = 1e-5,
    return_ee: bool = False,
):
    """배치 수치 야코비안.

    Mega-batch FK 1회 호출로 모든 perturbation을 처리.

    Args:
        q_batch:   (N, 6) 배치 관절 각도
        device:    'cuda' 또는 'cpu'
        eps:       수치 미분 간격 (rad)
        return_ee: True이면 (J, ee0) 반환, False이면 J만 반환
    Returns:
        J:   (N, 3, 6) 포지션 야코비안
        ee0: (N, 3) 기본 EE 위치 (return_ee=True일 때만)
    """
    q_batch = q_batch.to(device)
    N = q_batch.shape[0]
    dtype = q_batch.dtype

    # Mega-batch: [q_base, q+eps*e0, ..., q+eps*e5] → (N*7, 6)
    # FK 커널을 1회 호출로 묶어 launch 오버헤드 최소화
    eps_mask = torch.eye(6, dtype=dtype, device=device) * eps  # (6, 6)
    q_perturbed = q_batch.unsqueeze(1) + eps_mask.unsqueeze(0)  # (N, 6, 6)
    q_mega = torch.cat([q_batch, q_perturbed.reshape(N * 6, 6)], dim=0)  # (N*7, 6)

    ee_mega = fk_ee_batch(q_mega, device)        # (N*7, 3)
    ee0  = ee_mega[:N]                           # (N, 3)
    ee_p = ee_mega[N:].reshape(N, 6, 3)          # (N, 6, 3)

    J = (ee_p - ee0.unsqueeze(1)) / eps          # (N, 6, 3)
    J_out = J.transpose(1, 2)                   # (N, 3, 6)
    if return_ee:
        return J_out, ee0
    return J_out


# ============================================================
# 테스트
# ============================================================
if __name__ == "__main__":
    print("=== FK 테스트 ===")

    # 영점 자세 테스트
    q_zero = np.zeros(6)
    poses_zero = fk_body_poses(q_zero)
    ee_zero = fk_ee_numpy(q_zero)

    print(f"영점 자세 EE 위치 (NumPy): {ee_zero}")
    print(f"link_6 변환 행렬:\n{poses_zero[6]}")

    # 배치 테스트 (PyTorch)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n사용 디바이스: {device}")

    q_batch = torch.zeros(4, 6, device=device)
    q_batch[1, 0] = np.pi / 4   # joint_1 = 45도
    q_batch[2, 1] = np.pi / 6   # joint_2 = 30도
    q_batch[3, 2] = np.pi / 3   # joint_3 = 60도

    ee_batch = fk_ee_batch(q_batch, device=device)
    print(f"\n배치 EE 위치 (PyTorch):\n{ee_batch.cpu().numpy()}")

    # NumPy vs PyTorch 일치 확인
    for i in range(4):
        q_np = q_batch[i].cpu().numpy()
        ee_np = fk_ee_numpy(q_np)
        ee_pt = ee_batch[i].cpu().numpy()
        diff = np.linalg.norm(ee_np - ee_pt)
        print(f"  샘플 {i}: NumPy={ee_np}, PyTorch={ee_pt}, 차이={diff:.2e}")
