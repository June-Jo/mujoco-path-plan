"""
planner_rrt.py - 관절 공간 RRT-Connect 경로 계획기 (GPU-ready, 장애물 지원)

개선 사항:
  - 사전 할당 numpy 배열: list→array 변환 제거로 _nearest 속도 대폭 향상
  - 장애물 회피: FK 기반 충돌 검사 (obstacles 없으면 제로 오버헤드)
  - plan_multi: 키포인트마다 트리를 동시에 성장시키는 Multi-tree RRT-Connect
"""

import numpy as np


class RRTConnect:
    def __init__(
        self,
        joint_limits: np.ndarray,
        step_size: float = 0.15,
        max_iters: int = 8000,
        goal_bias: float = 0.1,
        connect_thresh: float = 0.05,
        device: str = 'cpu',         # 미래 확장용 (현재 미사용)
    ):
        self.jl         = np.array(joint_limits, dtype=np.float64)
        self.n_dof      = self.jl.shape[0]
        self.step_size      = step_size
        self.max_iters      = max_iters
        self.goal_bias      = goal_bias
        self.connect_thresh = connect_thresh
        self.device         = device
        self._obstacles = []   # list of {'center': np.array(3,), 'radius': float}

    def set_obstacles(self, obstacles):
        """obstacles: list of {'center': np.array(3,), 'radius': float}"""
        self._obstacles = [
            {'center': np.array(o['center'], dtype=np.float64),
             'radius': float(o['radius'])}
            for o in obstacles
        ]

    # ── 내부 유틸 ──────────────────────────────────────────────────────────

    def _in_limits(self, q: np.ndarray) -> bool:
        return bool(np.all(q >= self.jl[:, 0]) and np.all(q <= self.jl[:, 1]))

    def _sample_random(self) -> np.ndarray:
        lo, hi = self.jl[:, 0], self.jl[:, 1]
        return lo + np.random.rand(self.n_dof) * (hi - lo)

    def _nearest(self, nodes: np.ndarray, n: int, q: np.ndarray) -> int:
        """사전 할당 배열의 처음 n행에서 최근접 인덱스 반환.
        nodes[:n] 슬라이스는 새 배열 생성 없는 뷰 → 할당 제로.
        """
        diff  = nodes[:n] - q           # (n, dof), view
        dists = (diff * diff).sum(axis=1)  # (n,), L2² — argmin 불변
        return int(np.argmin(dists))

    def _steer(self, q_from: np.ndarray, q_to: np.ndarray) -> np.ndarray:
        diff = q_to - q_from
        dist = float(np.linalg.norm(diff))
        if dist <= self.step_size:
            return q_to.copy()
        return q_from + (diff / dist) * self.step_size

    def _collides(self, q: np.ndarray) -> bool:
        """장애물이 있을 때만 FK 계산 후 충돌 검사. 장애물 없으면 즉시 False.

        각 링크 세그먼트(선분)와 장애물 구체 사이의 최단거리를 계산한다.
        점 샘플링이 아닌 정확한 선분-구체 거리 계산으로 통과 케이스도 감지한다.
        """
        if not self._obstacles:
            return False
        from robot_fk import fk_body_poses, EE_OFFSET
        poses = fk_body_poses(q)

        # 세그먼트 끝점: [월드원점, link1, link2, ..., link6, EE]
        pts = [np.array([0.0, 0.0, 0.0])]          # 베이스 (월드 원점)
        for i in range(1, 7):
            pts.append(poses[i][:3, 3].copy())
        # EE 위치 추가
        T6 = poses[6]
        ee = (T6 @ np.array([EE_OFFSET[0], EE_OFFSET[1], EE_OFFSET[2], 1.0]))[:3]
        pts.append(ee)

        for obs in self._obstacles:
            c = obs['center']
            r = obs['radius'] + 0.04   # 4 cm safety margin

            for i in range(len(pts) - 1):
                a  = pts[i]
                b  = pts[i + 1]
                ab = b - a
                len2 = float(np.dot(ab, ab))
                if len2 < 1e-10:
                    # 퇴화 세그먼트 → 점 검사
                    if float(np.linalg.norm(a - c)) < r:
                        return True
                    continue
                # 장애물 중심을 세그먼트에 투영 (t ∈ [0,1])
                t = float(np.clip(np.dot(c - a, ab) / len2, 0.0, 1.0))
                closest = a + t * ab
                if float(np.linalg.norm(closest - c)) < r:
                    return True
        return False

    def _edge_collides(self, q_from: np.ndarray, q_to: np.ndarray, n_steps: int = 4) -> bool:
        """q_from → q_to 에지 위의 중간 설정을 n_steps개 샘플링해 충돌 검사.
        엔드포인트는 호출 측에서 별도 검사하므로 여기서는 중간점만 체크.
        """
        for i in range(1, n_steps + 1):
            t = i / (n_steps + 1)
            q_mid = (1.0 - t) * q_from + t * q_to
            if self._collides(q_mid):
                return True
        return False

    def _extend(
        self,
        nodes: np.ndarray, parents: list, n_ref: list,
        q_target: np.ndarray,
    ):
        nearest_idx = self._nearest(nodes, n_ref[0], q_target)
        q_new = self._steer(nodes[nearest_idx], q_target)

        if (not self._in_limits(q_new)
                or self._collides(q_new)
                or self._edge_collides(nodes[nearest_idx], q_new)):
            return 'trapped', None

        idx = n_ref[0]
        nodes[idx] = q_new
        parents.append(nearest_idx)
        n_ref[0] += 1

        if float(np.linalg.norm(q_new - q_target)) < self.connect_thresh:
            return 'reached', idx
        return 'advanced', idx

    def _connect(
        self,
        nodes: np.ndarray, parents: list, n_ref: list,
        q_target: np.ndarray,
    ):
        status, last_idx = 'advanced', None
        while status == 'advanced':
            status, last_idx = self._extend(nodes, parents, n_ref, q_target)
        return status, last_idx

    def _extract_path(
        self,
        nodes_a, parents_a, idx_a,
        nodes_b, parents_b, idx_b,
    ) -> np.ndarray:
        path_a = []
        i = idx_a
        while i != -1:
            path_a.append(nodes_a[i].copy())
            i = parents_a[i]
        path_a.reverse()

        path_b = []
        i = idx_b
        while i != -1:
            path_b.append(nodes_b[i].copy())
            i = parents_b[i]

        full = path_a + (path_b[1:] if path_b else [])
        return np.array(full, dtype=np.float64)

    # ── 공개 메서드 ────────────────────────────────────────────────────────

    def plan(
        self,
        q_start: np.ndarray,
        q_goal:  np.ndarray,
        status_cb=None,
    ) -> np.ndarray | None:
        q_start = np.array(q_start, dtype=np.float64)
        q_goal  = np.array(q_goal,  dtype=np.float64)

        if not self._in_limits(q_start):
            if status_cb: status_cb("RRT 오류: 시작 구성이 관절 한계를 벗어남")
            return None
        if not self._in_limits(q_goal):
            if status_cb: status_cb("RRT 오류: 목표 구성이 관절 한계를 벗어남")
            return None
        if float(np.linalg.norm(q_start - q_goal)) < self.connect_thresh:
            return np.array([q_start, q_goal], dtype=np.float64)

        # 사전 할당: max_iters × 3 (connect가 여러 노드 추가 가능)
        cap = self.max_iters * 3 + 4
        nodes_a = np.empty((cap, self.n_dof), dtype=np.float64)
        nodes_b = np.empty((cap, self.n_dof), dtype=np.float64)
        nodes_a[0] = q_start
        nodes_b[0] = q_goal
        parents_a, parents_b = [-1], [-1]
        n_a, n_b = [1], [1]

        for it in range(self.max_iters):
            if n_a[0] >= cap - 1 or n_b[0] >= cap - 1:
                break

            q_rand = (nodes_b[0].copy() if np.random.rand() < self.goal_bias
                      else self._sample_random())

            status_a, _ = self._extend(nodes_a, parents_a, n_a, q_rand)

            if status_a != 'trapped':
                q_new = nodes_a[n_a[0] - 1]
                status_b, _ = self._connect(nodes_b, parents_b, n_b, q_new)

                if status_b == 'reached':
                    if status_cb:
                        status_cb(f"RRT-Connect 성공 ({it+1}회, "
                                  f"A:{n_a[0]}노드 B:{n_b[0]}노드)")
                    return self._extract_path(
                        nodes_a, parents_a, n_a[0] - 1,
                        nodes_b, parents_b, n_b[0] - 1,
                    )

            nodes_a, nodes_b = nodes_b, nodes_a
            parents_a, parents_b = parents_b, parents_a
            n_a, n_b = n_b, n_a

            if status_cb and (it + 1) % 500 == 0:
                status_cb(f"RRT 반복 {it+1}/{self.max_iters}, "
                          f"노드: {n_a[0]+n_b[0]}")

        if status_cb:
            status_cb(f"RRT-Connect 실패: {self.max_iters}회 초과")
        return None

    def shortcut(self, path: np.ndarray, n_tries: int = 300) -> np.ndarray:
        path = list(path)
        for _ in range(n_tries):
            if len(path) <= 2:
                break
            i = np.random.randint(0, len(path) - 2)
            j = np.random.randint(i + 2, len(path))
            q_i, q_j = path[i], path[j]
            steps = max(2, int(np.linalg.norm(q_j - q_i) / (self.step_size * 0.5)))
            valid = True
            for k in range(1, steps):
                t = k / steps
                q_mid = (1 - t) * q_i + t * q_j
                if not self._in_limits(q_mid) or self._collides(q_mid):
                    valid = False
                    break
            if valid:
                path = path[:i+1] + path[j:]
        return np.array(path, dtype=np.float64)

    # ── Multi-tree RRT-Connect ─────────────────────────────────────────────

    def plan_multi(
        self,
        keypoints: list,
        status_cb=None,
    ) -> np.ndarray | None:
        """
        Multi-tree RRT-Connect: 각 키포인트(시작+경유점+목표)에서 동시에 트리 성장.

        인접 트리 쌍이 모두 연결되면 전체 경로를 추출한다.
        모든 트리가 각 이터레이션에서 동일한 샘플을 활용하므로 단순 순차 계획보다
        샘플 효율이 높다.

        Args:
            keypoints: np.ndarray 리스트 [q_start, q_wp1, ..., q_goal]
            status_cb: 진행 콜백
        Returns:
            연결된 전체 경로 (N, dof) 또는 None
        """
        keypoints = [np.array(k, dtype=np.float64) for k in keypoints]
        K = len(keypoints)

        if K < 2:
            if status_cb: status_cb("plan_multi: 키포인트 2개 이상 필요")
            return None

        for i, kp in enumerate(keypoints):
            if not self._in_limits(kp):
                if status_cb: status_cb(f"RRT 오류: 키포인트 {i}가 관절 한계 초과")
                return None

        cap = self.max_iters * 3 + 4

        # K개 트리 초기화 (각 키포인트를 루트로)
        trees = []
        for kp in keypoints:
            nodes   = np.empty((cap, self.n_dof), dtype=np.float64)
            parents = [-1]
            n_ref   = [1]
            nodes[0] = kp
            trees.append({'nodes': nodes, 'parents': parents, 'n': n_ref})

        # connections[p] = (idx_in_tree[p], idx_in_tree[p+1]) — None이면 미연결
        connections = [None] * (K - 1)

        # 자명 연결 확인
        for p in range(K - 1):
            if float(np.linalg.norm(keypoints[p] - keypoints[p + 1])) < self.connect_thresh:
                connections[p] = (0, 0)

        if all(c is not None for c in connections):
            return self._extract_multi_path(trees, connections)

        for it in range(self.max_iters):
            # 용량 초과 방지
            if any(t['n'][0] >= cap - 2 for t in trees):
                break

            q_rand = self._sample_random()

            for i in range(K):
                # 양쪽 인접 쌍이 이미 연결된 트리는 성장 불필요
                left_done  = (i == 0)     or (connections[i - 1] is not None)
                right_done = (i == K - 1) or (connections[i]     is not None)
                if left_done and right_done:
                    continue

                ta = trees[i]
                status, _ = self._extend(ta['nodes'], ta['parents'], ta['n'], q_rand)
                if status == 'trapped':
                    continue

                idx_a = ta['n'][0] - 1
                q_new = ta['nodes'][idx_a]

                # 왼쪽 이웃 연결 시도: 쌍 p = i-1 는 tree[i-1] → tree[i]
                if i > 0 and connections[i - 1] is None:
                    tb = trees[i - 1]
                    st, idx_b = self._connect(tb['nodes'], tb['parents'], tb['n'], q_new)
                    if st == 'reached':
                        # 경로 방향: tree[i-1](루트=kp[i-1]) → tree[i](루트=kp[i])
                        # _extract_path(ta=tree[i-1], idx_b, tb=tree[i], idx_a)
                        connections[i - 1] = (idx_b, idx_a)

                # 오른쪽 이웃 연결 시도: 쌍 p = i 는 tree[i] → tree[i+1]
                if i < K - 1 and connections[i] is None:
                    tb = trees[i + 1]
                    st, idx_b = self._connect(tb['nodes'], tb['parents'], tb['n'], q_new)
                    if st == 'reached':
                        connections[i] = (idx_a, idx_b)

            if all(c is not None for c in connections):
                total = sum(t['n'][0] for t in trees)
                if status_cb:
                    status_cb(f"Multi-tree RRT 성공 ({it+1}회, "
                              f"트리:{K}개 총 {total}노드)")
                return self._extract_multi_path(trees, connections)

            if status_cb and (it + 1) % 500 == 0:
                n_conn = sum(1 for c in connections if c is not None)
                total  = sum(t['n'][0] for t in trees)
                status_cb(f"Multi-tree RRT {it+1}/{self.max_iters}, "
                          f"연결 {n_conn}/{K-1}, 노드: {total}")

        n_conn = sum(1 for c in connections if c is not None)
        if status_cb:
            status_cb(f"Multi-tree RRT 실패: {n_conn}/{K-1} 구간만 연결됨")
        return None

    def _extract_multi_path(self, trees: list, connections: list) -> np.ndarray:
        """연결된 K개 트리에서 전체 경로를 추출."""
        K = len(trees)
        segments = []

        for p in range(K - 1):
            conn = connections[p]
            if conn is None:
                return None
            idx_a, idx_b = conn
            ta, tb = trees[p], trees[p + 1]
            seg = self._extract_path(
                ta['nodes'], ta['parents'], idx_a,
                tb['nodes'], tb['parents'], idx_b,
            )
            segments.append(seg)

        # 이음새 중복 제거: seg[p]의 마지막 점 == seg[p+1]의 첫 점
        result = segments[0]
        for seg in segments[1:]:
            result = np.concatenate([result, seg[1:]], axis=0)
        return result

    def resample(self, path: np.ndarray, n: int) -> np.ndarray:
        path = np.array(path, dtype=np.float64)
        if len(path) == 1:
            return np.tile(path[0], (n, 1))
        if n == 1:
            return path[:1]
        diffs    = np.diff(path, axis=0)
        seg_lens = np.linalg.norm(diffs, axis=1)
        cum_lens = np.concatenate([[0.0], np.cumsum(seg_lens)])
        total    = cum_lens[-1]
        if total < 1e-12:
            return np.tile(path[0], (n, 1))
        targets  = np.linspace(0.0, total, n)
        out = np.empty((n, path.shape[1]), dtype=np.float64)
        for i, tl in enumerate(targets):
            idx = int(np.searchsorted(cum_lens, tl, side='right')) - 1
            idx = max(0, min(idx, len(path) - 2))
            sl  = cum_lens[idx + 1] - cum_lens[idx]
            t   = 0.0 if sl < 1e-12 else float(np.clip((tl - cum_lens[idx]) / sl, 0, 1))
            out[i] = (1 - t) * path[idx] + t * path[idx + 1]
        return out


# ============================================================
# Task-Space (Cartesian) RRT-Connect
# ============================================================

class TaskSpaceRRTConnect:
    """
    Cartesian 공간에서 동작하는 GPU-Parallel RRT-Connect.

    - 샘플링·nearest·steer: EE Cartesian 위치 (3D)
    - 각 노드: (ee_pos, q_config) 쌍 저장
    - IK: GPU 배치 Jacobian pseudo-inverse — batch_size개 동시 처리
    - 충돌 검사: 관절 공간에서 수행

    병렬화 방식:
      - extend 단계: batch_size개의 random target에 대해 IK를 GPU에서 동시 계산
      - connect 단계: 단일 목표를 향한 순차 extend (구조상 병렬화 불가)
    """

    # M1013 워크스페이스 기본 범위 (m)
    WS_MIN = np.array([-1.3, -1.3, -0.1])
    WS_MAX = np.array([ 1.3,  1.3,  1.6])

    def __init__(
        self,
        joint_limits: np.ndarray,
        step_size: float = 0.05,       # Cartesian step (m)
        max_iters: int = 3000,
        goal_bias: float = 0.1,
        connect_thresh: float = 0.02,  # Cartesian 연결 판정 (m)
        ik_iters: int = 15,            # IK 반복 횟수 (Jacobian, warm-start 기준 3~5 iter)
        ik_tol: float = 0.02,          # IK 수렴 임계값 (m)
        device: str = 'cpu',
        batch_size: int = 64,          # GPU 배치 IK 크기 (extend 단계 병렬 처리)
    ):
        self.jl             = np.array(joint_limits, dtype=np.float64)
        self.step_size      = step_size
        self.max_iters      = max_iters
        self.goal_bias      = goal_bias
        self.connect_thresh = connect_thresh
        self.ik_iters       = ik_iters
        self.ik_tol         = ik_tol
        self.device         = device
        self.batch_size     = batch_size
        self._obstacles     = []

        # 관절 한계 텐서 (GPU IK용, 한 번만 생성)
        import torch
        self._q_min_t = torch.tensor(joint_limits[:, 0], dtype=torch.float32, device=device)
        self._q_max_t = torch.tensor(joint_limits[:, 1], dtype=torch.float32, device=device)

    def set_obstacles(self, obstacles):
        self._obstacles = [
            {'center': np.array(o['center'], dtype=np.float64),
             'radius': float(o['radius'])}
            for o in obstacles
        ]

    # ── 내부 유틸 ──────────────────────────────────────────────

    def _ik_local(self, ee_target: np.ndarray, q_hint: np.ndarray) -> np.ndarray | None:
        """warm-start Jacobian pseudo-inverse IK.

        Adam 대신 J⁺ 반복법 사용:
          dq = J^T (J J^T + λI)^{-1} · err
        0.05m warm-start 기준 보통 3~5 iter 수렴 → Adam 100 iter 대비 10x 이상 빠름.
        """
        from robot_fk import fk_ee_numpy, jacobian_numpy

        q     = q_hint.copy().astype(np.float64)
        q_min = self.jl[:, 0]
        q_max = self.jl[:, 1]
        damp  = 1e-4

        for _ in range(self.ik_iters):
            ee      = fk_ee_numpy(q)
            err_vec = ee_target - ee
            err     = float(np.linalg.norm(err_vec))
            if err < self.ik_tol:
                return q

            J     = jacobian_numpy(q)                              # (3, 6), 6 FK 호출
            JT    = J.T
            J_pinv = JT @ np.linalg.inv(J @ JT + damp * np.eye(3))  # (6, 3)
            dq    = J_pinv @ err_vec                               # (6,)

            # 스텝 크기 제한 (발산 방지)
            norm = float(np.linalg.norm(dq))
            if norm > 0.5:
                dq = dq * (0.5 / norm)

            q = np.clip(q + dq, q_min, q_max)

        err = float(np.linalg.norm(fk_ee_numpy(q) - ee_target))
        return q if err <= self.ik_tol else None

    def _ik_batch(
        self,
        ee_targets: np.ndarray,   # (N, 3)
        q_hints: np.ndarray,      # (N, 6)
    ):
        """
        GPU 배치 Jacobian pseudo-inverse IK.

        N개의 (ee_target, q_hint) 쌍을 GPU에서 동시에 처리.
        kernel launch overhead를 N분의 1로 줄이고 GPU SM을 최대 활용.

        Returns:
            q_results: (N, 6) numpy float64
            valid:     (N,)   numpy bool  — IK 수렴 여부
        """
        import torch
        from robot_fk import fk_ee_batch, jacobian_batch_numerical

        N      = len(ee_targets)
        device = self.device
        damp   = 1e-4

        q       = torch.tensor(q_hints,    dtype=torch.float32, device=device)   # (N, 6)
        targets = torch.tensor(ee_targets, dtype=torch.float32, device=device)   # (N, 3)
        eye3    = torch.eye(3, device=device).unsqueeze(0).expand(N, -1, -1)     # (N, 3, 3)

        with torch.no_grad():
            for _ in range(self.ik_iters):
                ee  = fk_ee_batch(q, device)                            # (N, 3)
                err = targets - ee                                       # (N, 3)

                # 조기 종료: 모든 샘플이 수렴하면 중단
                if float(err.norm(dim=1).max()) < self.ik_tol:
                    break

                J      = jacobian_batch_numerical(q, device)            # (N, 3, 6)
                JT     = J.transpose(1, 2)                              # (N, 6, 3)
                J_pinv = JT @ torch.linalg.inv(J @ JT + damp * eye3)   # (N, 6, 3)

                dq    = (J_pinv @ err.unsqueeze(-1)).squeeze(-1)        # (N, 6)
                norms = dq.norm(dim=1, keepdim=True).clamp(min=1e-8)
                dq    = dq * torch.clamp(0.5 / norms, max=1.0)         # 스텝 제한

                q = (q + dq).clamp(self._q_min_t, self._q_max_t)

            ee_final = fk_ee_batch(q, device)                           # (N, 3)
            errs     = (targets - ee_final).norm(dim=1)                 # (N,)
            valid    = errs < self.ik_tol

        return q.cpu().numpy().astype(np.float64), valid.cpu().numpy()

    def _nearest_batch(
        self,
        ee_nodes: np.ndarray,    # (cap, 3) — 앞 n개만 유효
        n: int,
        ee_targets: np.ndarray,  # (N, 3)
    ) -> np.ndarray:             # (N,) int — nearest node index
        """N개의 target에 대해 벡터화된 최근접 노드 탐색."""
        nodes = ee_nodes[:n]                                            # (n, 3)
        diff  = nodes[np.newaxis] - ee_targets[:, np.newaxis]          # (N, n, 3)
        dists = (diff * diff).sum(axis=2)                              # (N, n)
        return dists.argmin(axis=1).astype(np.int32)                   # (N,)

    def _collides(self, q: np.ndarray) -> bool:
        """관절 구성에서 선분-구체 충돌 검사."""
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
            r = obs['radius'] + 0.04
            for i in range(len(pts) - 1):
                a = pts[i]; b = pts[i + 1]; ab = b - a
                len2 = float(np.dot(ab, ab))
                if len2 < 1e-10:
                    if float(np.linalg.norm(a - c)) < r: return True
                    continue
                t = float(np.clip(np.dot(c - a, ab) / len2, 0.0, 1.0))
                if float(np.linalg.norm(a + t * ab - c)) < r: return True
        return False

    def _sample_cartesian(self) -> np.ndarray:
        return self.WS_MIN + np.random.rand(3) * (self.WS_MAX - self.WS_MIN)

    def _nearest(self, ee_nodes: np.ndarray, n: int, ee_target: np.ndarray) -> int:
        diff  = ee_nodes[:n] - ee_target
        dists = (diff * diff).sum(axis=1)
        return int(np.argmin(dists))

    def _steer(self, ee_from: np.ndarray, ee_to: np.ndarray) -> np.ndarray:
        diff = ee_to - ee_from
        dist = float(np.linalg.norm(diff))
        if dist <= self.step_size:
            return ee_to.copy()
        return ee_from + (diff / dist) * self.step_size

    def _edge_collides(self, q_from: np.ndarray, q_to: np.ndarray, n_steps: int = 2) -> bool:
        """관절 공간 선형 보간 경로의 중간점 n_steps개를 샘플링해 충돌 검사."""
        for i in range(1, n_steps + 1):
            t = i / (n_steps + 1)
            q_mid = (1.0 - t) * q_from + t * q_to
            if self._collides(q_mid):
                return True
        return False

    def _extend(self, ee_nodes, q_nodes, parents, n_ref, ee_target):
        nearest_idx = self._nearest(ee_nodes, n_ref[0], ee_target)
        ee_new = self._steer(ee_nodes[nearest_idx], ee_target)

        q_new = self._ik_local(ee_new, q_nodes[nearest_idx])
        if (q_new is None
                or self._collides(q_new)
                or self._edge_collides(q_nodes[nearest_idx], q_new)):
            return 'trapped', None

        idx = n_ref[0]
        ee_nodes[idx] = ee_new
        q_nodes[idx]  = q_new
        parents.append(nearest_idx)
        n_ref[0] += 1

        if float(np.linalg.norm(ee_new - ee_target)) < self.connect_thresh:
            return 'reached', idx
        return 'advanced', idx

    def _connect(self, ee_nodes, q_nodes, parents, n_ref, ee_target):
        status, last_idx = 'advanced', None
        while status == 'advanced':
            status, last_idx = self._extend(ee_nodes, q_nodes, parents, n_ref, ee_target)
        return status, last_idx

    def _extract_path(self, ee_a, q_a, pa, idx_a, ee_b, q_b, pb, idx_b):
        path_ee, path_q = [], []
        i = idx_a
        while i != -1:
            path_ee.append(ee_a[i].copy())
            path_q.append(q_a[i].copy())
            i = pa[i]
        path_ee.reverse(); path_q.reverse()
        i = idx_b
        while i != -1:
            path_ee.append(ee_b[i].copy())
            path_q.append(q_b[i].copy())
            i = pb[i]
        # 이음새 중복 제거
        return np.array(path_q[:-1]  + path_q[len(path_q)-1:],   dtype=np.float64), \
               np.array(path_ee[:-1] + path_ee[len(path_ee)-1:], dtype=np.float64)

    # ── 공개 메서드 ────────────────────────────────────────────

    def plan(
        self,
        q_start: np.ndarray,
        ee_goal: np.ndarray,
        q_goal_hint: np.ndarray = None,
        status_cb=None,
    ):
        """
        단일 구간 Task-Space RRT-Connect 계획.

        Returns:
            (path_q, path_ee): 각 (N, 6), (N, 3) numpy 배열, 실패 시 (None, None)
        """
        from robot_fk import fk_ee_numpy
        from planner_trajopt import ik_numerical
        ee_start = fk_ee_numpy(q_start)

        # 목표 IK — 400iter + 3 restarts로 robust하게
        q_goal = ik_numerical(
            ee_goal, self.jl, self.device,
            q_init=q_goal_hint if q_goal_hint is not None else q_start,
            n_iters=400,
        )
        if q_goal is None or float(np.linalg.norm(fk_ee_numpy(q_goal) - ee_goal)) > 0.02:
            if status_cb: status_cb("Task-RRT: 목표 IK 실패 (도달 불가능한 위치)")
            return None, None

        if float(np.linalg.norm(ee_start - ee_goal)) < self.connect_thresh:
            return np.array([q_start, q_goal]), np.array([ee_start, ee_goal])

        B   = self.batch_size
        cap = self.max_iters * B + 4    # 배치당 최대 B개 노드 추가
        ee_a = np.empty((cap, 3)); q_a = np.empty((cap, 6))
        ee_b = np.empty((cap, 3)); q_b = np.empty((cap, 6))
        ee_a[0] = ee_start; q_a[0] = q_start
        ee_b[0] = ee_goal;  q_b[0] = q_goal
        pa, pb     = [-1], [-1]
        n_a, n_b   = [1], [1]
        a_is_start = True

        # ── 배치 extend 루프 ──────────────────────────────────────
        # 외부 루프 1회 = batch_size개 IK를 GPU에서 동시에 처리
        total_batches = (self.max_iters + B - 1) // B
        for batch_idx in range(total_batches):
            if n_a[0] >= cap - B - 1 or n_b[0] >= cap - B - 1:
                break

            # ── 1. 배치 샘플링 (batch_size개 EE 목표) ────────────
            rand_vals = np.random.rand(B)
            goal_root = ee_b[0].copy()
            ee_rands  = np.where(
                rand_vals[:, np.newaxis] < self.goal_bias,
                goal_root,
                self.WS_MIN + np.random.rand(B, 3) * (self.WS_MAX - self.WS_MIN),
            )  # (B, 3)

            # ── 2. 배치 nearest + steer (vectorized numpy) ────────
            nearest_idx = self._nearest_batch(ee_a, n_a[0], ee_rands)  # (B,)
            ee_from     = ee_a[nearest_idx]                             # (B, 3)
            diff        = ee_rands - ee_from
            dists       = np.linalg.norm(diff, axis=1, keepdims=True)
            ee_news     = np.where(
                dists <= self.step_size,
                ee_rands,
                ee_from + diff / np.where(dists < 1e-9, 1.0, dists) * self.step_size,
            )  # (B, 3)
            q_hints = q_a[nearest_idx]                                  # (B, 6)

            # ── 3. GPU 배치 IK ────────────────────────────────────
            q_news, valid_mask = self._ik_batch(ee_news, q_hints)       # (B,6), (B,)

            # ── 4. 유효 노드 처리 (충돌 검사 + 트리 추가 + connect) ─
            found = False
            for i in range(B):
                if not valid_mask[i]:
                    continue
                q_new  = q_news[i]
                ee_new = ee_news[i]

                if self._collides(q_new):
                    continue
                if self._obstacles and self._edge_collides(q_a[nearest_idx[i]], q_new):
                    continue

                # 트리 A에 추가
                idx = n_a[0]
                if idx >= cap - 1:
                    break
                ee_a[idx] = ee_new
                q_a[idx]  = q_new
                pa.append(int(nearest_idx[i]))
                n_a[0] += 1

                # 트리 B 연결 시도 (connect는 순차 — 단일 목표로 수렴)
                status_b, _ = self._connect(ee_b, q_b, pb, n_b, ee_new)
                if status_b == 'reached':
                    if status_cb:
                        status_cb(
                            f"Task-Space RRT 성공 (배치 {batch_idx+1}/{total_batches}, "
                            f"A:{n_a[0]} B:{n_b[0]}노드)"
                        )
                    if a_is_start:
                        return self._extract_path(
                            ee_a, q_a, pa, n_a[0] - 1,
                            ee_b, q_b, pb, n_b[0] - 1,
                        )
                    else:
                        path_q, path_ee = self._extract_path(
                            ee_b, q_b, pb, n_b[0] - 1,
                            ee_a, q_a, pa, n_a[0] - 1,
                        )
                        return path_q, path_ee

            if found:
                break

            # ── 5. 트리 교체 (균형 성장) ─────────────────────────
            ee_a, ee_b = ee_b, ee_a
            q_a,  q_b  = q_b,  q_a
            pa,   pb   = pb,   pa
            n_a,  n_b  = n_b,  n_a
            a_is_start = not a_is_start

            if status_cb and (batch_idx + 1) % 20 == 0:
                status_cb(
                    f"Task-RRT 배치 {batch_idx+1}/{total_batches} "
                    f"(~{(batch_idx+1)*B}iter), 노드: {n_a[0]+n_b[0]}"
                )

        if status_cb:
            status_cb(f"Task-Space RRT 실패: {total_batches}배치 ({total_batches*B}iter) 초과")
        return None, None

    def plan_multi(self, ee_keypoints: list, q_start: np.ndarray, status_cb=None):
        """
        경유점이 있을 때 구간별 Task-Space RRT-Connect 병렬 실행.

        1단계: 모든 EE 목표에 IK를 순차(hint chaining)로 미리 풀어 각 구간의
               시작/끝 관절 구성을 확보한다.
        2단계: 각 구간 plan() + shortcut()을 ThreadPoolExecutor로 동시에 실행.
               구간별 로컬 트리·텐서를 사용하므로 스레드 충돌 없음.

        Args:
            ee_keypoints: [ee_wp1, ..., ee_goal] Cartesian 목표 리스트
            q_start:      시작 관절 구성
        Returns:
            (segments_q, segments_ee): 각 구간의 (path_q, path_ee) 리스트
        """
        import threading
        from concurrent.futures import ThreadPoolExecutor, as_completed
        from robot_fk import fk_ee_numpy
        from planner_trajopt import ik_numerical

        n_segs = len(ee_keypoints)
        if n_segs == 0:
            return [], []

        # 단일 구간: ThreadPool 오버헤드 없이 직접 실행
        if n_segs == 1:
            if status_cb: status_cb("Task-RRT 구간 1/1...")
            path_q, path_ee = self.plan(q_start, ee_keypoints[0], status_cb=status_cb)
            if path_q is None:
                return None, None
            path_q  = self.shortcut(path_q, path_ee)
            path_ee = np.array([fk_ee_numpy(q) for q in path_q])
            return [path_q], [path_ee]

        # ── 1단계: IK 사전 계산 (hint chaining) ──────────────────────────────
        if status_cb: status_cb(f"IK 사전 계산 ({n_segs}개 목표)...")
        q_configs = [q_start.copy()]   # q_configs[i] = 구간 i의 시작 관절 구성
        for i, ee_goal in enumerate(ee_keypoints):
            q_g = ik_numerical(
                np.array(ee_goal, dtype=np.float64),
                self.jl, self.device,
                q_init=q_configs[-1],
                n_iters=400,
            )
            if q_g is None or float(np.linalg.norm(fk_ee_numpy(q_g) - np.array(ee_goal))) > 0.02:
                if status_cb: status_cb(f"구간 {i+1} 목표 IK 실패")
                return None, None
            q_configs.append(q_g)
            if status_cb: status_cb(f"IK {i+1}/{n_segs} 완료")

        # ── 2단계: 구간별 병렬 RRT ────────────────────────────────────────────
        if status_cb: status_cb(f"{n_segs}개 구간 병렬 RRT 시작...")

        cb_lock  = threading.Lock()
        results  = [None] * n_segs

        def plan_segment(i):
            path_q, path_ee = self.plan(
                q_configs[i],
                np.array(ee_keypoints[i], dtype=np.float64),
                q_goal_hint=q_configs[i + 1],
                status_cb=None,   # 동시 출력 억제
            )
            if path_q is None:
                return i, None, None
            path_q  = self.shortcut(path_q, path_ee)
            path_ee = np.array([fk_ee_numpy(q) for q in path_q])
            return i, path_q, path_ee

        with ThreadPoolExecutor(max_workers=n_segs) as executor:
            futures = {executor.submit(plan_segment, i): i for i in range(n_segs)}
            n_done = 0
            for future in as_completed(futures):
                i, path_q, path_ee = future.result()
                n_done += 1
                if path_q is None:
                    if status_cb:
                        with cb_lock:
                            status_cb(f"구간 {i+1} RRT 실패")
                    return None, None
                results[i] = (path_q, path_ee)
                if status_cb:
                    with cb_lock:
                        status_cb(f"구간 {i+1}/{n_segs} 완료 ({n_done}/{n_segs})")

        segments_q  = [r[0] for r in results]
        segments_ee = [r[1] for r in results]
        return segments_q, segments_ee

    def shortcut(self, path_q: np.ndarray, path_ee: np.ndarray, n_tries: int = 200) -> np.ndarray:
        """Cartesian 공간 기준 shortcut — 중간점 Cartesian 직선 보간 후 IK + 충돌 검사."""
        path_q  = list(path_q)
        path_ee = list(path_ee)
        n_check = 4  # 중간점 검사 수

        for _ in range(n_tries):
            n = len(path_q)
            if n <= 2:
                break
            i = np.random.randint(0, n - 2)
            j = np.random.randint(i + 2, n)
            valid = True
            for k in range(1, n_check + 1):
                t = k / (n_check + 1)
                ee_mid = (1 - t) * path_ee[i] + t * path_ee[j]
                q_hint = (1 - t) * path_q[i] + t * path_q[j]
                q_mid  = self._ik_local(ee_mid, q_hint)
                if q_mid is None or self._collides(q_mid):
                    valid = False
                    break
            if valid:
                path_q  = path_q[:i+1]  + path_q[j:]
                path_ee = path_ee[:i+1] + path_ee[j:]

        return np.array(path_q, dtype=np.float64)


# ============================================================
# 테스트
# ============================================================
if __name__ == "__main__":
    print("=== RRTConnect 테스트 ===")

    # 두산 M1013 관절 한계 (rad, 근사값)
    limits = np.array([
        [-3.14, 3.14],
        [-1.92, 1.92],
        [-1.22, 3.67],
        [-3.14, 3.14],
        [-1.92, 1.92],
        [-3.14, 3.14],
    ])

    rrt = RRTConnect(limits, step_size=0.15, max_iters=5000)

    q_start = np.zeros(6)
    q_goal  = np.array([1.0, 0.5, 0.3, -0.5, 0.8, 0.2])

    def status_print(s):
        print(f"  [상태] {s}")

    path = rrt.plan(q_start, q_goal, status_cb=status_print)
    if path is not None:
        print(f"경로 발견: {len(path)} 노드")
        path_sc = rrt.shortcut(path)
        print(f"단축 후: {len(path_sc)} 노드")
        path_rs = rrt.resample(path_sc, n=50)
        print(f"재샘플 후: {len(path_rs)} 노드")
    else:
        print("경로 찾기 실패")
