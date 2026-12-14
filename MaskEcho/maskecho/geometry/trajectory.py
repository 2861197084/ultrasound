"""跨帧约束的时间基和整周期轨迹校准。"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass

import torch

from maskecho.geometry.constraints import _AffineBlock
from maskecho.geometry.correction import conjugate_gradient


@dataclass
class TrajectoryCorrectionResult:
    initial: torch.Tensor
    corrected: torch.Tensor
    before: dict
    after: dict
    steps: list


def cardiac_phase_basis(timestamps, phase_frame_indices, *, device=None, dtype=torch.float32):
    """校正量的两段线性时间基；ED₁ 固定为零，ES₁／ED₂ 各保留一个自由场。"""
    times = torch.as_tensor(timestamps, device=device, dtype=dtype)
    indices = torch.as_tensor(phase_frame_indices, device=device)
    if (
        times.ndim != 1
        or indices.shape != (3,)
        or indices.dtype.is_floating_point
        or not torch.isfinite(times).all()
        or not torch.all(times[1:] > times[:-1])
    ):
        raise ValueError("Cardiac basis requires increasing timestamps and three integer phase indices")
    first, es, last = map(int, indices)
    if first != 0 or not 0 < es < last or last != len(times) - 1:
        raise ValueError("Cardiac basis requires full-cycle ED1/ES1/ED2 indices")
    systole = (times - times[first]) / (times[es] - times[first])
    diastole = (times - times[es]) / (times[last] - times[es])
    return torch.stack(
        (
            torch.where(times <= times[es], systole, 1 - diastole),
            torch.where(times <= times[es], torch.zeros_like(diastole), diastole),
        ),
        1,
    )


def mask_anchor_basis(timestamps, mask_frame_indices, *, device=None, dtype=torch.float32):
    """实际标注的分段线性校正基；末锚点后常值延拓，查询帧校正恒为零。"""
    times = torch.as_tensor(timestamps, device=device, dtype=dtype)
    indices = torch.as_tensor(mask_frame_indices, device=device)
    if (
        times.ndim != 1
        or indices.ndim != 1
        or len(indices) < 2
        or indices.dtype.is_floating_point
        or not torch.isfinite(times).all()
        or not torch.all(times[1:] > times[:-1])
    ):
        raise ValueError("Mask interpolation requires increasing timestamps and integer mask indices")
    if indices[0] != 0 or indices[-1] >= len(times) or not torch.all(indices[1:] > indices[:-1]):
        raise ValueError("Mask interpolation requires distinct masks beginning at the query frame")
    columns = []
    for k in range(1, len(indices)):
        left, current = int(indices[k - 1]), int(indices[k])
        rising = ((times - times[left]) / (times[current] - times[left])).clamp_min(0)
        if k + 1 < len(indices):
            right = int(indices[k + 1])
            falling = (1 - (times - times[current]) / (times[right] - times[current])).clamp_min(0)
            columns.append(torch.where(times <= times[current], rising, falling))
        else:
            columns.append(rising.clamp(max=1))
    return torch.stack(columns, 1)


def _expand_time_basis(basis, coefficients):
    return torch.einsum("tk,kchw->tchw", basis, coefficients)


def _reduce_time_basis(basis, fields):
    return torch.einsum("tk,tchw->kchw", basis, fields)


class TrajectoryCorrector:
    """legacy 保留联合动态、独立固定分母；initial 统一固定初始全序列分母。

    block_diagonal 每次 GN 仅删除跨帧 Hessian 块，复用 joint 的全局接受规则。
    其 steps.iterations 为各帧 CG 次数之和，block_cg 保留逐帧收敛信息。
    cardiac_basis 在共享时相系数上求解；anchor_interpolation 将实际标注锚点的
    校正作线性插值，末个标注后保持校正量不变。后者的 steps 记录插值前的求解，
    after 评价插值后的实际目标；图像提议在各时刻仍独立保留。
    """

    def __init__(
        self, gn_steps=3, cg_steps=128, lambda_d=0.01, max_update_px=2.0, cg_rtol=1e-5, normalization="legacy"
    ):
        if gn_steps < 1 or cg_steps < 1 or lambda_d <= 0 or max_update_px <= 0:
            raise ValueError("Positive GN/CG limits, damping and update cap are required")
        if normalization not in ("legacy", "initial"):
            raise ValueError("Normalization must be legacy or initial")
        self.gn_steps, self.cg_steps = gn_steps, cg_steps
        self.lambda_d, self.max_update_px, self.cg_rtol = lambda_d, max_update_px, cg_rtol
        self.normalization = normalization

    def _block_direction(self, blocks, rhs, diagonal, damping):
        # 每个视图只保留一帧的 Jacobian。占位 ED 帧沿用 J/JT 的查询恒等规则，
        # 使每次 CG 仅分配两个网格；原始整段残差和线性化状态不被修改。
        frame_blocks = [[] for _ in rhs]
        for block in blocks:
            for index, frame in enumerate(block.frames):
                if frame == 0:
                    continue
                view = copy(block)
                view.shape = (2, *rhs.shape[1:])
                view.frames = (1,)
                if isinstance(block, _AffineBlock):
                    view.frames = [1]
                    view.residual = block.residual[index : index + 1]
                else:
                    view.gradients = (block.gradients[index],)
                    view.active_frame = None
                frame_blocks[frame].append(view)
        delta, statuses = torch.zeros_like(rhs), []
        for frame in range(1, len(rhs)):
            frame_rhs = torch.stack((torch.zeros_like(rhs[frame]), rhs[frame]))
            frame_diagonal = torch.stack((torch.full_like(diagonal[frame], damping), diagonal[frame]))

            def operator(direction):
                result = damping * direction
                for block in frame_blocks[frame]:
                    block.add_jt_(result, block.j(direction))
                return result

            one, status = conjugate_gradient(operator, frame_rhs, frame_diagonal, self.cg_steps, self.cg_rtol)
            delta[frame] = one[1]
            statuses.append(dict(frame=frame, **status))
        squared_rhs = rhs[1:].square().flatten(1).sum(1)
        residuals = rhs.new_tensor([s["relative_residual"] for s in statuses])
        relative = float(
            (squared_rhs * residuals.square()).sum().sqrt()
            / squared_rhs.sum().sqrt().clamp_min(torch.finfo(rhs.dtype).tiny)
        )
        converged = all(s["converged"] for s in statuses)
        status = dict(
            iterations=sum(s["iterations"] for s in statuses),
            relative_residual=relative,
            converged=converged,
            status=(
                "zero_rhs"
                if all(s["status"] == "zero_rhs" for s in statuses)
                else "converged"
                if converged
                else "iteration_limit"
            ),
            block_cg=statuses,
        )
        return delta, status

    def _basis_direction(self, blocks, rhs, diagonal, damping, basis):
        reduced_rhs = _reduce_time_basis(basis, rhs)
        # 正预条件近似；跨帧项完整保留在精确 BᵀHB 算子中。
        reduced_diagonal = _reduce_time_basis(basis.square(), diagonal)

        def operator(direction):
            lifted = _expand_time_basis(basis, direction)
            result = damping * lifted
            for block in blocks:
                block.add_jt_(result, block.j(lifted))
            return _reduce_time_basis(basis, result)

        return conjugate_gradient(operator, reduced_rhs, reduced_diagonal, self.cg_steps, self.cg_rtol)

    def _solve(
        self,
        initial,
        constraints,
        temporal_links,
        active_frame=None,
        normalizers=None,
        block_diagonal=False,
        time_basis=None,
    ):
        current, statuses = initial.clone(), []
        coefficients = (
            None if time_basis is None else initial.new_zeros(time_basis.shape[1], *initial.shape[1:])
        )
        free = torch.ones_like(initial)
        free[0] = 0
        if active_frame is not None:
            free.zero_()
            free[active_frame] = 1
        damping = self.lambda_d / max(initial[1:].numel(), 1)
        for step in range(self.gn_steps):
            grouped, counts = constraints._linearize(current, temporal_links, active_frame, normalizers)
            blocks = [block for values in grouped.values() for block in values]
            rhs = -damping * (current - initial)
            diagonal = torch.full_like(current, damping)
            for block in blocks:
                block.add_jt_(rhs, -block.scale * block.residual)
                block.add_diagonal_(diagonal)
            rhs *= free
            if time_basis is not None:
                coefficient_delta, status = self._basis_direction(blocks, rhs, diagonal, damping, time_basis)
                delta = _expand_time_basis(time_basis, coefficient_delta)
            elif block_diagonal:
                delta, status = self._block_direction(blocks, rhs, diagonal, damping)
            else:

                def operator(direction):
                    result = damping * direction
                    masked = direction * free
                    for block in blocks:
                        block.add_jt_(result, block.j(masked))
                    return result

                delta, status = conjugate_gradient(operator, rhs, diagonal, self.cg_steps, self.cg_rtol)
            delta *= free
            if (temporal_links and active_frame is None) or time_basis is not None:
                largest = torch.linalg.vector_norm(delta, dim=1).max()
                scale = (self.max_update_px / largest.clamp_min(1e-12)).clamp(max=1)
                if time_basis is not None:
                    coefficient_delta *= scale
                    delta = _expand_time_basis(time_basis, coefficient_delta)
                else:
                    delta *= scale
            else:
                largest = torch.linalg.vector_norm(delta, dim=1).amax(dim=(1, 2))
                delta *= (self.max_update_px / largest.clamp_min(1e-12)).clamp(max=1)[:, None, None, None]
            objective = sum(float((block.scale * block.residual).square().sum()) for block in blocks)
            objective += float(damping * (current - initial).square().sum())
            accepted, chosen = False, 0.0
            for fraction in (1.0, 0.5, 0.25, 0.125, 0.0625):
                if time_basis is None:
                    candidate = current + fraction * delta
                else:
                    candidate_coefficients = coefficients + fraction * coefficient_delta
                    candidate = initial + _expand_time_basis(time_basis, candidate_coefficients)
                next_grouped, next_counts = constraints._linearize(
                    candidate, temporal_links, active_frame, normalizers
                )
                candidate_objective = sum(
                    float((block.scale * block.residual).square().sum())
                    for values in next_grouped.values()
                    for block in values
                )
                candidate_objective += float(damping * (candidate - initial).square().sum())
                lost_observations = {
                    key: counts[key] - next_counts[key] for key in counts if next_counts[key] < counts[key]
                }
                objective_acceptable = candidate_objective <= objective + 1e-10
                if not lost_observations and objective_acceptable:
                    current, accepted, chosen = candidate, True, fraction
                    if time_basis is not None:
                        coefficients = candidate_coefficients
                    break
            status.update(
                step=step,
                frame=active_frame,
                active_observations=counts,
                normalization_counts=counts if normalizers is None else normalizers,
                objective_before=objective,
                objective_after=candidate_objective if accepted else objective,
                accepted=accepted,
                step_scale=chosen,
                update_max_px=float(torch.linalg.vector_norm(delta, dim=1).max()) * chosen,
            )
            if not accepted:
                status.update(
                    rejection_reasons=(["observation_loss"] if lost_observations else [])
                    + ([] if objective_acceptable else ["objective_increase"]),
                    last_trial=dict(
                        step_scale=fraction,
                        objective=candidate_objective,
                        active_observations=next_counts,
                        lost_observations=lost_observations,
                    ),
                )
            statuses.append(status)
            if not accepted or status["status"] == "zero_rhs":
                break
        return current, statuses

    @torch.no_grad()
    def __call__(
        self,
        initial,
        constraints,
        temporal_links=True,
        mode="joint",
        *,
        timestamps=None,
        phase_frame_indices=None,
    ):
        if mode not in (
            "joint",
            "independent",
            "block_diagonal",
            "cardiac_basis",
            "anchor_interpolation",
            "anchor_only",
        ):
            raise ValueError("Unknown trajectory calibration mode")
        if mode == "anchor_only" and (
            self.normalization != "initial" or constraints.weights["temporal"] != 0
        ):
            raise ValueError(
                "Anchor-only calibration requires initial normalization and zero temporal weight"
            )
        initial = initial.detach().clone()
        if not torch.isfinite(initial).all() or initial[0].count_nonzero():
            raise ValueError("Finite proposals with exactly zero ED displacement are required")
        basis = None
        if mode in ("cardiac_basis", "anchor_interpolation"):
            if self.normalization != "initial" or timestamps is None or phase_frame_indices is None:
                raise ValueError(
                    "Phase calibration requires initial normalization, timestamps and phase indices"
                )
            basis = cardiac_phase_basis(
                timestamps, phase_frame_indices, device=initial.device, dtype=initial.dtype
            )
            if len(basis) != len(initial):
                raise ValueError("Phase timestamps must cover all proposal frames")
            if mode == "anchor_interpolation" and tuple(constraints.frames) != tuple(
                map(int, phase_frame_indices)
            ):
                basis = mask_anchor_basis(
                    timestamps, constraints.frames, device=initial.device, dtype=initial.dtype
                )
        # 原逐帧变量无时间边时可分解；共享时间基自身仍连接各时刻。
        temporal_links = bool(temporal_links and constraints.weights["temporal"] > 0)
        normalizers = None
        if self.normalization == "initial":
            _, normalizers = constraints._linearize(initial, temporal_links)
        _, before = constraints.loss(initial, temporal_links, normalizers)
        if mode == "cardiac_basis":
            corrected, steps = self._solve(
                initial, constraints, temporal_links, normalizers=normalizers, time_basis=basis
            )
        elif mode in ("joint", "block_diagonal", "anchor_interpolation") and temporal_links:
            corrected, steps = self._solve(
                initial,
                constraints,
                temporal_links,
                normalizers=normalizers,
                block_diagonal=mode == "block_diagonal",
            )
        else:
            corrected, steps = initial.clone(), []
            if normalizers is None:
                _, normalizers = constraints._linearize(initial, temporal_links)
            # 锚点对照共享同一求解与全序列分母，只改变校正是否传播至未标注帧。
            frames = (
                constraints.frames[1:]
                if mode in ("anchor_interpolation", "anchor_only")
                else range(1, len(initial))
            )
            for frame in frames:
                one, status = self._solve(initial, constraints, temporal_links, frame, normalizers)
                corrected[frame] = one[frame]
                steps.extend(status)
        if mode == "anchor_interpolation":
            indices = torch.as_tensor(constraints.frames, device=initial.device, dtype=torch.long)
            corrected = initial + _expand_time_basis(basis, (corrected - initial)[indices[1:]])
        _, after = constraints.loss(
            corrected, temporal_links, normalizers if self.normalization == "initial" else None
        )
        return TrajectoryCorrectionResult(
            initial,
            corrected.detach(),
            {k: float(v) for k, v in before.items()},
            {k: float(v) for k, v in after.items()},
            steps,
        )
