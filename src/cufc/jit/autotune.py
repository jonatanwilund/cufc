"""Compile-time GPU kernel auto-tuner with spill filtering and persistent disk caching."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy.typing as npt
import ufl

from cufc.codegen.cuda_emitter import ScalarTypeName
from cufc.frontend.ufl_analysis import FormMode, analyze_form
from cufc.ir.gpu_ir import KernelIR, lower_integral_to_ir
from cufc.ir.sum_factorization import plan_sum_factorization
from cufc.jit.introspection import DeviceInfo, get_device_info
from cufc.jit.nvrtc_backend import CompileOptions, _write_bytes_atomic, default_cache_dir
from cufc.optimize.strategy import ExecutionStrategy, select_launch_plan
from cufc.profiling.telemetry import ProfileReport, benchmark_operator
from cufc.runtime.mesh_gpu import MeshGPU
from cufc.runtime.operator import MatrixFreeOperator, compile_form


@dataclass(frozen=True, slots=True)
class TuneConfig:
    """Single tunable launch/register configuration candidate."""

    cells_per_block: int | None = None
    min_blocks_per_sm: int = 2
    max_regs_32bit: int = 64
    max_register_count: int | None = None
    strategy: str | None = None
    subwarp_size: int | None = None


@dataclass(frozen=True, slots=True)
class TuneTrial:
    """Outcome of compiling and benchmarking one ``TuneConfig`` candidate."""

    config: TuneConfig
    report: ProfileReport | None
    skipped_reason: str | None = None


@dataclass(slots=True)
class TuneResult:
    """Result of ``autotune_form()`` containing the winning operator and trial leaderboard."""

    best_operator: MatrixFreeOperator
    best_config: TuneConfig
    best_report: ProfileReport
    trials: tuple[TuneTrial, ...]
    from_cache: bool
    cache_key: str

    def summary(self) -> str:
        """Format a compact leaderboard of all benchmarked auto-tuner trials."""
        lines = [
            f"Auto-tune '{self.best_operator.ir.name}' "
            f"(sm_{self.best_report.arch}, {self.best_report.scalar_type}, "
            f"cached={self.from_cache}):",
            f"  Winner: {self.best_config} -> {self.best_report.gdofs_per_sec:.3f} GDOFs/s "
            f"({self.best_report.median_us:.1f} us, "
            f"regs={self.best_report.kernel_stats.num_regs}, "
            f"local={self.best_report.kernel_stats.local_size_bytes}B)",
        ]
        for t in self.trials:
            if t.report is None:
                lines.append(f"    [skip] {t.config}: {t.skipped_reason}")
            else:
                ks = t.report.kernel_stats
                spill = " SPILL" if ks.has_register_spills else ""
                lines.append(
                    f"    [ok]   K={t.report.cells_per_block:<3d} "
                    f"minB={t.config.min_blocks_per_sm} "
                    f"cap={str(t.config.max_register_count):<4s} | "
                    f"regs={ks.num_regs:<3d} local={ks.local_size_bytes:<4d}B{spill} "
                    f"occ={ks.theoretical_occupancy * 100.0:4.1f}% | "
                    f"{t.report.median_us:7.1f} us | {t.report.gdofs_per_sec:6.3f} GDOFs/s"
                )
        return "\n".join(lines)


def _compute_tune_key(
    ir: KernelIR,
    scalar_type: ScalarTypeName,
    arch: str,
) -> str:
    graph_sig = [
        (int(n.op), n.args, n.value, repr(n.meta)) for n in ir.qpoint_graph.nodes
    ]
    payload = {
        "name": ir.name,
        "mode": ir.mode,
        "cell_type": ir.cell_type.name,
        "degree": ir.test_table.degree,
        "block_size": ir.test_table.block_size,
        "q_deg": ir.quadrature.degree,
        "q_rule": ir.quadrature.rule_name,
        "scalar_type": scalar_type,
        "arch": arch,
        "graph": graph_sig,
        "roots": ir.output_roots,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _generate_candidate_configs(
    ir: KernelIR,
    dev_info: DeviceInfo,
    scalar_type: ScalarTypeName,
) -> list[TuneConfig]:
    """Build a pruned, architecture-aware search space for ``ir``."""
    scalar_bits = 32 if scalar_type == "float32" else 64
    plan = select_launch_plan(ir, scalar_bits=scalar_bits, device_info=dev_info)
    sf = plan_sum_factorization(ir)

    candidates: list[TuneConfig] = []
    if sf is not None:
        tpc = sf.threads_per_cell
        # Prune K values that exceed 256 threads/block
        k_choices = [k for k in (1, 2, 4, 8) if k * tpc <= 256]
        if not k_choices:
            k_choices = [1]
        for k in k_choices:
            for min_b in (1, 2):
                candidates.append(
                    TuneConfig(cells_per_block=k, min_blocks_per_sm=min_b, max_regs_32bit=64)
                )
        # Also test one explicit register-capped variant for the middle K
        mid_k = k_choices[len(k_choices) // 2]
        candidates.append(
            TuneConfig(
                cells_per_block=mid_k,
                min_blocks_per_sm=2,
                max_regs_32bit=64,
                max_register_count=64,
            )
        )
    elif plan.strategy in (
        ExecutionStrategy.ONE_THREAD_PER_CELL,
        ExecutionStrategy.WARP_PER_CELL,
    ):
        # Race 1-thread/cell vs. sub-warp cooperative execution empirically on simplices
        for block_sz in (64, 128, 256):
            candidates.append(
                TuneConfig(
                    cells_per_block=block_sz,
                    min_blocks_per_sm=2,
                    strategy=ExecutionStrategy.ONE_THREAD_PER_CELL.value,
                )
            )
        n_q = ir.quadrature.num_points
        n_dofs = ir.test_table.scalar_num_dofs
        sw_default = plan.block_dim[0] if plan.strategy == ExecutionStrategy.WARP_PER_CELL else 8
        sw_sizes = {sw_default}
        for s in (4, 8, 16, 32):
            if s >= max(n_q, n_dofs):
                sw_sizes.add(s)
                break
        for sw in sorted(sw_sizes):
            for k in (max(1, 64 // sw), max(1, 128 // sw)):
                if k * sw <= 256:
                    candidates.append(
                        TuneConfig(
                            cells_per_block=k,
                            min_blocks_per_sm=2,
                            strategy=ExecutionStrategy.WARP_PER_CELL.value,
                            subwarp_size=sw,
                        )
                    )
    else:
        for min_b in (1, 2):
            candidates.append(TuneConfig(cells_per_block=1, min_blocks_per_sm=min_b))

    # Deduplicate preserving order
    return list(dict.fromkeys(candidates))


def autotune_form(
    form: ufl.Form,
    mesh: MeshGPU,
    *,
    mode: FormMode = "action",
    action_coefficient: ufl.Coefficient | None = None,
    scalar_type: ScalarTypeName | None = None,
    configs: list[TuneConfig] | None = None,
    warmup: int = 2,
    repeats: int = 10,
    reject_spills: bool = True,
    use_cache: bool = True,
    cache_dir: Path | None = None,
    coeff_arrays: dict[int, npt.NDArray[Any]] | None = None,
    constants: npt.NDArray[Any] | list[float] | None = None,
    kernel_name: str | None = None,
) -> TuneResult:
    """Auto-tune CUDA launch & register parameters for ``form`` on ``mesh``.

    Evaluates candidate ``TuneConfig`` variants, prioritizes zero-spill kernels
    (``local_size_bytes == 0``), selects the highest-throughput (lowest median GPU time)
    configuration, and persists the winner in ``~/.cache/cufc/autotune/``.
    """
    stype: ScalarTypeName = scalar_type if scalar_type is not None else mesh.scalar_type
    scalar_bits = 32 if stype == "float32" else 64
    dev_info = get_device_info(mesh.device_id)

    spec = analyze_form(form, mode=mode, action_coefficient=action_coefficient)
    ir = lower_integral_to_ir(spec, name=kernel_name, scalar_bytes=scalar_bits // 8)
    tune_key = _compute_tune_key(ir, stype, dev_info.arch)

    root = cache_dir if cache_dir is not None else default_cache_dir()
    tune_file = root / "autotune" / f"sm_{dev_info.arch}" / f"{tune_key[:16]}.json"

    if use_cache and tune_file.is_file():
        saved = json.loads(tune_file.read_text(encoding="utf-8"))
        best_cfg = TuneConfig(**saved["best_config"])
        copts = CompileOptions(
            max_register_count=best_cfg.max_register_count,
            cache_dir=root,
            use_cache=True,
        )
        best_op = compile_form(
            form,
            mode=mode,
            action_coefficient=action_coefficient,
            scalar_type=stype,
            device_id=mesh.device_id,
            max_regs_32bit=best_cfg.max_regs_32bit,
            cells_per_block=best_cfg.cells_per_block,
            min_blocks_per_sm=best_cfg.min_blocks_per_sm,
            strategy=(
                ExecutionStrategy(best_cfg.strategy) if best_cfg.strategy is not None else None
            ),
            subwarp_size=best_cfg.subwarp_size,
            compile_options=copts,
            warn_on_spills=False,
            kernel_name=kernel_name,
        )
        report = benchmark_operator(
            best_op,
            mesh,
            warmup=warmup,
            repeats=repeats,
            coeff_arrays=coeff_arrays,
            constants=constants,
        )
        return TuneResult(
            best_operator=best_op,
            best_config=best_cfg,
            best_report=report,
            trials=(TuneTrial(config=best_cfg, report=report),),
            from_cache=True,
            cache_key=tune_key,
        )

    search_space = (
        configs
        if configs is not None
        else _generate_candidate_configs(ir, dev_info, stype)
    )

    trials: list[TuneTrial] = []
    valid_runs: list[tuple[TuneConfig, MatrixFreeOperator, ProfileReport]] = []

    for cfg in search_space:
        copts = CompileOptions(
            max_register_count=cfg.max_register_count,
            cache_dir=root,
            use_cache=True,
        )
        try:
            op = compile_form(
                form,
                mode=mode,
                action_coefficient=action_coefficient,
                scalar_type=stype,
                device_id=mesh.device_id,
                max_regs_32bit=cfg.max_regs_32bit,
                cells_per_block=cfg.cells_per_block,
                min_blocks_per_sm=cfg.min_blocks_per_sm,
                strategy=ExecutionStrategy(cfg.strategy) if cfg.strategy is not None else None,
                subwarp_size=cfg.subwarp_size,
                compile_options=copts,
                warn_on_spills=False,
                kernel_name=kernel_name,
            )
            if op.compiled.stats.shared_size_bytes > dev_info.max_shared_memory_per_block:
                trials.append(TuneTrial(cfg, None, "exceeds shared memory per block"))
                continue
            rep = benchmark_operator(
                op,
                mesh,
                warmup=warmup,
                repeats=repeats,
                coeff_arrays=coeff_arrays,
                constants=constants,
            )
        except Exception as exc:
            trials.append(TuneTrial(cfg, None, str(exc)))
            continue

        trials.append(TuneTrial(cfg, rep))
        valid_runs.append((cfg, op, rep))

    if not valid_runs:
        reasons = "; ".join(f"{t.config}: {t.skipped_reason}" for t in trials)
        raise RuntimeError(f"All auto-tune candidates failed for '{ir.name}': {reasons}")

    # Prefer zero-spill candidates if any exist and reject_spills=True
    pool = valid_runs
    if reject_spills:
        spill_free = [r for r in valid_runs if not r[2].kernel_stats.has_register_spills]
        if spill_free:
            pool = spill_free

    best_cfg, best_op, best_rep = min(pool, key=lambda item: item[2].median_us)

    if use_cache:
        record = {
            "cache_key": tune_key,
            "arch": dev_info.arch,
            "scalar_type": stype,
            "best_config": asdict(best_cfg),
            "median_us": best_rep.median_us,
            "gdofs_per_sec": best_rep.gdofs_per_sec,
        }
        _write_bytes_atomic(tune_file, json.dumps(record, indent=2).encode("utf-8"))

    return TuneResult(
        best_operator=best_op,
        best_config=best_cfg,
        best_report=best_rep,
        trials=tuple(trials),
        from_cache=False,
        cache_key=tune_key,
    )
