"""Shared CPU-budget policy for an interactive Windows research machine.

Author: Carter Schonwald

Python entry points receive the policy through ``sitecustomize``. Native tools
can be launched through ``phase-cpu-run`` so their process trees inherit the
same affinity and priority. Eight logical CPUs is the normal budget; no project
entry point may request more than twelve.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections.abc import MutableMapping
from ctypes import POINTER, WinDLL, byref, c_size_t, get_last_error
from ctypes.wintypes import BOOL, DWORD, HANDLE
from dataclasses import asdict, dataclass
from typing import Final, Protocol, cast

DEFAULT_CPU_JOBS: Final = 8
MAX_CPU_JOBS: Final = 12
CPU_JOBS_ENVIRONMENT_VARIABLE: Final = "PHASE_CPU_JOBS"
_ORIGINAL_AFFINITY_ENVIRONMENT_VARIABLE: Final = (
    "PHASE_CPU_ORIGINAL_AFFINITY_MASK"
)
_BELOW_NORMAL_PRIORITY_CLASS: Final = 0x0000_4000
_IDLE_PRIORITY_CLASS: Final = 0x0000_0040

_JOB_ENVIRONMENT_VARIABLES: Final = (
    "BLIS_NUM_THREADS",
    "CARGO_BUILD_JOBS",
    "CMAKE_BUILD_PARALLEL_LEVEL",
    "MAX_JOBS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OMP_THREAD_LIMIT",
    "OPENBLAS_NUM_THREADS",
    "POLARS_MAX_THREADS",
    "RAYON_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


class _ForeignFunction(Protocol):
    argtypes: list[object]
    restype: object

    def __call__(self, *arguments: object) -> object: ...


@dataclass(frozen=True)
class AppliedCpuBudget:
    requested_jobs: int
    effective_logical_cpus: int | None
    affinity_mask: int | None
    priority: str | None


def validate_cpu_jobs(value: int, *, label: str = "CPU jobs") -> int:
    if not 1 <= value <= MAX_CPU_JOBS:
        raise ValueError(f"{label} must be between 1 and {MAX_CPU_JOBS}, got {value}")
    return value


def configured_cpu_jobs(
    environment: MutableMapping[str, str] = os.environ,
) -> int:
    raw_value = environment.get(CPU_JOBS_ENVIRONMENT_VARIABLE)
    if raw_value is None:
        jobs = DEFAULT_CPU_JOBS
    else:
        try:
            jobs = int(raw_value)
        except ValueError as error:
            raise ValueError(
                f"{CPU_JOBS_ENVIRONMENT_VARIABLE} must be an integer, got {raw_value!r}"
            ) from error
    jobs = validate_cpu_jobs(jobs)
    environment[CPU_JOBS_ENVIRONMENT_VARIABLE] = str(jobs)
    return jobs


def _cap_integer_environment_variable(
    environment: MutableMapping[str, str],
    name: str,
    ceiling: int,
    *,
    populate_when_absent: bool = True,
) -> None:
    raw_value = environment.get(name)
    if raw_value is None:
        if populate_when_absent:
            environment[name] = str(ceiling)
        return
    try:
        value = int(raw_value)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer, got {raw_value!r}") from error
    if value < 1:
        raise ValueError(f"{name} must be positive, got {value}")
    environment[name] = str(min(value, ceiling))


def apply_cooperative_environment(
    jobs: int,
    environment: MutableMapping[str, str] = os.environ,
) -> None:
    jobs = validate_cpu_jobs(jobs)
    for name in _JOB_ENVIRONMENT_VARIABLES:
        _cap_integer_environment_variable(environment, name, jobs)
    _cap_integer_environment_variable(environment, "UV_CONCURRENT_BUILDS", 1)
    _cap_integer_environment_variable(environment, "UV_CONCURRENT_INSTALLS", jobs)
    # PyTorch already defaults this pool to one on Windows. Preserve that good
    # default, but cap an explicit override inherited from another shell.
    _cap_integer_environment_variable(
        environment,
        "TORCHINDUCTOR_COMPILE_THREADS",
        jobs,
        populate_when_absent=False,
    )


def _foreign_function(
    library: WinDLL,
    name: str,
    argument_types: list[object],
    result_type: object,
) -> _ForeignFunction:
    function = cast(_ForeignFunction, getattr(library, name))
    function.argtypes = argument_types
    function.restype = result_type
    return function


def _raise_last_windows_error(operation: str) -> None:
    error_number = get_last_error()
    raise OSError(error_number, f"{operation} failed")


def _lowest_set_bits(mask: int, count: int) -> int:
    selected = 0
    remaining = mask
    for _ in range(count):
        bit = remaining & -remaining
        if bit == 0:
            break
        selected |= bit
        remaining ^= bit
    return selected


def _apply_windows_process_policy(
    jobs: int,
    environment: MutableMapping[str, str],
) -> tuple[int, int, str]:
    kernel32 = WinDLL("kernel32", use_last_error=True)
    get_current_process = _foreign_function(
        kernel32, "GetCurrentProcess", [], HANDLE
    )
    get_process_affinity_mask = _foreign_function(
        kernel32,
        "GetProcessAffinityMask",
        [HANDLE, POINTER(c_size_t), POINTER(c_size_t)],
        BOOL,
    )
    set_process_affinity_mask = _foreign_function(
        kernel32, "SetProcessAffinityMask", [HANDLE, c_size_t], BOOL
    )
    get_priority_class = _foreign_function(
        kernel32, "GetPriorityClass", [HANDLE], DWORD
    )
    set_priority_class = _foreign_function(
        kernel32, "SetPriorityClass", [HANDLE, DWORD], BOOL
    )

    process = get_current_process()
    process_mask = c_size_t()
    system_mask = c_size_t()
    if not bool(
        get_process_affinity_mask(process, byref(process_mask), byref(system_mask))
    ):
        _raise_last_windows_error("GetProcessAffinityMask")

    original_raw = environment.get(_ORIGINAL_AFFINITY_ENVIRONMENT_VARIABLE)
    if original_raw is None:
        allowed_mask = int(process_mask.value)
        environment[_ORIGINAL_AFFINITY_ENVIRONMENT_VARIABLE] = format(
            allowed_mask, "x"
        )
    else:
        try:
            allowed_mask = int(original_raw, 16) & int(system_mask.value)
        except ValueError as error:
            raise ValueError(
                f"{_ORIGINAL_AFFINITY_ENVIRONMENT_VARIABLE} must be hexadecimal, "
                f"got {original_raw!r}"
            ) from error
    if allowed_mask == 0:
        raise RuntimeError("the inherited Windows CPU-affinity mask is empty")

    effective_jobs = min(jobs, allowed_mask.bit_count())
    selected_mask = _lowest_set_bits(allowed_mask, effective_jobs)
    if selected_mask != int(process_mask.value) and not bool(
        set_process_affinity_mask(process, c_size_t(selected_mask))
    ):
        _raise_last_windows_error("SetProcessAffinityMask")

    raw_priority = int(cast(int, get_priority_class(process)))
    if raw_priority == 0:
        _raise_last_windows_error("GetPriorityClass")
    if raw_priority not in {_IDLE_PRIORITY_CLASS, _BELOW_NORMAL_PRIORITY_CLASS}:
        if not bool(
            set_priority_class(process, DWORD(_BELOW_NORMAL_PRIORITY_CLASS))
        ):
            _raise_last_windows_error("SetPriorityClass")
        priority = "below-normal"
    elif raw_priority == _IDLE_PRIORITY_CLASS:
        priority = "idle"
    else:
        priority = "below-normal"
    return effective_jobs, selected_mask, priority


def apply_current_process_cpu_budget(
    environment: MutableMapping[str, str] = os.environ,
) -> AppliedCpuBudget:
    jobs = configured_cpu_jobs(environment)
    apply_cooperative_environment(jobs, environment)
    if os.name != "nt":
        return AppliedCpuBudget(jobs, None, None, None)
    effective_jobs, affinity_mask, priority = _apply_windows_process_policy(
        jobs, environment
    )
    return AppliedCpuBudget(jobs, effective_jobs, affinity_mask, priority)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a native command under the project CPU budget."
    )
    parser.add_argument("command", nargs=argparse.REMAINDER)
    arguments = parser.parse_args()
    applied = apply_current_process_cpu_budget()
    command = cast(list[str], arguments.command)
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        print(json.dumps(asdict(applied), sort_keys=True))
        return
    completed = subprocess.run(command, check=False)
    raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
