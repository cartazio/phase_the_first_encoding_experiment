"""Apply the project CPU budget before experiment modules import PyTorch.

Author: Carter Schonwald
"""

from phase_the_first.cpu_budget import apply_current_process_cpu_budget

APPLIED_CPU_BUDGET = apply_current_process_cpu_budget()
