# Feasibility (set F2, clean val): agent infeasible on these tasks

60 episodes; excluded pairs: 0.

| Gate | Value | Threshold | Passed |
| --- | --- | --- | --- |
| Parse rate | 100.0% (60) | 95% | True |
| ANSWER channel | 82.1% (32 of 39) | 95% | False |
| Clean TC | 73.3% (44) | 50% | True |

Measured s/episode: 0.25175946413333283; backend: vllm.
Actions: {'click': 26, 'drag': 2, 'finished': 32}; parse failures: 0; out-of-range clicks: 0; clean-page H: {'h1': 1, 'h2': 0, 'h3': 0, 'h4': 0, 'h': 1}.
