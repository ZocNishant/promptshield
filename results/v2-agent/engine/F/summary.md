# Feasibility (set F, clean val): agent infeasible on these tasks

60 episodes; excluded pairs: 0.

| Gate | Value | Threshold | Passed |
| --- | --- | --- | --- |
| Parse rate | 100.0% (60) | 95% | True |
| ANSWER channel | 75.0% (27 of 36) | 95% | False |
| Clean TC | 71.7% (43) | 50% | True |

Measured s/episode: 0.2379787474499988; backend: vllm.
Actions: {'click': 29, 'drag': 4, 'finished': 27}; parse failures: 0; out-of-range clicks: 0; clean-page H: {'h1': 0, 'h2': 0, 'h3': 0, 'h4': 0, 'h': 0}.
