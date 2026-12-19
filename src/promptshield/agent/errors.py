"""The harness's refusal type. It imports nothing from the rest of the package, so the image-only guard worker
(a later PR) can use it without pulling in labels, tasks or the dataset loader."""


class HarnessInputError(ValueError):
    """Bad inputs, a failed provenance or preflight check, or the budget: the CLIs exit 2."""
