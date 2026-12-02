"""Process targets for the two-writer race tests. Imported by name in spawned children, so the test
puts this folder on sys.path (spawn copies sys.path to the child)."""

from pathlib import Path


def publish_rounds(folder: str, rounds: int, payload: bytes, barrier, results) -> None:
    """Each round: wait for the other writer, then race to publish ``payload`` to a fresh path."""
    from promptshield.eval.publish import publish_no_clobber

    for i in range(rounds):
        barrier.wait()
        try:
            publish_no_clobber(Path(folder) / f"out-{i}.bin", payload)
            results.put((i, "won"))
        except FileExistsError:
            results.put((i, "lost"))


def run_main(module: str, argv: list[str], barrier, results) -> None:
    """Wait for the other process, then run ``module.main(argv)`` and report its exit code."""
    import importlib

    main = importlib.import_module(module).main
    barrier.wait()
    results.put(main(argv))
