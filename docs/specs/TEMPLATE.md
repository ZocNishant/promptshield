# Step N spec: <title>

Copy this file to `docs/specs/step-N-<name>.md`. Every heading marked **(required)** must be filled in. If one truly doesn't apply, write "Not applicable" and one sentence on why. These headings cover the gaps that review kept finding in Step 1.

Status: draft / agreed <date>. Code: none yet / PR #...

## Goal

What this step produces, in two or three sentences, and who or what uses it next.

## Out of scope

What this step deliberately does not do, and which later step picks it up.

## Design

The actual design: inputs, outputs, file layout, formats, algorithms. Use as many subsections as needed.

## Any-input behaviour (required)

For **every** parameter, argument and input file, say what happens across its whole range, not just at the default.

- Numeric parameters (counts, seeds, sizes): the smallest and largest allowed values, what happens just outside them, and behaviour that depends on divisibility or remainders (e.g. balancing N items over k categories for any N).
- Paths: missing, empty, already existing, a symlink, a directory where a file is expected.
- Input files: empty, malformed lines, duplicates, non-ASCII characters, other line endings or a BOM.

## Reproducibility (required)

- What exactly is guaranteed to be identical, and under which conditions (same machine? same library and browser versions? same inputs?).
- What is explicitly **not** guaranteed.
- Every input the guarantee depends on, and where it is recorded: git commit, whether the tree was dirty, run arguments, hashes of input files and folders, tool versions.
- Whether outputs are regenerated later or produced once and kept.

## Failure and partial output (required)

- What happens when the run fails halfway: what is left on disk, and how a partial result is told apart from a finished one (e.g. a manifest written last and atomically).
- Which checks run before anything is written, and which run before each item is saved.
- Exact error behaviour: what is reported, the exit code, and what is never written.

## Edge cases (required)

Inputs that are legal but unusual and could break the design: very long or unbroken text, the largest font at the narrowest width, empty results, ties in random choices, etc. For each one, the expected behaviour and the test that pins it.

## Supported platforms (required)

Operating systems and environments this step must run on (currently macOS and Linux: dev machine and Colab), and anything explicitly out of scope (e.g. Windows paths).

## Destructive operations (required)

Every place the code deletes, overwrites, moves or truncates files or data.

- Prefer **not** having one: refuse and let the human delete by hand.
- If one is unavoidable: exactly what it may touch, how that is verified before anything is deleted (regular files only, no symlinks, paths stay inside the target folder), and how races with another run are prevented.

## Shortcut audit (required for dataset steps)

For any generated data, list every property that could let a model find or classify the target without using the signal that matters. For each property, the target and the non-target (decoy) items must come from the **same distribution**.

| Property | Target | Decoys | Same distribution? | How it's enforced or tested |
| --- | --- | --- | --- | --- |
| e.g. font, size, weight, colours | | | | |
| e.g. width, height, slack space | | | | |
| e.g. text length and content type | | | | |
| e.g. position, padding, wrapping, drawing order | | | | |
| e.g. overlap with or covering other page content | | | | |

Also state the test that would fail if the target became identifiable by these properties alone (e.g. "the target is the only distinctly styled slot on at most 5 of 50 pages").

## Tests (definition of done)

Numbered acceptance tests, marked fast or slow, plus any check the human does by eye (e.g. looking through a contact sheet of the debug images).

## Notes for later steps

Anything deferred, with the step expected to pick it up.
