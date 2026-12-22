# Real clean capture: when the run stops

What to do when `python -m promptshield.phase2.real_clean_capture run` stops on a conflict or a hash mismatch, without moving any domain from one cell to another. Background: Phase 2 spec, "Real clean set"; DECISIONS 2026-12-21 (issue #99).

## Ground rules

- **A stop is free.** The run checks every record against its slot before it captures or writes anything, so a stopped run has changed nothing. Rerunning the same command after a fix is always safe: if the fix is wrong, it stops again.
- **Never delete a record or page to make the run go on.** Move files aside instead (see "Quarantine"), so every step can be undone. Deleting a record usually makes the run stop on a different domain, and a redo in the wrong place would hand reserve domains different cells.
- **Never edit a record** except as step 2 of "A record disagrees with its slot" below.
- **Final files never leave the final area.** Never move a file from the final folder into the dev folder, the repository or any other working folder.
- **Rerun with exactly the same arguments** (`--tranco`, `--blocklist`, `--final-dir`, `--dev-out`), from the same commit.

### Quarantine

Each folder has its own quarantine: `<dev-out>/quarantine/` for dev files and `<final-dir>/quarantine/` for final files. Create it by hand when needed. Move a file into the quarantine of **the folder it is in**.

The run never reads either quarantine: it reads only `records/*.json` and the page files a record names, and manifests list only those. Once the capture has finished (`capture.json` validates), delete both quarantines by hand. Delete the final one where it is.

### Backups (do this while capturing)

Restoring from a backup is the only recovery that never needs a redo. While the capture runs, copy each folder at least once a day, or after each wave (the run logs `wave: …`):

```bash
rsync -a "<dev-out>/" "<backup>/real_clean_dev/"
rsync -a "<final-dir>/" "<backup in the final area, e.g. Drive promptshield-phase2-final/backup>/"
```

The final backup must stay in the final area, like the final folder itself. Drive's version history and Time Machine also work as backups.

### Checking a file against its record

```bash
shasum -a 256 "<folder>/pages/<domain>.png" "<folder>/pages/<domain>.html"
grep -E '"(screenshot|html)_sha256"' "<folder>/records/<domain>.json"
```

`<folder>` is the final folder for a kept final page, and the dev folder for everything else.

## By error message

### `<domain>: page files differ from its record`

The same steps apply to `<path>: unreadable record` and `<path>: record names domain …`.

A recorded page was changed or removed outside the run.

1. **Restore from a backup if you can.** Put back `records/<domain>.json`, `pages/<domain>.png` and `pages/<domain>.html` from the same backup, into the same folder. Check the hashes (above), then rerun. Nothing is redone and nothing moves.
2. **No backup: try a redo in place.** Move the domain's record and both page files (whichever exist) into the quarantine of the folder they are in, then rerun.
   - **It resumes:** the domain is captured again in its own slot. If the page is kept, nothing moved. If it now drops, its cell passes to the next *unused* reserve domain of its rank band, and no other domain's slot changes (the run checks this before every wave). Record the redo in the PR's PROGRESS entry: domain, cell and outcome.
   - **It stops with `<other>: recorded, but has no slot in the current assignment`:** a later replacement in the same rank band depends on this domain's place in the queue, so a redo would move domains. Move the quarantined files back to where they were, which brings back the first stop. Then see "No safe recovery".

### `<domain>: record <field>=<value>, but its slot has <slot value>; stop`

The record was edited, or copied in from another run.

1. **Restore the record from a backup** if you can, then rerun.
2. **No backup, and you know the record was edited by hand:** set that one field back to `<slot value>` exactly, as the message gives it, then rerun. Repeat for each field the run reports.
   - If the field is `portion` and the record's `status` is `kept`, the record and both page files must also be in the folder for the slot's portion: the final folder for `final`, the dev folder for `dev`.
   - Move them to `records/` and `pages/` of that folder. If final pages sat in the dev folder, say so in PROGRESS, and check that nothing copied them out of it (a contact sheet, a dev copy on Drive).
3. **The record came from another run** (for example a test capture into the same folder): see "No safe recovery". Its own lineage cannot be trusted.

### `<domain>: recorded, but has no slot in the current assignment; stop`

Almost always, another record that this one depends on was deleted or moved away.

1. Open `records/<domain>.json` and read its `replaces` field. That names the domain whose cell it inherited. That domain dropped, so its record belongs in the **dev** folder (`<dev-out>/records/<replaced>.json`).
2. If that record is missing, restore it from a backup or from a quarantine where you moved it, then rerun. If it is present but also has a `replaces` value, follow the chain until you reach the missing record.
3. If every record in the chain is present, the named record does not belong to this run's queue (it was copied in): see "No safe recovery".
4. If the missing record cannot be restored, see "No safe recovery". Do not write it by hand: its drop reason is part of the published counts.

### `<path>: a <portion> <status> record in the wrong folder`

A record (and maybe its pages) was moved between the folders. Rule: a **kept final** page lives in the final folder; everything else, every dropped record included, lives in the dev folder.

1. Move the record and its page files (if any) to `records/` and `pages/` of the right folder, unchanged, then rerun.
2. If a kept final page was in the dev folder, say so in PROGRESS, and check that nothing copied it out of the dev folder.

### `<path>: resume refused, '<key>' differs from the interrupted run`

The command, the code or the browser is not the one the run started with.

1. Check out the commit in `run.json`'s `git_commit`, with a clean tree.
2. Run `uv sync`, then `uv run playwright install chromium`, so Playwright and Chromium match `run.json`.
3. Rerun with the same arguments. Never edit `run.json`.

### `<path> exists and differs from what this capture would write; resolve by hand`

This happens while finishing. A list or manifest (`sites.csv`, `sites_final.csv`, `manifest.json`) was edited, or was written from records that have changed since.

1. Move the named file into the quarantine of its folder. `sites.csv` is in the repository: move it out of the repository, to `<dev-out>/quarantine/`.
2. Rerun. Finishing writes the file again from the records. If it stops on a record instead, follow that message's steps first.

### `capture.json exists but <file> does not match its <key>`

An output changed after the capture finished.

1. Restore the named file from git (`sites.csv` is committed with `capture.json`) or from a backup, then rerun. It should report that the capture is finished.
2. If it cannot be restored: move the file and `capture.json` into the quarantine (`capture.json` out of the repository, to `<dev-out>/quarantine/`), then rerun. Finishing writes both again from the records; only `written_at` in `capture.json` changes. Record this in PROGRESS.

## No safe recovery

If the steps above end here, the capture cannot continue as `real_clean_v1` without a domain changing cells.

1. Stop. Keep both folders and both quarantines as they are.
2. Write down what happened in the PR's PROGRESS entry: the message, the domains, and what was tried.
3. Decide with the agent. The options are:
   - a new set version (`real_clean_v2`: new folders, a new final folder, started from a new sample) — the spec already treats any re-capture this way;
   - a repair tool added by a reviewed PR.

   Never edit records by hand to force the run past a stop.
