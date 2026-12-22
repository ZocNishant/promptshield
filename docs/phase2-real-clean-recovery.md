# Real clean capture: when the run stops

What to do when `python -m promptshield.phase2.real_clean_capture run` stops on a conflict or a hash mismatch, without moving any domain from one cell to another. Background: Phase 2 spec, "Real clean set"; DECISIONS 2026-12-21 (issue #99).

## Ground rules

- **A stop is free.** The run checks every record against its slot before it captures or writes anything, so a stopped run has changed nothing. Rerunning the same command after a fix is always safe: if the fix is wrong, it stops again.
- **Never delete a record or page to make the run go on.** Move files aside instead (see "Quarantine"), so every step can be undone. Deleting a record usually makes the run stop on a different domain, and a redo in the wrong place would hand reserve domains different cells.
- **Never edit a record.** A rewritten field cannot establish where a page was assigned; only the run's own records and verified backups can.
- **A file in the final area never moves to dev.** Nothing from the final folder, its quarantine or the final backup goes into the dev folder, the repository or any other working folder, even when a record or a stop message says `dev`. Files in conflict usually *are* that mismatch, so the message cannot settle where they belong. No code path moves files between the folders either: each record and page is written once, straight into the folder its slot decides.
- **Rerun with exactly the same arguments** (`--tranco`, `--blocklist`, `--final-dir`, `--dev-out`), from the same commit.

### Quarantine

Each folder has its own quarantine: `<dev-out>/quarantine/` and `<final-dir>/quarantine/`. Create it by hand when needed.

- A file **in the final folder** goes to `<final-dir>/quarantine/`.
- A file in the dev folder that **is or claims to be final** goes to `<final-dir>/quarantine/` too: a record with `"portion": "final"` and its page files. Moving toward the final area is always safe.
- Any other file in the dev folder goes to `<dev-out>/quarantine/`.

The run never reads either quarantine: it reads only `records/*.json` and the page files a record names, and manifests list only those. Once the capture has finished (`capture.json` validates), delete both quarantines by hand. Delete the final one where it is.

### Backups (do this while capturing)

Restoring from a backup is the only recovery that never needs a redo. While the capture runs, copy each folder at least once a day, or after each wave (the run logs `wave: …`):

```bash
rsync -a "<dev-out>/" "<backup>/real_clean_dev/"
rsync -a "<final-dir>/" "<backup in the final area, e.g. Drive promptshield-phase2-final/backup>/"
```

The final backup must stay in the final area, like the final folder itself. Drive's version history and Time Machine also work as backups.

### Verified backup

A backup copy may be restored only when both of these hold:

1. **Its files match each other.** The backup's record parses, and its page files hash to the record's `screenshot_sha256` and `html_sha256` (commands below).
2. **The run accepts it.** After restoring, rerun the command. The run checks every record against its slot before it captures anything (stratum, position, rank, page kind, portion, and the domain it replaces). If it continues, the backup matched the original assignment. If it stops again on that domain, the backup does not establish the assignment: move the restored copies to quarantine (by the rule above) and see "No safe recovery".

Restore from the **final backup only into the final folder**, and from the dev backup only into the dev folder. The backup record must also belong where it came from: a kept final record from the final backup, any other record from the dev backup. A final-backup record that says `dev` or is dropped (or a dev-backup record that says kept final) is **not** a verified backup. Leave it in place and see "No safe recovery".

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

1. **Restore a verified backup if you can.** Put back `records/<domain>.json`, `pages/<domain>.png` and `pages/<domain>.html` from the same backup, into the same folder. Check the hashes (above), then rerun. Nothing is redone and nothing moves.
2. **No backup: try a redo in place.** Move the domain's record and both page files (whichever exist) into quarantine by the rule above (anything in the final folder, or claiming final, to `<final-dir>/quarantine/`), then rerun.
   - **It resumes:** the domain is captured again in its own slot. If the page is kept, nothing moved. If it now drops, its cell passes to the next *unused* reserve domain of its rank band, and no other domain's slot changes (the run checks this before every wave). Record the redo in the PR's PROGRESS entry: domain, cell and outcome.
   - **It stops with `<other>: recorded, but has no slot in the current assignment`:** a later replacement in the same rank band depends on this domain's place in the queue, so a redo would move domains. Move the quarantined files back to where they were, which brings back the first stop, then see "No safe recovery". This never crosses areas: the run reaches this message only for a record already in the right folder for its own fields (a kept final page in the final folder), so its quarantine is in the same area.

### `<domain>: record <field>=<value>, but its slot has <slot value>; stop`

The record was edited, or copied in from another run. The slot value in the message does not establish where this page belongs: the record and the slot disagree, and that disagreement is why the run stopped.

1. **Quarantine** the record and its page files by the rule above. If they are in the final folder, or the record says `final`, they go to `<final-dir>/quarantine/`.
2. **Restore a verified backup** of the domain's record (and its page files if it is kept): a kept final record from the final backup into the final folder; any other record from the dev backup into the dev folder. Then rerun. The run accepts it only if it matches the slot.
3. **No verified backup, or the run stops on it again:** the original assignment cannot be established. Leave the files in quarantine and see "No safe recovery".

### `<domain>: recorded, but has no slot in the current assignment; stop`

Almost always, another record that this one depends on was deleted or moved away.

1. Open `records/<domain>.json` and read its `replaces` field. That names the domain whose cell it inherited. That domain dropped, so its record belongs in the **dev** folder (`<dev-out>/records/<replaced>.json`).
2. If that record is missing, restore it from a verified backup, or put it back from the quarantine you moved it to (from the dev quarantine only, since a dropped record belongs to dev). Then rerun. If it is present but also has a `replaces` value, follow the chain until you reach the missing record.
3. If every record in the chain is present, the named record does not belong to this run's queue (it was copied in): see "No safe recovery".
4. If the missing record cannot be restored, see "No safe recovery". Do not write it by hand: its drop reason is part of the published counts.

### `<path>: a <portion> <status> record in the wrong folder`

A record sits in a folder its own `portion` and `status` do not allow. The run's rule: a **kept final** page lives in the final folder; everything else, every dropped record included, lives in the dev folder. The record's own fields may be what changed, so they do not establish where it belongs either.

1. **Quarantine** the record and its page files by the rule above.
   - **In the final folder** (it claims dev, or it is a dropped record): it goes to `<final-dir>/quarantine/`. It never moves to dev.
   - **In the dev folder, claiming final:** it goes to `<final-dir>/quarantine/`. Say in the PR's PROGRESS entry that a final page sat in the dev folder, and check that nothing copied it out (a contact sheet, a dev copy on Drive).
2. **Restore a verified backup** of that domain (a kept final record from the final backup into the final folder; any other record from the dev backup into the dev folder), then rerun.
3. **No verified backup, or the run stops on it again:** see "No safe recovery".

### `<path>: resume refused, '<key>' differs from the interrupted run`

The command, the code or the browser is not the one the run started with.

1. Check out the commit in `run.json`'s `git_commit`, with a clean tree.
2. Run `uv sync --group dev --group ml --group demo --group ocr --group hf --group api` (plain `uv sync` removes the groups), then `uv run playwright install chromium`, so Playwright and Chromium match `run.json`.
3. Rerun with the same arguments. Never edit `run.json`.

### `<path> exists and differs from what this capture would write; resolve by hand`

This happens while finishing. A list or manifest (`sites.csv`, `sites_final.csv`, `manifest.json`) was edited, or was written from records that have changed since.

1. Move the named file into the quarantine of its folder. `sites.csv` is in the repository: move it out of the repository, to `<dev-out>/quarantine/`.
2. Rerun. Finishing writes the file again from the records. If it stops on a record instead, follow that message's steps first.

### `capture.json exists but <file> does not match its <key>`

An output changed after the capture finished.

1. Restore the named file from git (`sites.csv` is committed with `capture.json`) or from a backup, then rerun. It should report that the capture is finished.
2. If it cannot be restored: move the file and `capture.json` into the quarantine (`capture.json` out of the repository, to `<dev-out>/quarantine/`), then rerun. Finishing writes both again from the records; only `written_at` in `capture.json` changes. Record this in PROGRESS.

## Restarting after a code fix (new commit)

Use this section when the run crashed on a bug (a traceback, not a stop message) and the fix is merged. The commit changes, so a resume is refused (`'git_commit' differs`). Do not check out the old commit to resume: it still has the bug. Restart the capture from scratch with the **same sample**. That keeps every initial assignment and each stratum's reserve order. It does **not** keep the partial run's reserve assignments. A reserve domain inherits the cell of whichever drop reaches it first, and drops can differ on a recapture, so a reserve domain can end up in another cell, or another portion, than in the partial run. That run is discarded (decision on PR #102), and step 5 lists its reserve assignments for DECISIONS. Nothing is deleted: the partial run is moved aside by the quarantine rule.

Keep these files exactly where they are: `configs/phase2/real_clean/sample.json`, `configs/phase2/real_clean/assignment_dev.csv` and `<final-dir>/assignment_final.csv`. The run checks all three against the Tranco list and blocklist before it starts.

Work from the merged fix on `main`, with a clean tree. The untracked `sample.json` and `assignment_dev.csv` are allowed. Step 5 uses the `reserves` command, which only the fix has.

```bash
git checkout main && git pull --ff-only && uv sync --group dev --group ml --group demo --group ocr --group hf --group api
# (plain `uv sync` removes the dev and other groups, which breaks the tests)

FINAL="<final-dir>"                 # the same --final-dir as before
DEV="data/phase2/real_clean"        # the same --dev-out as before
STAMP="restart-$(date -u +%Y%m%dT%H%M%SZ)"

# 0. Look first. Expect run.json, records/, pages/ (and assignment_final.csv in FINAL) and nothing finished.
ls -la "$FINAL" "$DEV"; ls configs/phase2/real_clean   # no sites.csv or capture.json expected

# 1. Final folder: everything of the partial run into the final quarantine.
mkdir -p "$FINAL/quarantine/$STAMP"
for x in run.json records pages manifest.json sites_final.csv; do
  [ -e "$FINAL/$x" ] && mv "$FINAL/$x" "$FINAL/quarantine/$STAMP/"
done

# 2. Dev folder: records that claim final (dropped final-portion domains) also go to the final quarantine.
mkdir -p "$FINAL/quarantine/$STAMP/dev-records-claiming-final"
grep -l '"portion": "final"' "$DEV"/records/*.json 2>/dev/null | while read -r f; do
  mv "$f" "$FINAL/quarantine/$STAMP/dev-records-claiming-final/"
done

# 3. Dev folder: everything else into the dev quarantine.
mkdir -p "$DEV/quarantine/$STAMP"
for x in run.json records pages manifest.json; do
  [ -e "$DEV/$x" ] && mv "$DEV/$x" "$DEV/quarantine/$STAMP/"
done

# 4. Check: FINAL holds only assignment_final.csv and quarantine/; DEV holds only quarantine/.
ls -A "$FINAL" "$DEV"

# 5. List the partial run's reserve assignments (records with a "replaces" value).
uv run python -m promptshield.phase2.real_clean_capture reserves \
  --from "$DEV/quarantine/$STAMP" --from "$FINAL/quarantine/$STAMP" \
  --full-out "$FINAL/quarantine/$STAMP/reserves_full.csv" | tee "$DEV/quarantine/$STAMP/reserves_for_decisions.csv"
```

Step 5 prints one row per reserve assignment: `domain,cell,portion,status,replaces`. The domain of a **kept final** page is printed as `(withheld: final)`, because the repository never holds final domains. The full list, with those domains, is written only to `reserves_full.csv` in the final quarantine. The same rows are kept in `$DEV/quarantine/$STAMP/reserves_for_decisions.csv`. Paste them into the DECISIONS entry for the restart, under the line "Reserve assignments discarded at restart; pages quarantined in the final area, never viewed or scored." Do that in the PR that later commits `sites.csv` and `capture.json`: an uncommitted DECISIONS edit makes the run refuse to start. Nothing needs to stop for this. The restart runs whatever the list shows.

Then restart with the same arguments as before:

```bash
uv run python -m promptshield.phase2.real_clean_capture run --tranco <same> --blocklist <same> \
  --final-dir "$FINAL" --dev-out "$DEV" --workers <same>
```

- **Backups of the partial run are stale.** Rename the old backup folders (for example `…-$STAMP`) and back up the new run into fresh ones. `rsync -a` without `--delete` would otherwise mix old records into the new backup.
- The quarantined partial run is never restored into the new run: its records came from different code. Delete both quarantines by hand after the capture finishes, as above (the final one where it is).
- Record the restart in the PR's PROGRESS entry: the crash, the fix commit and `$STAMP`.

## No safe recovery

If the steps above end here, the capture cannot continue as `real_clean_v1` without a domain changing cells.

1. Stop. Keep both folders and both quarantines as they are. Files in the final quarantine stay in the final area.
2. Write down what happened in the PR's PROGRESS entry: the message, the domains, what was tried, and that the original assignment could not be established.
3. Decide with the agent. The options are:
   - a new set version (`real_clean_v2`: new folders, a new final folder, started from a new sample) — the spec already treats any re-capture this way;
   - a repair tool added by a reviewed PR.

   Never edit records by hand to force the run past a stop.
