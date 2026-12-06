# 02: Review 1 fixes

Status: ready-for-agent
Blocked by: none

From `.scratch/reflection-cycle/spec.md`, "Review 1" (SHIP-523):
1. In `Reflect._offer`, drop trajectory candidates whose summary contains a secret and pass the rest through the Write guard's sanitize; denied ones are skipped and not counted in `trajectories_offered`. Test it.
2. Cap the lesson dedupe set and the `known` set to the newest 200 pending lesson Episodes (do not load all). Test it. Record the no-expiry trade-off in ADR 0035.
3. State in the `TrajectorySink` port docstring and assert in its contract suite that offering a duplicate is a no-op.
4. Add the nits to ADR 0035 as known limitations: provenance is the newest Episode of a batch; the lock is in-process only, so two processes can duplicate lessons; signal notes reach the model unredacted (as with the Extractor).

Done when: `make check` passes and each item has a test (items 1-3) or ADR text (item 4).
