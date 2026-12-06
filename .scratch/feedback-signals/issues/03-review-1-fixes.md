# 03: Review 1 fixes

Status: closed
Blocked by: none

Fix the four should-fix items in `.scratch/feedback-signals/spec.md` "Review 1":
1. Make explicit thumbs idempotent per (user, Turn): a repeat of the same kind is skipped; the opposite kind replaces the earlier one and reverts its effect. Skip abandon when the Turn has any explicit signal.
2. Tighten `is_correction`: drop bare "no,", "no." and "actually" (require a following correcting clause, e.g. "no, I meant", "no, it's", "actually it's/I'm/my"); anchor "I meant" to the message start or after "no,". Add negative tests ("No, thanks", "No. Next question", "Actually, add X too", "what I meant by that was").
3. Re-run extraction only for `correction` and `thumbs_down`, not `thumbs_up`; do not schedule twice for the same Turn and signal.
4. Scope Skill stats by `user_id` (port, both adapters, contract suite, migration, use case). Update ADR 0034.

Also fix cheaply while there: restrict `RecordFeedback.record` to explicit kinds, collapse whitespace in the correction note in `_signal_line`.

Done when: `make check` passes and each item has a test.
