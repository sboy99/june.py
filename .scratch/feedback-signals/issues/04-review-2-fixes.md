# 04: Review 2 fixes

Status: closed
Blocked by: none

Fix S1 in `.scratch/feedback-signals/spec.md` "Review 2": tighten `is_correction` (`src/june/memory/domain/feedback.py`).
- The clause after "no," / "actually" / "it's" / "that's" / "I'm" must carry content: require at least 2 more words, and exclude a closed list of closers (fine, good, ok, okay, all, great, perfect, alright, done, thanks, thank you, welcome, pleasure).
- Anchor "that's wrong" and "that's not right" to the start of the message or after "no,".
- Negative tests: "No, that's all", "No, it's fine", "No, I'm good thanks", "No, my pleasure", "Actually, it's fine", "I know that's not right for everyone, but ok". Positive tests keep "no, I meant Pune", "that's wrong, I live in Pune".
- Cheap, same area: add the applied correction key after `schedule()` succeeds and bound the `_extracted` set.

Done when: `make check` passes.
