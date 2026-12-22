---
name: clean-code-review
description: Apply the shapiq-probly readability and correctness standards when writing or reviewing Python code, tests, and notebooks in this repository.
---

# Write and review readable code

Use the repository's `AGENTS.md` and any narrower instructions. For an uncertainty change, also
use [probly-reuse](../probly-reuse/SKILL.md) before choosing an implementation.

Use the worktree atlas to find reusable implementations, including plots. Follow callers and
examples back to their full source via the MCP or terminal. Look for ambiguous names and
unresolved calls. Test the actual behavior. Check for stale phase mappings after moves or edits.

- Trace the supported entry point through the implementation, tests, and affected callers. During
  PR review, read every changed file in full, including function bodies and notebook code cells.
  Inspect generated formats such as lockfiles as structured data and check what the change affects.
- Use names and types that describe the domain and data the caller sees. Keep control flow direct.
  Introduce a helper or abstraction when it gives a meaningful operation a name, captures a real
  invariant, or removes duplication that would otherwise drift.
- Make the code explain the operation. Use public docstrings for caller contracts, including shapes,
  units, and exceptions where relevant. Keep comments that explain a scientific assumption,
  compatibility constraint, or non-obvious reason for a decision.
- Check normal inputs, boundary inputs, and failure paths before simplifying. Preserve public
  behavior, numerical meaning, and state restoration unless the task calls for a change.
- Verify the complete requested behavior with the existing formatter, linter, type checker,
  and relevant tests. In a review, cite the affected
  code path, the observable consequence, and the evidence. Report checks that could not run.

This review approach draws on the [Google code review guide](https://google.github.io/eng-practices/review/reviewer/looking-for.html),
[PEP 8](https://peps.python.org/pep-0008/), and
[OpenHands' code-simplifier](https://github.com/OpenHands/extensions/tree/main/skills/code-simplifier).
