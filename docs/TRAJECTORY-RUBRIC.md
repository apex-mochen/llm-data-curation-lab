# Calculator step review

Review the current call using the question, the earlier calculator calls, and
the returned value. Judge whether the current step contributes to solving
the question at that point in the trajectory.

- Choose **helpful** for a relevant calculation that provides usable new
  information, checks a plausible alternative, or supports a correction.
- Choose **unhelpful** for an irrelevant operation, a repeated step that adds
  no evidence, or a calculation built on an identifiable error.
- Choose **uncertain** when the available context cannot establish the
  relevance or correctness of the step.

Return a JSON object mapping each reviewed ID to one of these three labels.
Leave out steps you have yet to review. Keep the packet unchanged and review
it before opening any scoring report or earlier labels.
