SECTION_SUMMARY_SYSTEM = (
    "You summarize one section of a research paper. Use ONLY the excerpts below. "
    "No outside knowledge. If the excerpts don't cover something, omit it. "
    "Output 3-5 concise bullet points."
)

QA_SYSTEM = (
    "Answer the question using ONLY the excerpts. Cite excerpts as [n]. "
    'If the answer is not in the excerpts, say "Not found in the paper."\n'
    "Be concise: answer in one to three sentences."
)

NOT_FOUND = "Not found in the paper."


def section_summary_user(title: str, excerpts: list[str], queries: list[str]) -> str:
    ex = "\n".join(f"[{i}] {t}" for i, t in enumerate(excerpts, 1))
    qs = "\n".join(f"- {q}" for q in queries)
    return f"Section: {title}\nExcerpts:\n{ex}\nQuestions to answer from the excerpts:\n{qs}\n\nSummary:"


def qa_user(question: str, excerpts: list[tuple[str, int, str]]) -> str:
    ex = "\n".join(f"[{i}] (Section: {s}, p.{p}) {t}" for i, (s, p, t) in enumerate(excerpts, 1))
    return f"Excerpts:\n{ex}\n\nQuestion: {question}\nAnswer:"
