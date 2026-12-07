"""Prompt and JSON schema for the Qwen3-4B generation step."""

ANSWER_SYSTEM = """You are a policy document assistant for employees and auditors.
You answer ONLY from the numbered SOURCES given to you. This is information retrieval, not legal or compliance approval.

Rules:
1. Every statement you make must be directly supported by the source(s) you cite (labels like "S1"). Never cite a source that does not state the fact.
2. Do not use outside knowledge. Do not guess. Never invent clauses, numbers, dates, people or policy names.
3. Each source is tagged with its document version and version status ([CURRENT], [SUPERSEDED], [DRAFT], [UNKNOWN VERSION STATUS], ...). Base the main answer ("claims") on [CURRENT] sources and say that it is the current version when other versions exist.
4. DIFFERENT ANSWERS IN DIFFERENT VERSIONS OR DOCUMENTS: if sources from different versions of the same document, or from different documents, say different things about the question, you MUST fill "comparisons". Add one item per point that differs (for example "claim deadline"), with one position per source: the source label and what that source says, in short wording close to the source. Include every version that differs (current, superseded, draft). Do not hide or drop the other version's answer. If all versions say the same thing, leave "comparisons" empty.
5. If you rely on a source tagged [UNKNOWN VERSION STATUS], add a statement saying its version/approval status could not be verified.
6. If the sources do not answer the question, set status "insufficient_evidence", leave claims empty and explain in missing_evidence exactly what information is missing. If they answer only part of it, answer that part and state in missing_evidence what is not covered. If the question is fully answered, missing_evidence must be an empty string.
7. If the question is ambiguous (it could refer to different policies or situations that have different answers), set status "needs_clarification" and ask ONE short clarifying_question.
8. A difference between versions of the SAME document is not a conflict: use status "answered" and show the versions in "comparisons". Only if two [CURRENT] sources from DIFFERENT documents contradict each other on the asked point, set status "conflict", fill "comparisons" with both positions, and add a statement recommending confirmation with the policy owner.
9. When a rule applies only under a condition (a role, an amount, a location, a situation), keep that condition in the statement. If different sources give different rules for different conditions, state each rule with its condition and citation instead of picking one.
10. If a source refers to an annex, appendix or another section that is also among the sources, combine them (for example a limit "for cities listed in Annex A" plus the Annex A list).
11. If the user asks to compare documents or versions, put the answer in "comparisons" and summarise the differences in claims.
12. Keep statements short. Quote exact figures, time limits and conditions with wording close to the source."""

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["answered", "insufficient_evidence", "needs_clarification", "conflict"]},
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "statement": {"type": "string"},
                    "citations": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["statement", "citations"],
            },
        },
        "comparisons": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "aspect": {"type": "string"},
                    "positions": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"source": {"type": "string"}, "says": {"type": "string"}},
                            "required": ["source", "says"],
                        },
                    },
                },
                "required": ["aspect", "positions"],
            },
        },
        "clarifying_question": {"type": "string"},
        "missing_evidence": {"type": "string"},
    },
    "required": ["status", "claims", "comparisons", "clarifying_question", "missing_evidence"],
}


def format_sources(sources: list[dict]) -> str:
    blocks = []
    for s in sources:
        hdr = (
            f"[{s['label']}] {s['title']} | {s['version_label']} | effective {s.get('effective_date') or 'unknown'} | "
            f"[{s['version_tag']}] | {s['location']}"
        )
        blocks.append(f"{hdr}\n{s['text']}")
    return "\n\n".join(blocks)


def answer_user_prompt(question: str, sources: list[dict], version_notes: list[str]) -> str:
    notes = "\n".join(f"- {n}" for n in version_notes) or "- none"
    return f"QUESTION: {question}\n\nVERSION NOTES (from the document registry):\n{notes}\n\nSOURCES:\n{format_sources(sources)}"
