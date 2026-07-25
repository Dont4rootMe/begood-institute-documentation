"""Строгий модельный судья поверх одного candidate defect и evidence pack."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from protocol_quality.rag.evidence import EvidencePack

SYSTEM = (
    "Ты — осторожный врач-эксперт по качеству медицинской документации. "
    "Ложное обвинение дороже пропуска. Не используй знания вне EVIDENCE PACK для "
    "обвинения. Если источник не подтверждает дефект или данных недостаточно — suppress. "
    "Выбирай только переданный код и не создавай другие дефекты."
)


@dataclass(frozen=True, slots=True)
class JudgeDecision:
    code: str
    confidence: str
    protocol_quote: str
    evidence_ids: tuple[str, ...]
    reason: str
    needs_human_review: bool


def schema(code: str, evidence_ids: tuple[str, ...]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "code": {"type": "string", "enum": [code]},
            "decision": {"type": "string", "enum": ["emit", "suppress"]},
            "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
            "protocol_quote": {"type": "string"},
            "evidence_ids": {
                "type": "array",
                "items": {"type": "string", "enum": list(evidence_ids)},
                "uniqueItems": True,
            },
            "reason": {"type": "string"},
            "needs_human_review": {"type": "boolean"},
        },
        "required": [
            "code",
            "decision",
            "confidence",
            "protocol_quote",
            "evidence_ids",
            "reason",
            "needs_human_review",
        ],
        "additionalProperties": False,
    }


def judge_candidate(
    client: Any,
    *,
    code: str,
    section_text: str,
    context: Mapping[str, str],
    guidance: str,
    question: str,
    pack: EvidencePack,
) -> JudgeDecision | None:
    evidence_ids = pack.evidence_ids
    if not evidence_ids:
        return None
    context_text = "\n".join(f"{key}: {value or 'отсутствует'}" for key, value in context.items())
    prompt = (
        f"CANDIDATE DEFECT: {code}\n"
        f"{pack.render()}\n\n"
        f"ОРИЕНТИР: {guidance}\n\n"
        f"ПРОВЕРЯЕМЫЙ РАЗДЕЛ:\n{section_text}\n\n"
        f"КОНТЕКСТ:\n{context_text}\n\n"
        f"ВОПРОС: {question}\n\n"
        "Верни emit только при явном подтверждении. При словах «возможно», "
        "«не хватает данных» или сомнении верни suppress."
    )
    answer, _ms = client.json(
        prompt,
        schema(code, evidence_ids),
        system=SYSTEM,
        temperature=0.0,
        max_tokens=700,
    )
    if not isinstance(answer, Mapping):
        return None
    if answer.get("code") != code or answer.get("decision") != "emit":
        return None
    confidence = str(answer.get("confidence") or "low")
    if confidence == "low" or (code == "D02" and confidence != "high"):
        return None
    quote = str(answer.get("protocol_quote") or "").strip()
    if not quote or quote not in section_text:
        return None
    selected_ids = tuple(dict.fromkeys(str(item) for item in answer.get("evidence_ids") or ()))
    legal_ids = set(evidence_ids)
    if not selected_ids or any(item not in legal_ids for item in selected_ids):
        return None

    # Synthetic fact помогает найти источник, но сам по себе не является основанием emit.
    by_id = {hit.chunk.id: hit.chunk for hit in pack.hits}
    if not any(
        by_id[item].chunk_type in {"source_passage", "standard_atomic", "drug_section"}
        for item in selected_ids
    ):
        return None
    return JudgeDecision(
        code=code,
        confidence=confidence,
        protocol_quote=quote,
        evidence_ids=selected_ids,
        reason=str(answer.get("reason") or "").strip(),
        needs_human_review=bool(answer.get("needs_human_review", True)),
    )


__all__ = ["JudgeDecision", "judge_candidate", "schema"]
