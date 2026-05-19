"""
LLM-as-judge faithfulness evaluation.

Two judges:
  - Gemini 2.5 Flash  (google-generativeai)
  - GPT-4.1           (openai)

Each judge receives:
  - The user question
  - The generated answer
  - The retrieved statutory clauses (Bangla + transliteration context)

And returns a structured faithfulness score (0–1) with reasoning.
"""
from __future__ import annotations

import json
import time
from typing import List

import google.generativeai as genai
from openai import AsyncOpenAI

from app.core.config import get_settings
from app.models.schemas import FailureMode, JudgeModel, JudgeScore, RetrievedClause

# ---------------------------------------------------------------------------
# Shared judge prompt
# ---------------------------------------------------------------------------

JUDGE_SYSTEM_PROMPT = """You are an expert legal faithfulness evaluator for Bangladeshi statutory law.

Your task: Given a QUESTION, a GENERATED ANSWER, and RETRIEVED STATUTORY CLAUSES, assess whether the answer is faithfully grounded in the clauses.

IMPORTANT CONSIDERATIONS:
1. The retrieved clauses may be in Bangla (Bengali script) while the answer is in English — this cross-lingual grounding is the PRIMARY failure mode.
2. Watch for outdated clauses (pre-amendment) that may have been superseded.
3. Any claim in the answer that is NOT supported by the provided clauses is a hallucination.

Respond ONLY with a valid JSON object (no markdown, no preamble):
{
  "faithfulness_score": <float 0.0–1.0>,
  "entailment_label": <1 if faithful, 0 if not>,
  "reasoning": "<2–3 sentence explanation>",
  "failure_mode": "<one of: none | hallucination | cross_lingual_grounding_mismatch | outdated_pre_amendment_clause | partial_entailment>",
  "cross_lingual_flag": <true | false>
}"""


def _build_user_message(
    question: str,
    answer: str,
    clauses: List[RetrievedClause],
) -> str:
    clause_block = "\n\n".join(
        f"[Clause {i+1}] {c.act_name} § {c.section} (lang={c.language}, score={c.score:.3f}):\n{c.text}"
        for i, c in enumerate(clauses)
    )
    return f"""QUESTION:
{question}

GENERATED ANSWER:
{answer}

RETRIEVED STATUTORY CLAUSES:
{clause_block}

Evaluate faithfulness now."""


def _parse_judge_response(raw: str, judge: JudgeModel, latency_ms: int) -> JudgeScore:
    """Parse the JSON response from any judge."""
    # Strip accidental markdown fences
    clean = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    data = json.loads(clean)

    failure_raw = data.get("failure_mode", "none")
    try:
        failure = FailureMode(failure_raw)
    except ValueError:
        failure = FailureMode.NONE

    score = float(data.get("faithfulness_score", 0.0))
    return JudgeScore(
        judge=judge,
        faithfulness_score=score,
        entailment_label=int(data.get("entailment_label", 0)),
        reasoning=data.get("reasoning", ""),
        failure_mode=failure,
        cross_lingual_flag=bool(data.get("cross_lingual_flag", False)),
        latency_ms=latency_ms,
    )


# ---------------------------------------------------------------------------
# Gemini 2.5 Flash judge
# ---------------------------------------------------------------------------

async def judge_gemini(
    question: str,
    answer: str,
    clauses: List[RetrievedClause],
) -> JudgeScore:
    settings = get_settings()
    genai.configure(api_key=settings.gemini_api_key)
    model = genai.GenerativeModel(
        model_name="gemini-2.5-flash",
        system_instruction=JUDGE_SYSTEM_PROMPT,
    )

    user_msg = _build_user_message(question, answer, clauses)
    t0 = time.monotonic()
    response = await model.generate_content_async(
        user_msg,
        generation_config=genai.GenerationConfig(
            temperature=0.0,
            response_mime_type="application/json",
        ),
    )
    latency = int((time.monotonic() - t0) * 1000)
    return _parse_judge_response(response.text, JudgeModel.GEMINI, latency)


# ---------------------------------------------------------------------------
# GPT-4.1 judge
# ---------------------------------------------------------------------------

async def judge_gpt4(
    question: str,
    answer: str,
    clauses: List[RetrievedClause],
) -> JudgeScore:
    settings = get_settings()
    client = AsyncOpenAI(api_key=settings.openai_api_key)

    user_msg = _build_user_message(question, answer, clauses)
    t0 = time.monotonic()
    response = await client.chat.completions.create(
        model="gpt-4.1",
        temperature=0.0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
    )
    latency = int((time.monotonic() - t0) * 1000)
    raw = response.choices[0].message.content or "{}"
    return _parse_judge_response(raw, JudgeModel.GPT4, latency)


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

async def run_judge(
    judge: JudgeModel,
    question: str,
    answer: str,
    clauses: List[RetrievedClause],
) -> JudgeScore:
    """Route to the correct judge implementation."""
    if judge == JudgeModel.GEMINI:
        return await judge_gemini(question, answer, clauses)
    elif judge == JudgeModel.GPT4:
        return await judge_gpt4(question, answer, clauses)
    else:
        raise ValueError(f"Unknown judge model: {judge}")
