from __future__ import annotations

import base64
import json
import mimetypes
import re
from pathlib import Path

from .llm import get_llm, render_content
from .retrieval import RetrievalIndex
from .schemas import CoachState, ScreenshotFacts


def analyse_screenshot_or_case(state: CoachState, index: RetrievalIndex) -> CoachState:
    """Extract screenshot facts from an uploaded image, with case lookup as fallback."""

    if state.variant == "plain":
        return state

    if state.image_path:
        state.screenshot_facts = _analyse_uploaded_screenshot(state.image_path)
        return state

    if state.case_id:
        case = index.get_case(state.case_id)
        if case:
            state.screenshot_facts = ScreenshotFacts(
                case_id=case.id,
                caption=case.caption,
                health_state="low" if "low_health" in case.tags else "unknown",
                objective_context="dragon/baron setup" if any("setup" in tag for tag in case.tags) else None,
                risk_notes=[tag for tag in case.tags if tag in {"unsafe_facecheck", "low_health"}],
                confidence={"case_lookup": 1.0},
            )
    return state


def _analyse_uploaded_screenshot(image_path: str) -> ScreenshotFacts:
    path = Path(image_path)
    if not path.exists():
        return ScreenshotFacts(
            caption="Uploaded screenshot path was provided, but the file could not be found.",
            risk_notes=["image_file_missing"],
            confidence={"vision_analysis": 0.0},
        )

    HumanMessage, SystemMessage = _message_classes()
    mime_type = mimetypes.guess_type(path.name)[0] or "image/png"
    image_b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    data_uri = f"data:{mime_type};base64,{image_b64}"

    try:
        response = get_llm().invoke(
            [
                SystemMessage(
                    content=(
                        "You extract structured facts from League of Legends screenshots for a mid-lane macro coach. "
                        "Return only valid JSON matching this schema: "
                        '{"caption": string, "location": string|null, "player_role": string|null, '
                        '"health_state": "high"|"medium"|"low"|"unknown", '
                        '"objective_context": string|null, "risk_notes": string[], '
                        '"confidence": {"vision_analysis": number}}. '
                        "Do not invent exact cooldowns, unseen champions, or minimap details that are not visible."
                    )
                ),
                HumanMessage(
                    content=[
                        {
                            "type": "text",
                            "text": (
                                "Analyse this screenshot for the next macro decision. Focus on visible lane state, "
                                "wave position, health, champion location, turret distance, nearby danger, objective "
                                "timers if visible, and uncertainty."
                            ),
                        },
                        {"type": "image_url", "image_url": data_uri},
                    ]
                ),
            ]
        )
        payload = _extract_json_object(render_content(response.content))
        facts = ScreenshotFacts.model_validate(payload)
        facts.confidence.setdefault("vision_analysis", 0.7)
        return facts
    except Exception as exc:
        return ScreenshotFacts(
            caption=f"Uploaded screenshot was provided, but visual analysis failed: {exc}",
            risk_notes=["vision_analysis_failed"],
            confidence={"vision_analysis": 0.0},
        )


def _extract_json_object(text: str) -> dict:
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else text
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"Vision response did not contain a JSON object: {text}")
    return json.loads(candidate[start : end + 1])


def retrieve_evidence(state: CoachState, index: RetrievalIndex) -> CoachState:
    facts = state.screenshot_facts
    query_parts = [state.question]
    if facts.caption:
        query_parts.append(f"Screenshot: {facts.caption}")
    if state.memory.preferred_style:
        query_parts.append(f"User preference: {state.memory.preferred_style}")
    if state.memory.common_mistakes:
        query_parts.append(f"Common mistakes: {', '.join(state.memory.common_mistakes)}")

    query = "\n".join(query_parts)
    include_cases = state.variant in {"caption_only", "hybrid", "final", "no_verifier"}
    include_notes = state.variant != "plain"
    use_image_embeddings = state.variant in {"hybrid", "final", "no_verifier"}
    image_query_path = state.image_path
    if not image_query_path and state.case_id:
        case = index.get_case(state.case_id)
        image_query_path = case.image_path if case else None
    state.evidence = index.retrieve(
        query,
        include_notes=include_notes,
        include_cases=include_cases,
        use_image_embeddings=use_image_embeddings,
        image_query_path=image_query_path,
        top_k=5,
    )
    return state


def generate_answer(state: CoachState) -> CoachState:
    HumanMessage, SystemMessage = _message_classes()
    response = get_llm().invoke(
        [
            SystemMessage(content=_answer_system_prompt()),
            HumanMessage(content=_answer_user_prompt(state)),
        ]
    )
    state.draft_answer = render_content(response.content)
    return state


def verify_answer(state: CoachState) -> CoachState:
    HumanMessage, SystemMessage = _message_classes()
    response = get_llm().invoke(
        [
            SystemMessage(content=_verifier_system_prompt()),
            HumanMessage(content=_verifier_user_prompt(state)),
        ]
    )
    rendered = render_content(response.content).strip()
    state.verifier_notes = [] if rendered.upper() == "OK" else [rendered]
    return state


def finalise_answer(state: CoachState) -> CoachState:
    answer = state.draft_answer or "I could not produce an answer."
    if state.variant != "no_verifier" and state.verifier_notes:
        answer += "\n\nVerifier notes:\n" + "\n".join(f"- {note}" for note in state.verifier_notes)
    state.final_answer = answer
    return state


def _answer_system_prompt() -> str:
    return (
        "You are a League of Legends mid-lane macro coach. "
        "Use the provided screenshot facts, retrieved screenshot cases, macro notes, and user memory to answer. "
        "Do not invent unseen minimap details or exact cooldowns. If evidence is uncertain, say so briefly. "
        "Recommend one of these macro actions when possible: catch_wave, crash_wave, recall, "
        "catch_wave_then_recall, look_for_pick, stay_mid, move_objective. "
        "Format the answer as: Recommended action, Why, Next 30-60 seconds, Evidence used."
    )


def _answer_user_prompt(state: CoachState) -> str:
    return (
        f"User question:\n{state.question}\n\n"
        f"System variant:\n{state.variant}\n\n"
        f"Active screenshot facts:\n{state.screenshot_facts.model_dump_json(indent=2)}\n\n"
        f"User memory:\n{state.memory.model_dump_json(indent=2)}\n\n"
        f"Retrieved evidence:\n{_format_evidence(state)}"
    )


def _verifier_system_prompt() -> str:
    return (
        "You are a strict verifier for a League macro-coaching answer. "
        "Check whether the answer is grounded in the retrieved evidence and screenshot facts. "
        "Return exactly OK if the answer is sufficiently grounded. Otherwise return one concise bullet explaining the issue."
    )


def _verifier_user_prompt(state: CoachState) -> str:
    return (
        f"Question:\n{state.question}\n\n"
        f"Screenshot facts:\n{state.screenshot_facts.model_dump_json(indent=2)}\n\n"
        f"Evidence:\n{_format_evidence(state)}\n\n"
        f"Draft answer:\n{state.draft_answer or ''}"
    )


def _format_evidence(state: CoachState) -> str:
    if not state.evidence:
        return "No retrieved evidence."
    lines: list[str] = []
    for index, item in enumerate(state.evidence, start=1):
        lines.append(
            f"[{index}] id={item.id}; source={item.source_type}; score={item.score:.3f}; "
            f"metadata={item.metadata}\n{item.text}"
        )
    return "\n\n".join(lines)


def _message_classes():
    try:
        from langchain_core.messages import HumanMessage, SystemMessage
    except ImportError as exc:
        raise ImportError("Please install Gemini/LangChain dependencies with: pip install -r requirements.txt") from exc
    return HumanMessage, SystemMessage
