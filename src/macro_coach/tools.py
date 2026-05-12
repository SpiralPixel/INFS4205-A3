from __future__ import annotations

from .llm import get_llm, render_content
from .retrieval import RetrievalIndex
from .schemas import CoachState, ScreenshotFacts


def analyse_screenshot_or_case(state: CoachState, index: RetrievalIndex) -> CoachState:
    """Placeholder visual tool.

    The current scaffold uses labelled screenshot cases. Later, replace or augment this
    with OCR and a vision model that emits the same ScreenshotFacts schema.
    """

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
    state.evidence = index.retrieve(query, include_notes=include_notes, include_cases=include_cases, top_k=5)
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
