from __future__ import annotations

import re

from .retrieval import RetrievalIndex
from .schemas import CoachState, RetrievedEvidence, ScreenshotFacts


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


def plan_answer(state: CoachState) -> CoachState:
    primary_evidence = state.evidence
    if state.case_id:
        exact_case = [item for item in state.evidence if item.id == state.case_id]
        other_evidence = [item for item in state.evidence if item.id != state.case_id]
        primary_evidence = exact_case + other_evidence

    action = _infer_action(state.question, primary_evidence[:1] or state.evidence, state.screenshot_facts.risk_notes)
    why, next_steps = _action_guidance(action)
    evidence_lines = []
    for item in state.evidence[:3]:
        label = item.metadata.get("title", item.id)
        evidence_lines.append(f"- {label}: {item.text.splitlines()[0]}")

    preference = ""
    if state.memory.preferred_style:
        preference = f" I am weighting this toward your {state.memory.preferred_style} preference."

    state.draft_answer = (
        f"Recommended action: {action}.\n\n"
        f"Why: {why}{preference}\n\n"
        "Next 30-60 seconds:\n"
        f"{next_steps}\n\n"
        "Top evidence:\n"
        + ("\n".join(evidence_lines) if evidence_lines else "- No retrieved evidence in this variant.")
    )
    return state


def verify_answer(state: CoachState) -> CoachState:
    notes: list[str] = []
    if not state.evidence and state.variant != "plain":
        notes.append("No evidence retrieved; answer should be treated as low confidence.")
    if state.screenshot_facts.risk_notes and state.draft_answer:
        if "fog" not in state.draft_answer.lower() and "alone" not in state.draft_answer.lower():
            notes.append("Draft answer may not address screenshot risk cues.")
    if state.memory.preferred_style and state.draft_answer:
        if state.memory.preferred_style.lower() not in state.draft_answer.lower():
            notes.append("Draft answer did not mention the user's style preference.")
    state.verifier_notes = notes
    return state


def finalise_answer(state: CoachState) -> CoachState:
    answer = state.draft_answer or "I could not produce an answer."
    if state.variant != "no_verifier" and state.verifier_notes:
        answer += "\n\nVerifier notes:\n" + "\n".join(f"- {note}" for note in state.verifier_notes)
    state.final_answer = answer
    return state


def _infer_action(question: str, evidence: list[RetrievedEvidence], risk_notes: list[str]) -> str:
    text = " ".join([question] + [item.text for item in evidence] + risk_notes).lower()
    if "look_for_pick" in text or "enemy_low_health" in text or "pick window" in text:
        return "look for a controlled pick, but avoid overcommitting into turret or missing enemies"
    if "catch_wave_then_recall" in text:
        return "catch the nearby wave, then recall to spend gold"
    if "crash_wave" in text or "finish pushing" in text or "shove the wave" in text:
        return "crash the wave first, then use the tempo for recall or map movement"
    if "catch_wave" in text or "incoming_wave" in text or "collecting it" in text:
        return "stay mid and catch the incoming wave"
    if "recall" in text or "unspent_gold" in text:
        return "recall on this tempo window and spend gold"
    if any(term in text for term in ["low hp", "low health", "unsafe_facecheck", "face-check", "alone near river"]):
        return "reset first, then return with teammates for vision"
    if "lane_priority" in text or "pushed mid" in text or re.search(r"\brotate\b", text):
        return "push the wave, then rotate with your jungler"
    if "side_wave" in text or "large bot wave" in text:
        return "catch the safe wave, then reset before grouping"
    if "ward" in text or "vision" in text:
        return "ward only with ally support and a safe path"
    return "choose the lower-risk tempo play and ask for missing context if unsure"


def _action_guidance(action: str) -> tuple[str, str]:
    if "controlled pick" in action:
        return (
            "the enemy mid appears punishable, but the nearby turret and missing-map risk make this a controlled window rather than a guaranteed all-in.",
            "1. Thin or stabilise the wave first if needed.\n"
            "2. Threaten the enemy while tracking turret range and missing enemies.\n"
            "3. Back out if the enemy reaches safety or jungle pressure is unknown.",
        )
    if "catch the nearby wave" in action:
        return (
            "there is safe farm arriving near Katarina's side of mid, and converting that wave before resetting preserves gold and experience.",
            "1. Last-hit the incoming wave safely.\n"
            "2. Avoid chasing away from the wave unless the kill is free.\n"
            "3. Recall after the wave is collected if you have meaningful gold to spend.",
        )
    if "catch the incoming wave" in action:
        return (
            "the wave is moving toward Katarina, so leaving lane immediately would give up reliable gold and experience.",
            "1. Stay in lane long enough to collect the wave.\n"
            "2. Keep distance from enemy threat while farming.\n"
            "3. Decide on recall or movement after the wave is handled.",
        )
    if "crash the wave" in action:
        return (
            "the wave can be pushed into the enemy turret, creating tempo and denying the enemy mid laner farm.",
            "1. Clear the remaining minions quickly.\n"
            "2. Let the wave reach the enemy turret.\n"
            "3. Use the crash timing to recall, move river, or pressure the map.",
        )
    if "recall" in action:
        return (
            "the lane state is quiet enough to convert unspent gold into items without losing too much tempo.",
            "1. Recall immediately if the wave is already safe.\n"
            "2. Buy around the next likely fight or lane breakpoint.\n"
            "3. Return before the next wave or objective setup.",
        )
    return (
        "the situation does not clearly support a high-risk play, so the safest macro choice is to preserve tempo and avoid unnecessary losses.",
        "1. Stabilise the wave.\n2. Check missing enemies.\n3. Choose the next move after more context is available.",
    )
