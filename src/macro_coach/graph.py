from __future__ import annotations

from typing import Callable

from .retrieval import RetrievalIndex
from .schemas import CoachState
from .tools import analyse_screenshot_or_case, finalise_answer, generate_answer, retrieve_evidence, verify_answer


def run_agent(state: CoachState, index: RetrievalIndex | None = None) -> CoachState:
    index = index or RetrievalIndex()

    try:
        from langgraph.graph import END, StateGraph
    except ImportError:
        return _run_fallback(state, index)

    def node(fn: Callable[[CoachState, RetrievalIndex], CoachState]):
        def wrapped(raw_state: dict) -> dict:
            current = CoachState.model_validate(raw_state)
            updated = fn(current, index)
            return updated.model_dump()

        return wrapped

    def answer_node(raw_state: dict) -> dict:
        return generate_answer(CoachState.model_validate(raw_state)).model_dump()

    def verify_node(raw_state: dict) -> dict:
        current = CoachState.model_validate(raw_state)
        if current.variant == "no_verifier":
            return current.model_dump()
        return verify_answer(current).model_dump()

    def final_node(raw_state: dict) -> dict:
        return finalise_answer(CoachState.model_validate(raw_state)).model_dump()

    graph = StateGraph(dict)
    graph.add_node("analyse_screenshot", node(analyse_screenshot_or_case))
    graph.add_node("retrieve_evidence", node(retrieve_evidence))
    graph.add_node("generate_answer", answer_node)
    graph.add_node("verify_answer", verify_node)
    graph.add_node("finalise_answer", final_node)

    graph.set_entry_point("analyse_screenshot")
    graph.add_edge("analyse_screenshot", "retrieve_evidence")
    graph.add_edge("retrieve_evidence", "generate_answer")
    graph.add_edge("generate_answer", "verify_answer")
    graph.add_edge("verify_answer", "finalise_answer")
    graph.add_edge("finalise_answer", END)

    app = graph.compile()
    result = app.invoke(state.model_dump())
    return CoachState.model_validate(result)


def _run_fallback(state: CoachState, index: RetrievalIndex) -> CoachState:
    state = analyse_screenshot_or_case(state, index)
    state = retrieve_evidence(state, index)
    state = generate_answer(state)
    if state.variant != "no_verifier":
        state = verify_answer(state)
    return finalise_answer(state)
