"""The look-again loop as a LangGraph graph.

loop.py is the reference used for the experiments. This version calls the same methods for every decision and every tool,
so both give the same result (tests/test_live_system.py compares them).
"""

from __future__ import annotations

from typing import Any, TypedDict

from sagedoc.agent.loop import LookAgainAgent
from sagedoc.types import Action, AgentResult, EvidenceItem, Step


class State(TypedDict, total=False):
    question: str
    E: list[EvidenceItem]
    draft: str
    ver: Any
    steps: list[Step]
    blocked: list[str]


def build_graph(agent: LookAgainAgent):
    from langgraph.graph import END, StateGraph

    def first_look(s: State) -> State:
        E, blocked = agent.first_evidence(s["question"]), []
        d, v = agent._draft_and_verify(s["question"], E, blocked)
        return {"E": E, "blocked": blocked, "draft": d, "ver": v, "steps": [Step(Action.ANSWER, "initial draft", v.score, d)]}

    def look_again(s: State) -> State:
        tool, detail = agent.use_tool(len(s["steps"]) - 1, s["question"], s["draft"], s["E"], s["ver"])
        d, v = agent._draft_and_verify(s["question"], s["E"], s["blocked"])
        return {"E": s["E"], "blocked": s["blocked"], "draft": d, "ver": v, "steps": s["steps"] + [Step(Action(tool), detail, v.score, d)]}

    def route(s: State) -> str:
        return "look_again" if agent.looks_again(s["draft"], s["ver"].score, s["steps"][0].draft, len(s["steps"]) - 1) else "end"

    g = StateGraph(State)
    g.add_node("first_look", first_look)
    g.add_node("look_again", look_again)
    g.set_entry_point("first_look")
    for node in ("first_look", "look_again"):
        g.add_conditional_edges(node, route, {"look_again": "look_again", "end": END})
    return g.compile()


def run_graph(agent: LookAgainAgent, question: str) -> AgentResult:
    s = build_graph(agent).invoke({"question": question})
    v, score, steps = s["ver"], s["ver"].score, s["steps"]
    if agent.cfg.final_reader_samples or agent.cfg.final_verifier_samples:
        score, detail = agent._final_score(question, s["draft"], s["E"], v)
        steps = steps + [Step(Action.ANSWER, detail, score, s["draft"])]
    return AgentResult(question, None, s["draft"], score, False, steps, s["E"], v.claims, s["blocked"])
