"""Optional LangGraph version of the same loop (for the job-skills story and a nicer trace UI).

The plain-Python loop in loop.py is the reference implementation used for experiments,
because it is easier to test and to reason about for the conformal guarantee.
This graph calls the same methods, so both give identical results.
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
    t: int
    steps: list[Step]
    blocked: list[str]


def build_graph(agent: LookAgainAgent):
    from langgraph.graph import END, StateGraph

    def retrieve(s: State) -> State:
        E = [agent._screen(EvidenceItem(page=p, retrieval_score=sc))
             for p, sc in agent.retriever.search(s["question"], agent.rcfg.top_k)]
        return {"E": E, "t": 0, "steps": [], "blocked": []}

    def draft_verify(s: State) -> State:
        d, v = agent._draft_and_verify(s["question"], s["E"], s["blocked"])
        return {"draft": d, "ver": v, "steps": s["steps"] + [Step(Action.ANSWER, "draft", v.score, d)]}

    def look_again(s: State) -> State:
        tool = agent.cfg.policy[s["t"] % len(agent.cfg.policy)]
        if tool == "zoom":
            agent._zoom(s["E"], s["ver"])
        elif tool == "switch_modality":
            agent._switch(s["E"])
        else:
            agent._more(s["question"], s["draft"], s["E"])
        return {"t": s["t"] + 1}

    def route(s: State) -> str:
        if s["ver"].score >= agent.cfg.stop_score or s["t"] >= agent.cfg.budget:
            return "end"
        return "look_again"

    g = StateGraph(State)
    g.add_node("retrieve", retrieve)
    g.add_node("draft_verify", draft_verify)
    g.add_node("look_again", look_again)
    g.set_entry_point("retrieve")
    g.add_edge("retrieve", "draft_verify")
    g.add_conditional_edges("draft_verify", route, {"look_again": "look_again", "end": END})
    g.add_edge("look_again", "draft_verify")
    return g.compile()


def run_graph(agent: LookAgainAgent, question: str) -> AgentResult:
    s = build_graph(agent).invoke({"question": question})
    v = s["ver"]
    return AgentResult(question, None, s["draft"], v.score, False, s["steps"], s["E"], v.claims, s["blocked"])
