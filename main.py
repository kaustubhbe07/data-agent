import sys
from pathlib import Path
from typing import Any, Literal, Optional

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dotenv import load_dotenv

load_dotenv(ROOT_DIR / ".env")

import pandas as pd
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.tracers.langchain import wait_for_all_tracers
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, interrupt
from utils.llm_pick import pick_llm
from models.state import OrchestratorState, SQLAgentState
from models.schemas import RouteDecision
from agents.sql_agent import generate_final_answer, sql_subgraph
from agents.plot_agent import _infer_column_role, plot_app


def route_request(state: OrchestratorState) -> dict[str, Any]:
    """
    Classify the user's request, curate the question for SQL, and route it.
    """
    has_existing_data = bool((state.query_data or {}).get("rows"))

    system_prompt = """
        You are the router for a multi-agent company data assistant.
        The company database covers customers, employees, products, orders,
        order items, and payments.

        AVAILABLE ROUTES
        - "sql_only": The user asks a business/data question and did NOT explicitly
          ask for a chart, plot, graph, or visualization.
        - "sql_and_plot": The user asks for data AND explicitly asks to plot, chart,
          graph, or visualize it (or asks for a new breakdown as a chart).
        - "plot_existing": The user asks to plot, visualize, or change the chart style
          of data already retrieved in the previous turn (e.g. "plot that",
          "make it a pie chart"). Only use this when HAS_EXISTING_DATA is true.
        - "general": Greetings, thanks, or questions unrelated to company data/charts.

        CURATION RULES (for "sql_only" and "sql_and_plot")
        1. Rewrite `curated_question` as 1-2 clear, self-contained sentences.
        2. Expand shorthand (e.g., "rev" -> "revenue", "mom" -> "month over month")
           and fix spelling/grammar without adding new filters, dates, or numbers.
        3. Resolve follow-up references (e.g., "what about 2024?") using recent
           conversation history.
        4. Keep vague terms ("best", "recent") and exact numbers/limits unchanged.
        5. For "general" or "plot_existing", set `curated_question` to null.

        ROUTING RULES
        1. If HAS_EXISTING_DATA is false, never return "plot_existing" (use "sql_and_plot").
        2. Extract `chart_preferences` if the user specifies a chart type or style
           (e.g. "horizontal bar", "line chart", "pie"); otherwise set it to null.
    """

    user_prompt = f"""
        HAS_EXISTING_DATA: {has_existing_data}
        USER MESSAGE: {state.user_question}
    """

    llm = pick_llm("low").with_structured_output(RouteDecision)
    decision = llm.invoke([
        SystemMessage(content=system_prompt),
        *state.messages[-6:],
        HumanMessage(content=user_prompt),
    ])

    selected_route = decision.route
    if selected_route == "plot_existing" and not has_existing_data:
        selected_route = "sql_and_plot"

    curated_question = (decision.curated_question or "").strip() or state.user_question

    return {
        "route": selected_route,
        "curated_question": curated_question,
        "chart_preferences": decision.chart_preferences,
        "output_of_sql_query": None,
        "sql_final_answer": None,
        "plot_summary": None,
        "wants_plot": False,
        "final_answer": None,
    }


def run_sql_agent(state: OrchestratorState) -> dict[str, Any]:
    """Execute SQL generation, safety check, and query execution without final answer LLM."""
    res = sql_subgraph.invoke({
        "messages": state.messages[-6:],
        "user_question": state.user_question,
        "curated_question": state.curated_question,
        "generate_answer": False,
    })

    early_error_answer = res.get("final_answer")
    updates: dict[str, Any] = {
        "curated_question": res.get("curated_question") or state.curated_question,
        "query_data": res.get("query_data"),
        "output_of_sql_query": res.get("output_of_sql_query"),
        "sql_final_answer": early_error_answer,
    }
    if early_error_answer:
        updates["messages"] = [
            HumanMessage(content=state.user_question),
            AIMessage(content=early_error_answer),
        ]
    return updates


def run_sql_answer(state: OrchestratorState) -> dict[str, Any]:
    """Format the natural-language answer from SQL output (runs in parallel with plotting when needed)."""
    sql_state = SQLAgentState(
        user_question=state.user_question,
        curated_question=state.curated_question,
        output_of_sql_query=state.output_of_sql_query,
    )
    res = generate_final_answer(sql_state)
    sql_answer = res.get("final_answer") or "No answer generated from sql agent"
    return {
        "sql_final_answer": sql_answer,
        "messages": [HumanMessage(content=state.user_question), AIMessage(content=sql_answer)],
    }


def _is_data_chartable(query_data: Optional[dict[str, Any]]) -> bool:
    """Quick in-memory check for whether SQL query results can be plotted."""
    data = query_data or {}
    columns = data.get("columns")
    rows = data.get("rows")
    if not columns or not rows or len(rows) < 2:
        return False

    df = pd.DataFrame(rows, columns=columns)
    return any(_infer_column_role(df[col])[0] == "numeric" for col in df.columns)


def ask_user_to_plot(state: OrchestratorState) -> dict[str, Any]:
    """
    Pause via LangGraph HITL interrupt and ask the user whether to plot the data.
    """
    user_reply = interrupt({
        "sql_answer": state.sql_final_answer,
        "prompt": "This data can be plotted. Would you like a chart? (yes/no, or specify a chart type): ",
    })

    reply = str(user_reply or "").strip()
    lower = reply.lower()

    if not lower or lower in {"n", "no", "nope", "skip", "cancel"} or lower.startswith(("no ", "no,")):
        return {"wants_plot": False}

    if lower in {"y", "yes", "yeah", "ok", "okay", "sure", "plot", "true"}:
        return {"wants_plot": True}

    return {
        "wants_plot": True,
        "chart_preferences": reply,
    }


def run_plot_agent(state: OrchestratorState) -> dict[str, Any]:
    """Invoke the plot_agent subgraph and record any generated chart artifact."""
    result = plot_app.invoke({
        "user_question": state.curated_question or state.user_question,
        "query_data": state.query_data,
        "chart_preferences": state.chart_preferences,
    })

    chart_path = result.get("chart_path")
    plot_summary = result.get("plot_summary") or "Chart generation finished."

    updated_artifacts = list(state.artifacts)
    if chart_path:
        updated_artifacts.append({
            "type": "chart",
            "path": chart_path,
            "chart_type": result.get("chart_type"),
            "summary": plot_summary,
        })

    return {
        "artifacts": updated_artifacts,
        "plot_summary": plot_summary,
        "messages": [AIMessage(content=plot_summary)],
    }


def handle_general(state: OrchestratorState) -> dict[str, Any]:
    """Handle greetings or general questions outside SQL/charting."""
    system_prompt = """
        You are a helpful company data assistant. Answer greetings or general
        questions briefly. Mention that you can answer questions about the
        company's customers, employees, products, orders, order items, and
        payments, and create static charts from those results.
    """
    response = pick_llm("low").invoke([
        SystemMessage(content=system_prompt),
        *state.messages[-6:],
        HumanMessage(content=state.user_question),
    ])
    reply = response.text if hasattr(response, "text") else str(response.content)
    reply = reply.strip()
    return {
        "final_answer": reply,
        "messages": [HumanMessage(content=state.user_question), AIMessage(content=reply)],
    }


def finalize_response(state: OrchestratorState) -> dict[str, Any]:
    """Combine SQL and plot outputs from the current turn into final_answer."""
    parts = [part for part in (state.sql_final_answer, state.plot_summary) if part]
    final_answer = "\n\n".join(parts) if parts else "Done."
    return {"final_answer": final_answer}


def route_after_classifier(
    state: OrchestratorState,
) -> Literal["run_sql_agent", "run_plot_agent", "handle_general"]:
    if state.route in ("sql_only", "sql_and_plot"):
        return "run_sql_agent"
    if state.route == "plot_existing":
        return "run_plot_agent"
    return "handle_general"


def route_after_sql(
    state: OrchestratorState,
) -> Literal["run_sql_answer", "finalize_response"] | list[str]:
    if state.sql_final_answer:
        return "finalize_response"
    if state.route == "sql_and_plot" and _is_data_chartable(state.query_data):
        return ["run_sql_answer", "run_plot_agent"]
    return "run_sql_answer"


def route_after_sql_answer(
    state: OrchestratorState,
) -> Literal["ask_user_to_plot", "finalize_response"]:
    if state.route == "sql_only" and _is_data_chartable(state.query_data):
        return "ask_user_to_plot"
    return "finalize_response"


def route_after_hitl(
    state: OrchestratorState,
) -> Literal["run_plot_agent", "finalize_response"]:
    if state.wants_plot:
        return "run_plot_agent"
    return "finalize_response"


# -----------------------------------------------------------graph-----------------------------------------------------------

builder = StateGraph(OrchestratorState)

builder.add_node("route_request", route_request)
builder.add_node("run_sql_agent", run_sql_agent)
builder.add_node("run_sql_answer", run_sql_answer)
builder.add_node("ask_user_to_plot", ask_user_to_plot)
builder.add_node("run_plot_agent", run_plot_agent)
builder.add_node("handle_general", handle_general)
builder.add_node("finalize_response", finalize_response)

builder.add_edge(START, "route_request")
builder.add_conditional_edges(
    "route_request",
    route_after_classifier,
    {
        "run_sql_agent": "run_sql_agent",
        "run_plot_agent": "run_plot_agent",
        "handle_general": "handle_general",
    },
)
builder.add_conditional_edges(
    "run_sql_agent",
    route_after_sql,
    {
        "run_sql_answer": "run_sql_answer",
        "run_plot_agent": "run_plot_agent",
        "finalize_response": "finalize_response",
    },
)
builder.add_conditional_edges(
    "run_sql_answer",
    route_after_sql_answer,
    {
        "ask_user_to_plot": "ask_user_to_plot",
        "finalize_response": "finalize_response",
    },
)
builder.add_conditional_edges(
    "ask_user_to_plot",
    route_after_hitl,
    {
        "run_plot_agent": "run_plot_agent",
        "finalize_response": "finalize_response",
    },
)
builder.add_edge("run_plot_agent", "finalize_response")
builder.add_edge("finalize_response", END)
builder.add_edge("handle_general", END)

main_app = builder.compile(checkpointer=MemorySaver())


def save_mermaid_graph(output_path: Path = ROOT_DIR / "graphs" / "main_graph.md") -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mermaid = main_app.get_graph().draw_mermaid()
    output_path.write_text(f"```mermaid\n{mermaid}\n```\n", encoding="utf-8")
    return output_path


def run_cli(thread_id: str = "cli-session") -> None:
    """Interactive CLI supporting multi-turn follow-ups and HITL plot confirmation."""
    config = {"configurable": {"thread_id": thread_id}}
    print("Data Agent ready. Type 'exit' or 'quit' to stop.\n")

    while True:
        question = input("You: ").strip()
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            break

        result = main_app.invoke({"user_question": question}, config=config)
        shown_sql_during_hitl = False

        while "__interrupt__" in result:
            payload = result["__interrupt__"][0].value
            if isinstance(payload, dict):
                if payload.get("sql_answer") and not shown_sql_during_hitl:
                    print(f"\nAssistant:\n{payload['sql_answer']}\n")
                    shown_sql_during_hitl = True
                prompt_text = payload.get("prompt", "Proceed? ")
            else:
                prompt_text = str(payload)

            reply = input(prompt_text).strip()
            result = main_app.invoke(Command(resume=reply), config=config)

        if shown_sql_during_hitl:
            if result.get("plot_summary"):
                print(f"\nAssistant:\n{result['plot_summary']}\n")
        else:
            print(f"\nAssistant:\n{result.get('final_answer', 'Done.')}\n")


if __name__ == "__main__":
    main_app.get_graph().print_ascii()
    save_mermaid_graph()
    try:
        run_cli("thread-2")
    finally:
        wait_for_all_tracers()
    