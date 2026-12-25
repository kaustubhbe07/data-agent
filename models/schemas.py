from pydantic import BaseModel, Field
from typing import Literal, Optional

class SQLQueryOutput(BaseModel):
    explanation: str = Field(
        description="Brief logic of which tables and columns are needed to answer the question."
    )
    sql_query: str = Field(
        description="A valid, executable PostgreSQL query without any markdown formatting or backticks."
    )

class isSafeOutput(BaseModel):
    safe: Literal["yes", "no"] = Field(
        description="Indicates whether the generated SQL query is safe to execute or not."
    )
    reason: str = Field( description="If the query is not safe, provide a brief explanation of why it is unsafe")

class PlotCodeOutput(BaseModel):
    chart_type: str = Field(
        description="The chosen chart type (e.g., bar, horizontal_bar, line, grouped_bar, pie, scatter)."
    )
    reasoning: str = Field(
        description="1 to 2 sentences explaining why this chart fits the user question and data."
    )
    python_code: str = Field(
        description="Valid, executable Python plotting code without markdown formatting or backticks."
    )


class RouteDecision(BaseModel):
    route: Literal["sql_only", "sql_and_plot", "plot_existing", "general"] = Field(
        description="Which agent workflow should handle the user's request."
    )
    curated_question: Optional[str] = Field(
        default=None,
        description="Self-contained rewritten user question (expanding shorthand and resolving follow-ups from history) when route is sql_only or sql_and_plot.",
    )
    chart_preferences: Optional[str] = Field(
        default=None,
        description="Chart type or styling hint if the user asked for one (e.g. 'bar', 'line', 'horizontal bar').",
    )
    reason: str = Field(
        description="Brief 1-sentence reason for choosing this route."
    )