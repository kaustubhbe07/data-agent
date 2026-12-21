from pydantic import BaseModel, Field
from typing import Literal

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