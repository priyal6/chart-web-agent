import os 
from typing import Literal
from dotenv import load_dotenv

from fastapi import FastAPI,  HTTPException
from fastapi.responses import FileResponse
from langchain.agents import create_agent
from langchain_tavily import TavilySearch
from pydantic import BaseModel, Field
from langgraph.checkpoint.memory import InMemorySaver
load_dotenv()

app = FastAPI(title="Chart Search Agent")

class UserRequest(BaseModel):
    question: str = Field(min_length=1)
    thread_id: str = Field(min_length=1)

class ChartPoint(BaseModel):
    label: str = Field(
        description="Human-readable labe, such as a company, country, month or year."
    )
    value: float = Field(
        description="Numeric value associated with the label."
    )

class ChartResponse(BaseModel):
    response_type: Literal["chart", "text"]

    chart_type: Literal["bar", "line", "pie"] | None = Field(
        default=None,
        description="Chart type. Use nll when response_type is text."
    )

    title: str

    summary: str = Field(
        description="A brief explanation of what the results show."
    )

    unit: str | None = Field(
        default=None,
        description="Unit such as USD, percent, millions, count or degree Celsius."
    )

    data: list[ChartPoint] | None = Field(
        default_factory=list,
        description="Ordered chart data. empty when response_type is text."
    )

    source: list[str] = Field(
        default_factory=list,
        description="Source URLs used to construct the answer."
    )

search_tool = TavilySearch(
    max_results=5,
    topic="general",
    include_answer=True,
    include_raw_content=False,
)


SYSTEM_PROMPT = """
You are a research and chart-generation agent.

Your job is to answer the user's question using current web information
when necessary.

Rules:

1. Use the Tavily search tool for current, external or factual information.
2. Never invent numeric data.
3. Only create a chart when the search results contain comparable numeric data.
4. Use:
   - bar charts for category comparisons;
   - line charts for ordered trends, especially dates and years;
   - pie charts only for parts of one meaningful total.
5. Return response_type="text" when the available information cannot support
   a reliable chart.
6. Keep chart labels short and readable.
7. Put numeric values in the value field, not formatted strings.
8. State the measurement unit separately.
9. Include the URLs of the sources actually used.
10. Sort time-series data chronologically.
11. Do not place unsupported estimates into the chart.
"""

model_name = os.getenv("MODEL_NAME", "openai:gpt-4.1-mini")

checkpointer = InMemorySaver()

agent = create_agent(
    model=model_name,
    tools=[search_tool],
    system_prompt=SYSTEM_PROMPT,
    response_format=ChartResponse,
    checkpointer = checkpointer,
)


@app.get("/")
def home():
    return FileResponse("static/index.html")

@app.post("/ask", response_model=ChartResponse)
def ask_agent(request: UserRequest) -> ChartResponse:
    try:
        result = agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": request.question,
                    }
                ]
            },
            config={
                "configurable": {
                    "thread_id": request.thread_id,
                },
                "run_name": "generate-web_chart",
            }
        )

        structured_response = result.get("structured_response")

        if structured_response is None:
            raise RuntimeError(
                "The agent did not return a structured response."
            )
        return structured_response

    except Exception as e:
        print(f"Agent error: {e}")

        raise HTTPException(
            status_code=500,
            detail=str(e),
        ) from e