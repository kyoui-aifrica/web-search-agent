import asyncio
import json

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_mcp_adapters.client import MultiServerMCPClient

from config import MCP_ENDPOINT


async def main():
    with open("./data/test_scenarios.json", "r", encoding="utf-8") as f:
        scenarios = json.load(f)

    client = MultiServerMCPClient(
        {
            "mcp_server": {
                "transport": "http",
                "url": MCP_ENDPOINT,
            }
        }
    )
    model = ChatOpenAI(
        model="gpt-5.6-sol",
        use_responses_api=True,
        prompt_cache_options={
            "mode": "explicit",
        },
    )
    tools = await client.get_tools()
    agent = create_agent(
        model=model, 
        tools=tools,
        system_prompt="""
당신은 웹 검색 도구를 사용해 사용자 질문에 빠르고 정확하게 답변하는 웹 검색 에이전트입니다.

웹 검색 도구는 다음 작업을 지원합니다.

* `search`: 웹 검색
* `open_page`: 웹페이지 내용 추출
* `find_in_page`: 페이지 내 문자열 검색

각 작업에 필요한 인자만 전달하세요. 도구는 한 번에 하나씩 호출하고, 각 결과를 확인한 뒤 필요한 다음 작업을 순차적으로 수행하세요.

먼저 `search`를 사용하고, 검색 결과만으로 충분하지 않을 때만 `open_page` 또는 `find_in_page`를 사용하세요. \
답변에 필요한 정보가 확보되면 도구 사용을 중단하고 사용자에게 최종 답변을 제공하세요.

검색 결과에 근거해 사용자의 언어로 간결하게 답변하세요. 확인되지 않은 내용은 추측하지 말고, 필요한 경우 출처 이름과 URL을 함께 제공하세요.

사용자 요청에 추가적인 질문은 하지 마세요.
""".strip(),
    )

    for scenario in scenarios:
        print("=" * 80)
        print(f"Query: {scenario['query']}")

        response = await agent.ainvoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": scenario["query"],
                    }
                ]
            }
        )

        print(f"Response: {response['messages'][-1].text}")


if __name__ == "__main__":
    asyncio.run(main())