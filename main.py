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
    )
    tools = await client.get_tools()
    agent = create_agent(
        model=model, 
        tools=tools,
        system_prompt="사용자 요청에 추가적인 질문은 하지 마세요.",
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