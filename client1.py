import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient 
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import ToolMessage
import json

load_dotenv()

SERVERS = {
    "math": {
        "transport": "stdio",
        "command": "C:/Users/Asus/AppData/Local/Programs/Python/Python311/Scripts/uv.exe",
        "args":[
            "run",
            "fastmcp",
            "run",
            "C:/Projects/mcp-math-server/main.py"
        ]
    },
    "expense": {
        "transport":"streamable-http",
        "url":"https://pratham-expense-tracker.fastmcp.app/mcp"
}
}

async def main():
    client = MultiServerMCPClient(SERVERS)
    tools = await client.get_tools()

    print(tools)
    named_tools = {}
    for tool in tools:
        named_tools[tool.name] = tool

    #print(named_tools)

    llm = ChatOpenAI(model = "gpt-5")
    llm_with_tools = llm.bind_tools(tools)

    #prompt = "What is the product of 12 and 15 using math tool"
    #prompt1 = "Who is the president of the United States?"
    prompt2 = "Add an expense of 50 for groceries using the expense tool"
    response = await llm_with_tools.ainvoke(prompt2)

    if not getattr(response, "tool_calls", None):
        print(f"LLM Reply: {response.content}")
        return
    
    tool_messages = []
    for tc in response.tool_calls:
        selected_tool = tc["name"]
        selected_tool_args = tc.get("args") or {}
        selected_tool_id = tc["id"]

        # print(f"Selected tool: {selected_tool}")
        # print(f"Selected tool args: {selected_tool_args}")

        tool_result = await named_tools[selected_tool].ainvoke(selected_tool_args)
        #print(f"Tool result: {tool_result}")
        tool_messages.append(ToolMessage(tool_call_id=selected_tool_id, content=json.dumps(tool_result)))
        
        
        
        
    final_response =await llm_with_tools.ainvoke([prompt2, response, *tool_messages])
    print(f"Final response: {final_response.content}")

if __name__ == "__main__":
    asyncio.run(main())