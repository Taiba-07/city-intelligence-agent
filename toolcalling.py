from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from rich import print

# 1. Create a custom tool
@tool
def get_text_length(text: str) -> int:
    """Returns the number of characters in a given text."""
    return len(text)

# 2. Store the tool
tools = {
    "get_text_length": get_text_length
}

# 3. Initialize Gemini
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# 4. Bind the tool
llm_with_tool = llm.bind_tools([get_text_length])

# 5. Message history
message = []

# 6. Take user input
prompt = input("You: ")
message.append(HumanMessage(content=prompt))

# 7. Invoke Gemini
result = llm_with_tool.invoke(message)
message.append(result)

# 8. Execute requested tools
if result.tool_calls:
    for tool_call in result.tool_calls:
        tool_name = tool_call["name"]
        tool_message = tools[tool_name].invoke(tool_call)
        message.append(tool_message)

    # 9. Get final response from Gemini
    result = llm_with_tool.invoke(message)

# 10. Display response
print(result.content)
