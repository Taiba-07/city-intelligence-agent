from dotenv import load_dotenv
load_dotenv()

import os
import requests
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from tavily import TavilyClient
from langchain.agents import create_agent


#StEP-1 -- cREATING CUSTOM TOOLS

# 1. Weather tool

@tool
def get_weather(name: str) -> str:
    """Generate a weather update of a city for a user."""

    API_KEY = os.getenv("OPENWEATHER_API_KEY")

    url = f"https://api.openweathermap.org/data/2.5/weather?q={name}&appid={API_KEY}&units=metric"

    response = requests.get(url)
    data = response.json()

    if data["cod"] != 200:
        return f"Error: {data.get('message', 'Unable to fetch weather data.')}"

    temp = data["main"]["temp"]
    desc = data["weather"][0]["description"]

    return f"The weather in {name}: {desc} with a temperature of {temp}°C."


# 2. Tavily news search tool

tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


@tool
def get_news(city: str) -> str:
    """Get latest news about a city"""

    response = tavily_client.search(
        query=f"latest news in {city}",
        topic="news",
        time_range="day",
        search_depth="advanced",
        max_results=3
    )

    results = response.get("results", [])

    if not results:
        return f"No news found for {city}"

    news_list = []

    for r in results:
        title = r.get("title", "No title")
        url = r.get("url", "")
        snippet = r.get("content", "")

        news_list.append(
            f"- {title}\n  Link: {url}\n  Summary: {snippet[:150]}"
        )

    return f"Latest news in {city}:\n\n" + "\n\n".join(news_list)


#STEP-2 -BINDING CREATED TOOL WITH LLM

# Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")


# STEP-3 - CREATE AGENT AND CONNECT TOOLS

agent = create_agent(
    model=llm,
    tools=[get_weather, get_news]
)


# STEP-4 - AGENT LOOP

print("\nCity Agent || Ask me about weather or latest news.")
print("Type 'exit' to quit.\n")

while True:

    user_input = input("You: ")

    if user_input.lower() == "exit":
        print("Goodbye!")
        break

    # Get the agent's response
    response = agent.invoke(
        {"messages": [{"role": "user", "content": user_input}]}
    )

    # Display only the final chatbot response
    print("\nAssistant:", response["messages"][-1].text)
    print()

# # Register available tools
# tools = {
#     "get_weather": get_weather,
#     "get_news": get_news
# }

# # TOOL BINDING:
# # Making both tools available to Gemini
# llm_with_tools = llm.bind_tools([get_weather, get_news])


# #AGENT LOOP - VERY IMPORTANT

# # Stores the conversation history
# messages = []

# print("\nCity Intelligence Chatbot")
# print("Ask me about weather or latest news.")
# print("Type 'exit' to quit.\n")

# while True:

#     user_input = input("You: ")

#     if user_input.lower() == "exit":
#         print("Goodbye!")
#         break

#     # Add user's message to conversation history
#     messages.append(HumanMessage(content=user_input))

#     #tools ka results

#     while True:

#         # TOOL CALLING:
#         # Gemini decides whether a tool is required
#         result = llm_with_tools.invoke(messages)

#         # Store Gemini's response
#         messages.append(result)

#         #if tools are called, execute them and append the results to messages

#         if result.tool_calls:

#             for tool_call in result.tool_calls:

#                 tool_name = tool_call["name"]

#                 # TOOL EXECUTION:
#                 # Python executes the tool selected by Gemini
#                 tool_result = tools[tool_name].invoke(tool_call)

#                 # TOOL RESPONSE:
#                 # Send the tool result back to Gemini
#                 messages.append(
#                     ToolMessage(
#                         content=str(tool_result),
#                         tool_call_id=tool_call["id"]
#                     )
#                 )
#             # Ask Gemini to generate the final answer using tool results
#             continue

#         else:
#             # FINAL RESPONSE:
#             print(f"\nAssistant: {result.text}\n")

#             break
