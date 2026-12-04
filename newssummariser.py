
from dotenv import load_dotenv
load_dotenv()

from langchain_tavily import TavilySearch
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 1. Tavily Search Tool
search_tool = TavilySearch(max_results=5)

# 2. Gemini Model
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# 3. Prompt Template
prompt = ChatPromptTemplate.from_template(
    """
    You are a helpful assistant.

    Summarize the following news into clear bullet points.
    Include the important developments and key facts.

    {news}
    """
)

# 4. Create Chain
chain = prompt | llm | StrOutputParser()

# 5. Search News
news_result = search_tool.invoke(
    {"query": "Latest AI news of 2026"}
)

# 6. Generate Summary
result = chain.invoke({"news": news_result})

# 7. Display Results
print(result)

# 8. Explore Tool Information
print(search_tool.name)
print(search_tool.description)
print(search_tool.args)
