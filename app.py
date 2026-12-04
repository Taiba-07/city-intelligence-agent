from dotenv import load_dotenv
load_dotenv()

import os
import requests
import streamlit as st
from langchain.tools import tool
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage
from tavily import TavilyClient

# ---------------- PAGE SETUP ----------------
st.set_page_config(page_title="City Intelligence", page_icon="🌆", layout="centered")


# ---------------- HELPER FUNCTIONS ----------------
def fetch_weather(city):
    api_key = os.getenv("OPENWEATHER_API_KEY")
    url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"
    response = requests.get(url)
    data = response.json()

    if response.status_code != 200:
        return {"error": data.get("message", "Unable to fetch weather data.")}

    return {
        "temp": data["main"]["temp"],
        "feels_like": data["main"]["feels_like"],
        "humidity": data["main"]["humidity"],
        "wind": data["wind"]["speed"],
        "desc": data["weather"][0]["description"],
    }


def fetch_news(city):
    client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    response = client.search(
        query=f"latest news in {city}",
        topic="news",
        time_range="day",
        search_depth="advanced",
        max_results=3,
    )
    return response.get("results", [])


# ---------------- TOOLS (for Gemini) ----------------
@tool
def get_weather(name: str) -> str:
    """Generate a weather update of a city for a user."""
    data = fetch_weather(name)
    if "error" in data:
        return f"Error: {data['error']}"
    return f"The weather in {name}: {data['desc']} with a temperature of {data['temp']}°C."


@tool
def get_news(city: str) -> str:
    """Get latest news about a city"""
    results = fetch_news(city)
    if not results:
        return f"No news found for {city}"

    news_list = []
    for r in results:
        title = r.get("title", "No title")
        url = r.get("url", "")
        snippet = r.get("content", "")
        news_list.append(f"- {title}\n  Link: {url}\n  Summary: {snippet[:150]}")

    return f"Latest news in {city}:\n\n" + "\n\n".join(news_list)


# ---------------- AGENT (created once) ----------------
@st.cache_resource
def load_agent():
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    return create_agent(model=llm, tools=[get_weather, get_news])


agent = load_agent()


def get_text(message):
    """Safely get plain text from a Gemini reply."""
    content = message.content
    if isinstance(content, str):
        return content
    text = ""
    for part in content:
        if isinstance(part, dict) and part.get("type") == "text":
            text += part.get("text", "")
        elif isinstance(part, str):
            text += part
    return text


# ---------------- SESSION STATE ----------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.title("🌆 City Intelligence")
    st.write("Weather and latest news for any city.")
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.divider()
    st.caption("Try asking:")
    st.caption("• What's the weather in Mumbai?")
    st.caption("• Latest news in Delhi")
    st.caption("• Weather and news for Bhubaneswar")

# ---------------- MAIN UI ----------------
st.title("🌆 City Intelligence System")
tab_chat, tab_lookup = st.tabs(["💬 Chat", "🔎 Quick Lookup"])

# ---------- TAB 1: CHAT ----------
with tab_chat:
    # Show old messages
    for msg in st.session_state.messages:
        if isinstance(msg, HumanMessage):
            with st.chat_message("user"):
                st.markdown(msg.content)
        elif isinstance(msg, AIMessage):
            text = get_text(msg)
            if text.strip():
                with st.chat_message("assistant"):
                    st.markdown(text)

    # New message
    user_input = st.chat_input("Ask about weather or latest news...")

    if user_input:
        with st.chat_message("user"):
            st.markdown(user_input)

        st.session_state.messages.append(HumanMessage(content=user_input))

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = agent.invoke({"messages": st.session_state.messages})
                    # Agent returns the full updated history (with tool calls)
                    st.session_state.messages = response["messages"]
                    answer = get_text(response["messages"][-1])
                except Exception as e:
                    answer = f"Something went wrong: {e}"
            st.markdown(answer)

# ---------- TAB 2: QUICK LOOKUP ----------
with tab_lookup:
    city = st.text_input("Enter a city name", placeholder="e.g. Bhubaneswar")

    col1, col2 = st.columns(2)
    weather_clicked = col1.button("🌤️ Get Weather", use_container_width=True)
    news_clicked = col2.button("📰 Get News", use_container_width=True)

    if (weather_clicked or news_clicked) and not city.strip():
        st.warning("Please enter a city name first.")

    if weather_clicked and city.strip():
        with st.spinner("Fetching weather..."):
            data = fetch_weather(city)

        if "error" in data:
            st.error(data["error"])
        else:
            st.subheader(f"Weather in {city.title()}")
            st.write(f"**{data['desc'].title()}**")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Temperature", f"{data['temp']}°C")
            m2.metric("Feels like", f"{data['feels_like']}°C")
            m3.metric("Humidity", f"{data['humidity']}%")
            m4.metric("Wind", f"{data['wind']} m/s")

    if news_clicked and city.strip():
        with st.spinner("Fetching news..."):
            results = fetch_news(city)

        st.subheader(f"Latest news in {city.title()}")
        if not results:
            st.info("No news found for today.")
        else:
            for r in results:
                with st.container(border=True):
                    st.markdown(f"**[{r.get('title', 'No title')}]({r.get('url', '')})**")
                    st.write(r.get("content", "")[:200] + "...")