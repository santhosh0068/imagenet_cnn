"""
Streamlit Sentiment Chatbot -- Dual Provider (Gemini OR Ollama)
====================================================================
Same two-call architecture as before, but the LLM "brain" is now
swappable between Gemini (cloud, needs API key) and Ollama (local,
free, no key) via a single config flag at the top.

There are TWO separate LLM calls in this file -- clearly marked below:
  CALL #1 -- DETECTION: "what sentiment is this message?"
  CALL #2 -- GENERATION: "given that sentiment, write a reply"

Run:
  pip install streamlit openai
  # For Gemini:
  export GEMINI_API_KEY="your-key-here"
  # For Ollama:
  ollama pull llama3   (once, in your terminal, before running this)

  streamlit run app_dual.py
"""

import streamlit as st
import json
import os
from openai import OpenAI

import os
from openai import OpenAI



st.set_page_config(page_title="Sentiment-Aware Support Bot", page_icon="💬")


# ============================================================
# PROVIDER CONFIG -- switch the LLM brain here, nothing else changes
# ============================================================
PROVIDER = st.sidebar.selectbox("LLM Provider", ["gemini", "ollama"])

if PROVIDER == "gemini":
    from openai import OpenAI

    client = OpenAI(
        base_url="http://localhost:11434/v1",
        api_key="ollama"  # Dummy value
    )

    MODEL_NAME = "llama3.2"
    PROVIDER = "ollama"

elif PROVIDER == "ollama":
    client = OpenAI(
        base_url="http://localhost:11434/v1",
        api_key="ollama"   # dummy value -- Ollama doesn't check this, just needs a non-empty string
    )
    MODEL_NAME = "llama3"   # must match a model you've already pulled: `ollama pull llama3`

SENTIMENT_EMOJI = {'positive': '🙂', 'negative': '😟', 'neutral': '💬'}
SENTIMENT_COLOR = {'positive': 'green', 'negative': 'red', 'neutral': 'gray'}


# ============================================================
# LLM CALL #1 -- DETECTION
# The "brain" here is only asked ONE question: what sentiment is this?
# temperature=0 -- deterministic, same input should give same label
# ============================================================
def detect_sentiment_llm(text):
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a sentiment classifier for customer support messages. "
                    "Classify the message as exactly one of: positive, negative, neutral. "
                    "Respond with ONLY a JSON object: {\"sentiment\": \"...\", \"confidence\": 0.0-1.0}. "
                    "No other text, no markdown formatting, just the raw JSON object."
                )
            },
            {"role": "user", "content": text}
        ],
        temperature=0,
    )
    raw = response.choices[0].message.content.strip()
    # Ollama models sometimes wrap JSON in markdown fences even when told not to -- strip if present
    raw = raw.replace("```json", "").replace("```", "").strip()
    result = json.loads(raw)
    return result["sentiment"], result["confidence"]


# ============================================================
# LLM CALL #2 -- GENERATION
# The "brain" here is asked a DIFFERENT question: given that sentiment,
# what should I actually SAY back? This is a separate call because the
# detection call needs to be short/deterministic/parseable, while this
# call needs to be longer, natural, and creative -- different jobs.
# temperature=0.7 -- some natural variation in wording
# ============================================================
def generate_response_llm(user_message, sentiment, chat_history):
    tone_instructions = {
        'negative': "The customer is frustrated or upset. Apologize sincerely, "
                    "acknowledge their specific issue, and offer concrete next steps.",
        'positive': "The customer is happy or complimentary. Warmly thank them "
                    "and offer further help without being over-the-top.",
        'neutral': "The customer has a straightforward question or request. "
                   "Respond helpfully and directly."
    }

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a customer support agent. "
                    f"Detected customer sentiment: {sentiment}. "
                    f"{tone_instructions[sentiment]} "
                    "Keep responses to 1-3 sentences. Be genuine, not scripted-sounding."
                )
            },
            *chat_history,
            {"role": "user", "content": user_message}
        ],
        temperature=0.7,
    )
    return response.choices[0].message.content


# ============================================================
# CHAT UI
# ============================================================
st.title("💬 Sentiment-Aware Support Chatbot")
st.caption(f"Currently using **{PROVIDER}** ({MODEL_NAME}) as the LLM brain for both detection and generation.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "user" and "sentiment" in msg:
            s, c = msg["sentiment"], msg["confidence"]
            st.caption(f"{SENTIMENT_EMOJI[s]} Detected: **:{SENTIMENT_COLOR[s]}[{s}]** ({c:.0%}) -- via {PROVIDER} CALL #1")

user_input = st.chat_input("Type your message...")

if user_input:
    try:
        sentiment, confidence = detect_sentiment_llm(user_input)   # <-- LLM brain CALL #1 fires here
    except Exception as e:
        st.error(f"Detection call failed: {e}")
        st.stop()

    st.session_state.messages.append({
        "role": "user", "content": user_input,
        "sentiment": sentiment, "confidence": confidence
    })
    with st.chat_message("user"):
        st.markdown(user_input)
        st.caption(f"{SENTIMENT_EMOJI[sentiment]} Detected: **:{SENTIMENT_COLOR[sentiment]}[{sentiment}]** ({confidence:.0%}) -- via {PROVIDER} CALL #1")

    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[:-1]]

    try:
        response = generate_response_llm(user_input, sentiment, history)   # <-- LLM brain CALL #2 fires here
    except Exception as e:
        st.error(f"Generation call failed: {e}")
        st.stop()

    st.session_state.messages.append({"role": "assistant", "content": response})
    with st.chat_message("assistant"):
        st.markdown(response)


with st.sidebar:
    st.divider()
    st.subheader("Where the LLM brain is used")
    st.markdown(
        "**Call #1 -- Detection**\n"
        "Question asked: *\"What sentiment is this?\"*\n"
        "Deterministic (temperature=0), returns structured JSON.\n\n"
        "**Call #2 -- Generation**\n"
        "Question asked: *\"Given that sentiment, what should I say back?\"*\n"
        "Creative (temperature=0.7), returns natural reply text.\n\n"
        "Both calls go to the SAME provider/model selected above -- "
        "only the prompt and temperature differ between them."
    )
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()
