import uuid
import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage
from main import SmartdeskAIAssistant
from logger import setup_logger

logger = setup_logger("smartdesk-ai.streamlitmain")

if("assistant" not in st.session_state):
    st.session_state.assistant = SmartdeskAIAssistant()

st.set_page_config(page_title="SmartDesk AI Agent", page_icon="🤖")
st.title("SmartDesk AI Agent")

# Initialize session state variables
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "pending_interrupt" not in st.session_state:
    st.session_state.pending_interrupt = None
if "result" not in st.session_state:
    st.session_state.result = None
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render existing chat history
for msg in st.session_state.messages:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        if(getattr(msg, "content", None) is not None):
            st.markdown(msg.content)
        else:
            st.markdown(msg)

config = {"configurable": {"thread_id": st.session_state.thread_id}}

def run_or_resume(query: str):
    output = st.session_state.assistant.invoke_graph(query=query, config=config)
    if "__interrupt__" in output and output["__interrupt__"]:
        logger.info("Interrupt detected. Pausing execution and awaiting user input... %s", output["__interrupt__"])
        st.session_state.pending_interrupt = output["__interrupt__"]
        st.session_state.result = output["__interrupt__"]
    else:
        st.session_state.pending_interrupt = None
        st.session_state.result = output

# Handle new user input
if prompt := st.chat_input("Ask the agent something..."):
    # Display and store user message
    user_msg = HumanMessage(content=prompt)
    st.session_state.messages.append(user_msg)
    with st.chat_message("user"):
        st.markdown(prompt)

    # Invoke the LangGraph agent
    
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            #result = graph.invoke({"messages": [user_msg]}, config=config)
            #ai_msg = result["messages"][-1]
            #st.markdown(ai_msg.content)
            #result = assistant.ask(prompt)
            if st.session_state.pending_interrupt is None:
                run_or_resume(prompt)
                #st.rerun()
            else:
                logger.info("passing back HILT response")
                run_or_resume(prompt)
                #st.rerun()
                #st.markdown(st.session_state.pending_interrupt)
    
            if st.session_state.result:
                st.markdown(st.session_state.result)
            

    # Store assistant response
    st.session_state.messages.append(st.session_state.result)
