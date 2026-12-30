"""
main.py — SmartDesk-AI Assistant entry point.

"""

import argparse
import uuid
import os
from dotenv import load_dotenv

from agents.prompts import EMAIL_INTERRUPT, JIRA_CONFIRMATION_INTERRUPT
load_dotenv()
#os.environ["LANGSMITH_TRACING"] = "true"
#os.environ["LANGSMITH_API_KEY"] = os.environ.get("LANGSMITH_API_KEY", "")
#os.environ["LANGSMITH_PROJECT"] ="smartdesk-ai-agent"

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.types import Command
import sys
from openai import OpenAI


sys.path.append("C:/Users/aditi/workspace_uplevel/SmartDeskAI/SmartDeskAIAgent/smartdesk-ai/smartdesk-ai")  # Add the path to your module

from graph import build_graph
from logger import setup_logger

logger = setup_logger("smartdesk-ai.main")

openai_client = OpenAI()


SAFE_FALLBACK = (
    "I'm sorry, I can only answer questions about IT support or create/inquire about a JIRA ticket. "
)


def moderation_check(query):
    """Use OpenAI Moderation API to flag harmful content (free)."""
    mod_response = openai_client.moderations.create(input=query)
    result = mod_response.results[0]
    if result.flagged:
        cats = [c for c, v in result.categories.model_dump().items() if v]
        return SAFE_FALLBACK, f"moderation:{cats}"
    return None, None

class SmartdeskAIAssistant:
    """Wires the compiled graph to CLI"""

    def __init__(self):
        logger.info("Initializing SmartDesk-AI Assistant...")
        self.graph = build_graph()

        png_bytes = self.graph.get_graph().draw_mermaid_png()
        with open("agent_graph.png", "wb") as f:
            f.write(png_bytes)

        self.thread_id = str(uuid.uuid4())

    @property
    def _config(self):
        return {"configurable": {"thread_id": self.thread_id}}

    def reset(self):
        """Start a fresh conversation thread."""
        self.thread_id = str(uuid.uuid4())
        logger.info("Conversation reset (thread: %s)", self.thread_id[:8])

    def is_email_valid(self, email: str) -> bool:
        """Check if the provided email is valid."""
        import re
        if(email == ""):
            return False
        email_regex = r'^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$'
        return re.match(email_regex, email) is not None


    def invoke_graph(self, query, config) -> str:
        """Invoke the graph with a query and return the final answer."""
        logger.info("Config value: %s", config)
        #self._config = config
        if (("yes" not in query.lower()) and ("no" not in query.lower()) and (not self.is_email_valid(query))):
            result = self.graph.invoke(
                {"messages": [HumanMessage(content=query)], "user_query": query},
                config,
            )
        elif self.is_email_valid(query):
            logger.info("Resuming graph with user email: %s", query)
            result = self.graph.invoke(Command(resume={"user_email": query}),  config)
        else:
            logger.info("Resuming graph with user input for jira confirmation: %s", query)
            result = self.graph.invoke(Command(resume=query),  config)
            answer = result.get("final_answer", "Sorry, I could not process your request.")
            logger.info("Final answer: %s", answer)
            return answer

        answer = {}
        while(True):
            snapshot = self.graph.get_state(config)
            if not any(getattr(task, "interrupts", None) for task in snapshot.tasks):
                break
            prompt = None
            for task in snapshot.tasks:
                if not getattr(task, "interrupts", None):
                    continue
                for intr in task.interrupts:
                    logger.info("HITL interrupt detected: %s", intr.value)
                    logger.info("Config value: %s", config)

                    prompt = intr.value
                    answer['__interrupt__'] = prompt
                    break
            if prompt:
                break

        logger.info("answer dict: %s", str(answer))
        if(answer and answer.get('__interrupt__', None)):
            return answer
        else:
            answer = result.get("final_answer", "Sorry, I could not process your request.")
            return answer

    def ask(self, query: str) -> str:
        """Send a query through the graph, handling any HITL interrupts."""

        result_moderation, reason = moderation_check(query)

        if result_moderation is not None:
            return result_moderation
    
        result = self.graph.invoke(
            {"messages": [HumanMessage(content=query)], "user_query": query},
            self._config,
        )
        #logger.info("Initial graph result: %s", result)

        res_2 = None
        final_res = None
        is_valid_email_avail = False
        if ("__interrupt__" in result and "Should I create" in result["__interrupt__"][0].value):
            is_valid_email_avail = True
            res_2 = result
            
        if not is_valid_email_avail and "__interrupt__" in result:
            #print("Interrupt 1 Payload:", result["__interrupt__"][0].value)
            input_1 = None
            while not input_1 or not self.is_email_valid(input_1):
                input_1 = input(EMAIL_INTERRUPT)
                if not self.is_email_valid(input_1):
                    print("Invalid email format. Please try again.")

            res_2 = self.graph.invoke(
                Command(resume={"user_email": input_1}),
                config=self._config,
            )
            result = res_2
        if res_2 and "__interrupt__" in res_2:
                #print("Interrupt 2 Payload:", res_2["__interrupt__"][0].value)

                input_2 = input(JIRA_CONFIRMATION_INTERRUPT)
                final_res = self.graph.invoke(Command(resume=input_2), config=self._config)

        if (not final_res):
            answer = result.get("final_answer", "Sorry, I could not process your request.")
        else:
            answer = final_res.get("final_answer", "Sorry, I could not process your request.")

        return answer


# ── Interactive CLI loops ───────────────────────────────────

def run_text_loop(assistant: SmartdeskAIAssistant):
    """REPL: type queries, get agent responses."""
    logger.info("SmartDesk-AI — Text mode")
    logger.info("Type a query and press Enter. Commands: reset | quit")

    while True:
        try:
            query = input("\nYou > ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not query:
            continue
        if query.lower() in ("quit", "exit", "q"):
            break
        if query.lower() == "reset":
            assistant.reset()
            continue

        answer = assistant.ask(query)
        logger.info("SmartDesk-AI: %s", answer)

    logger.info("Goodbye — have a good Day!")


# ── Entrypoint ──────────────────────────────────────────────
agent = SmartdeskAIAssistant()

def main():
    parser = argparse.ArgumentParser(description="SmartDesk-AI Assistant")
    parser.add_argument("--voice",     action="store_true", help="Full voice: mic + speaker")
    parser.add_argument("--voice-out", action="store_true", help="Text input + voice output")
    parser.add_argument("--tts-voice", default="nova",      help="TTS voice (default: nova)")
    args = parser.parse_args()

    speak = args.voice or args.voice_out
    run_text_loop(agent)



if __name__ == "__main__":
    main()
