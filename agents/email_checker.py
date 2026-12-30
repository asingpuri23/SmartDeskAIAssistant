from langgraph.types import interrupt, Command
from agents.prompts import EMAIL_INTERRUPT, JIRA_CONFIRMATION_INTERRUPT
from state import SmartdeskAIState
from logger import setup_logger
from typing import Literal

logger = setup_logger("smartdeskai.email_checker")

def is_email_valid(email: str) -> bool:
    """Check if the provided email is valid."""
    import re
    if(email == ""):
        return False
    email_regex = r'^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$'
    return re.match(email_regex, email) is not None

def email_checker_node(state: SmartdeskAIState) -> dict:
    """Check if email is present in the state. If not, prompt the user for email and store it in the state."""

    max_attempt_for_email = 3
    attempts = state.get("max_iterations", 0)
    user_email_val = state.get("user_email", "")
    if( state.get("user_email", "") == "" and attempts < max_attempt_for_email and is_email_valid(user_email_val) == False):
                    logger.info("User email not found in state. Prompting user for email...")
                    user_email_response = interrupt(EMAIL_INTERRUPT)
                    user_email_val = user_email_response.get("user_email", "")
                    state["user_email"] = user_email_response.get("user_email", "")
                    logger.info(f"User email set to: {state['user_email']}")
    attempts += 1
    if( state.get("user_email", "") == ""):
                    logger.info("User email not provided after multiple attempts. Exiting email checker agent.")
                    return {"user_email": "", "max_iterations": attempts}
    
    return {"user_email": user_email_val, "max_iterations": attempts}

def email_or_jira_checker(state: SmartdeskAIState) -> Command[Literal["jira_agent_node", "email_checker_node"]]:
    user_email_val = state.get("user_email", "")
    if user_email_val and is_email_valid(user_email_val):
            logger.info(f"Valid email found in state: {user_email_val}. Continuing to JIRA agent.")
            val = interrupt(JIRA_CONFIRMATION_INTERRUPT)
            if len(val) > 5:
                    logger.info("Additional details provided by user: %s", val[3:])
                    additional_detail = val[3:]
            else:
                    additional_detail = ""
            return Command(update = {"interrupt_response":val, "messages": additional_detail}, goto="jira_agent_node")
    else:
            logger.info("No valid email found in state. Interrupting for email again")
            return Command(goto="email_checker_node")