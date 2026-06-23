"""Escalation agent: handles tickets that cannot be auto-resolved."""

import json
import logging
from typing import Dict, Any
from langchain_core.runnables import RunnableConfig

from agentic.schemas import EscalationResponse
from agentic.prompts import get_escalation_prompt
from agentic.logging_config import get_logger

logger = get_logger("escalation")


def escalate_ticket(state: Dict[str, Any], config: RunnableConfig) -> Dict[str, Any]:
    """
    Prepare an escalation package for a human agent.

    Summarises the ticket, explains why automation failed, and suggests
    next steps for the human support team.
    """
    llm = config["configurable"]["llm"]
    structured_llm = llm.with_structured_output(EscalationResponse)

    classification = state.get("classification")
    classification_str = json.dumps(classification.model_dump()) if classification else "Not classified"

    resolver_resp = state.get("resolver_response")
    resolver_str = json.dumps(resolver_resp.model_dump()) if resolver_resp else "No previous resolution attempt"

    customer_history = json.dumps(state.get("customer_history") or [])

    prompt_template = get_escalation_prompt()
    messages = prompt_template.invoke({
        "ticket_content": state.get("user_input", ""),
        "classification": classification_str,
        "resolver_response": resolver_str,
        "customer_history": customer_history,
        "chat_history": state.get("messages", []),
    }).to_messages()

    escalation_response = structured_llm.invoke(messages)

    logger.info("escalation_result", extra={"payload": {
        "priority": escalation_response.priority,
        "department": escalation_response.department,
        "reason_preview": escalation_response.reason[:100] if escalation_response.reason else "",
        "suggested_actions_count": len(escalation_response.suggested_actions) if escalation_response.suggested_actions else 0,
    }})

    return {
        "escalation_response": escalation_response,
        "actions_taken": ["escalate_ticket"],
        "next_step": "end",
    }
