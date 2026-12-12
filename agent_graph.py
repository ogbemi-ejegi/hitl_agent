import hashlib
import json
import os
import sqlite3
import time

from typing import Annotated, Any, Literal, Optional, TypedDict
from dotenv import load_dotenv
from langchain_core.messages import AnyMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
from langgraph.checkpoint.sqlite import SqliteSaver
from bank_db import get_balance, transfer_funds

load_dotenv()

DANGEROUS_TOOLS = {"transfer_funds_tool"}
APPROVAL_TIME_LIMIT_SECONDS = 3600


@tool
def get_balance_tool(account_id: str) -> str:
    """Check the current balance and owner name of a bank account, for example ACC-001."""
    return get_balance(account_id)


@tool
def transfer_funds_tool(from_id: str, to_id: str, amount: float) -> str:
    """Propose a money transfer from one bank account to another. Always requires human compliance approval."""
    raise RuntimeError("Direct call blocked: money transfers must pass through execute_tool")


BANK_TOOLS = [get_balance_tool, transfer_funds_tool]

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")
base_llm = ChatGoogleGenerativeAI(model=MODEL_NAME)
gemini_with_tools = base_llm.bind_tools(BANK_TOOLS)


class BankAgentState(TypedDict):
    thread_id: str
    initiator_id: str
    messages: Annotated[list[AnyMessage], add_messages]
    approval_status: Literal["NONE", "APPROVED", "REJECTED", "EXPIRED"]
    approval_details: Optional[dict[str, Any]]


def create_tamper_seal(tool_name: str, args: dict[str, Any]) -> str:
    consistent_text = json.dumps({"tool": tool_name, "args": args}, sort_keys=True)
    return hashlib.sha256(consistent_text.encode("utf-8")).hexdigest()


SYSTEM_INSTRUCTIONS = SystemMessage(
    content=(
        "You are CruxBank AI, a careful banking assistant. Known demo accounts are ACC-001 for Alice "
        "and ACC-002 for Bob. Use your tools to check balances or propose transfers, one tool action at a time. "
        "If compliance rejects or expires a transfer, explain the reason clearly to the customer and do not retry."
    )
)


def agent_node(state: BankAgentState) -> dict:
    full_prompt = [SYSTEM_INSTRUCTIONS] + state["messages"]
    ai_reply = gemini_with_tools.invoke(full_prompt)

    return {
        "messages": [ai_reply],
        "approval_status": "NONE",
    }


def approval_gate(state: BankAgentState) -> dict:
    proposed_call = state["messages"][-1].tool_calls[0]
    expected_seal = create_tamper_seal(proposed_call["name"], proposed_call["args"])

    paused_at = int(time.time())
    expires_at = paused_at + APPROVAL_TIME_LIMIT_SECONDS

    human_decision = interrupt(
        {
            "tool_call_id": proposed_call["id"],
            "tool_name": proposed_call["name"],
            "raw_arguments": proposed_call["args"],
            "tamper_seal": expected_seal,
            "expires_at": expires_at,
        }
    )

    if int(time.time()) > human_decision.get("expires_at", expires_at):
        return {
            "approval_status": "EXPIRED",
            "approval_details": {
                "reason": "The 1-hour approval window expired before the decision was made"
            },
        }

    if human_decision.get("tamper_seal") != expected_seal:
        raise ValueError(
            "Security Alert: Tamper seal mismatch! Transfer details do not match what was paused"
        )

    if human_decision.get("approved") is True:
        return {
            "approval_status": "APPROVED",
            "approval_details": {
                "approver_id": human_decision["approver_id"],
                "tamper_seal": expected_seal,
            },
        }

    return {
        "approval_status": "REJECTED",
        "approval_details": {
            "approver_id": human_decision.get("approver_id"),
            "reason": human_decision.get("reason", "Rejected by compliance officer"),
        },
    }


def execute_tool(state: BankAgentState) -> dict:
    proposed_call = state["messages"][-1].tool_calls[0]
    tool_name = proposed_call["name"]
    args = proposed_call["args"]

    if tool_name in DANGEROUS_TOOLS:
        details = state.get("approval_details") or {}
        live_seal = create_tamper_seal(tool_name, args)

        if state.get("approval_status") != "APPROVED" or details.get("tamper_seal") != live_seal:
            raise PermissionError(f"Blocked unapproved attempt to execute '{tool_name}'.")

        receipt_id = f"{state['thread_id']}:{proposed_call['id']}"

        tool_output = transfer_funds(
            from_id=args["from_id"],
            to_id=args["to_id"],
            amount=args["amount"],
            transfer_receipt_id=receipt_id,
            approver_id=details["approver_id"],
        )
    else:
        tool_output = get_balance(account_id=args["account_id"])

    tool_message = ToolMessage(content=tool_output, tool_call_id=proposed_call["id"])

    return {
        "messages": [tool_message],
        "approval_status": "NONE",
    }


def handle_rejection(state: BankAgentState) -> dict:
    proposed_call = state["messages"][-1].tool_calls[0]
    reason = (state.get("approval_details") or {}).get("reason", "Denied by Compliance")
    status = state.get("approval_status", "REJECTED")

    rejection_message = ToolMessage(
        content=f"ACTION {status} BY COMPLIANCE. Reason: {reason}. Inform the user and do not retry.",
        tool_call_id=proposed_call["id"],
    )

    return {
        "messages": [rejection_message],
        "approval_status": "NONE",
    }


def bouncer_router(state: BankAgentState) -> Literal["approval_gate", "execute_tool", "__end__"]:
    latest_message = state["messages"][-1]

    if not getattr(latest_message, "tool_calls", None):
        return END

    requested_tool = latest_message.tool_calls[0]["name"]

    if requested_tool in DANGEROUS_TOOLS:
        return "approval_gate"
    return "execute_tool"


def after_human_decides_router(
    state: BankAgentState,
) -> Literal["execute_tool", "handle_rejection"]:
    if state.get("approval_status") == "APPROVED":
        return "execute_tool"
    return "handle_rejection"


def build_bank_graph():
    builder = StateGraph(BankAgentState)

    builder.add_node("agent", agent_node)
    builder.add_node("approval_gate", approval_gate)
    builder.add_node("execute_tool", execute_tool)
    builder.add_node("handle_rejection", handle_rejection)

    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", bouncer_router)
    builder.add_conditional_edges("approval_gate", after_human_decides_router)
    builder.add_edge("execute_tool", "agent")
    builder.add_edge("handle_rejection", "agent")

    conn = sqlite3.connect("checkpoints.db", check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    checkpointer.setup()

    return builder.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    import uuid
    from langchain_core.messages import HumanMessage
    from bank_db import init_bank_db

    init_bank_db()
    graph = build_bank_graph()

    safe_thread = f"test-safe-{uuid.uuid4().hex[:6]}"
    safe_result = graph.invoke(
        {
            "thread_id": safe_thread,
            "initiator_id": "alice_staff",
            "messages": [HumanMessage(content="What is Alice's current balance in ACC-001?")],
            "approval_status": "NONE",
            "approval_details": None,
        },
        config={"configurable": {"thread_id": safe_thread}},
    )

    print("TEST 1 (SAFE BALANCE CHECK)")
    print("Agent Reply:", safe_result["messages"][-1].content)

    risky_thread = f"test-wire-{uuid.uuid4().hex[:6]}"
    risky_config = {"configurable": {"thread_id": risky_thread}}
    graph.invoke(
        {
            "thread_id": risky_thread,
            "initiator_id": "alice_staff",
            "messages": [HumanMessage(content="Please transfer $790 from ACC-001 to ACC-002")],
            "approval_status": "NONE",
            "approval_details": None,
        },
        config=risky_config,
    )

    snapshot = graph.get_state(risky_config)
    print("\nTEST 2 (DANGEROUS TRANSFER PAUSED)")
    print("Frozen at station:", snapshot.next)
    print("Waiting for human approval on:", snapshot.tasks[0].interrupts[0].value)