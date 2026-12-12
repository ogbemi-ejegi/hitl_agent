
# BLOCK 1: OPENING OUR TOOLBOX & BOOTING BOTH DATABASES

# Grab Python's built-in SQLite library so our web server can read the bank ledger and scan pending checkpoints.
import sqlite3

# Grab Python's UUID library so we can stamp a fresh, unique ticket ID onto every customer request.
import uuid

# Grab Path so Python always looks inside this exact project folder, no matter where you run uvicorn from.
from pathlib import Path

# Grab FastAPI to create web routes, Header to read caller identity, and HTTPException to return clean error codes.
from fastapi import FastAPI, Header, HTTPException

# Grab Pydantic's BaseModel so FastAPI validates incoming JSON bodies before our agent touches them.
from pydantic import BaseModel

# Grab HumanMessage to wrap plain user text into the message box that Gemini expects in File 2.
from langchain_core.messages import HumanMessage

# Grab Command, the official LangGraph wake-up signal that sends a human decision back into our paused interrupt().
from langgraph.types import Command

# Import the bank filename and startup setup from File 1 (`bank_db.py`) so Alice and Bob exist on boot.
from bank_db import DB_PATH, init_bank_db

# Import our Gemini workflow builder from File 2 (`agent_graph.py`), which also sets up `checkpoints.db`.
from agent_graph import build_bank_graph

# Lock `CHECKPOINTS_DB_PATH` to the exact folder containing `main.py` so restarts always read the same file.
CHECKPOINTS_DB_PATH = str(Path(__file__).resolve().parent / "checkpoints.db")

# Create the FastAPI web app—this also gives us an automatic visual testing page at http://127.0.0.1:8000/docs.
app = FastAPI(title="CruxBank AI - Human-in-the-Loop Banking Agent")

# Run File 1's initializer right now so `bank.db` has the accounts and transactions tables ready for traffic.
init_bank_db()

# Run File 2's builder once at startup so our Gemini graph is compiled and wired to `checkpoints.db`.
graph = build_bank_graph()



# Define the form a customer or employee submits when talking to `POST /chat`.
class ChatRequest(BaseModel):
    # The plain-English banking message (for example: "Transfer $750 from ACC-001 to ACC-002").
    message: str


# Define the form a compliance officer submits when approving or rejecting a paused transfer.
class ApprovalDecision(BaseModel):
    # True tells our frozen graph to move the money; False tells it to block the transfer.
    approved: bool
    # The exact 64-character SHA-256 seal from the pause payload, proving nobody altered the transfer while asleep.
    tamper_seal: str
    # Optional compliance note explaining a rejection so Gemini can politely tell the customer why it was blocked.
    reason: str | None = None


# Define a small helper that pulls clean plain text out of Gemini's final message object.
def read_ai_text(message) -> str:
    # Read the raw content attached to the message returned by Gemini.
    content = message.content

    # Some Gemini responses arrive as a list of content blocks instead of one string; check for that here.
    if isinstance(content, list):
        # Join the text pieces from each block into one readable paragraph for our API response.
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )

    # If the content is already a normal string, return it directly.
    return str(content)


# Define a small helper that reliably pulls the pending approval payload from a LangGraph snapshot.
def get_pending_interrupt(snapshot):
    # Check LangGraph 1.x's top-level `interrupts` list first—this is where paused interrupts live after reloads.
    if getattr(snapshot, "interrupts", None):
        # Return the exact dictionary we passed into `interrupt()` inside File 2 (`agent_graph.py`).
        return snapshot.interrupts[0].value

    # Fall back to the task-level interrupt list so older or nested LangGraph layouts are also covered.
    if snapshot.tasks and snapshot.tasks[0].interrupts:
        # Return the dictionary stored inside the first waiting task's interrupt.
        return snapshot.tasks[0].interrupts[0].value

    # Return None when the workflow already finished (or never paused at `approval_gate`).
    return None

# BLOCK 3: THE CUSTOMER CHAT DOOR (POST /chat)

# Register the POST `/chat` route so customers or frontend apps can send requests to SentinelBank AI.
@app.post("/chat")
def chat_with_agent(
    # Tell FastAPI to validate the incoming JSON body against our `ChatRequest` form from Block 2.
    req: ChatRequest,
    # Read the requester's ID from an HTTP header (defaults to "alice_staff" for quick testing in Swagger).
    x_user_id: str = Header(default="alice_staff"),
):
    # Generate a short, unique save-slot ticket ID (such as "txn-4b8c1e9a") so runs do not collide.
    thread_id = f"txn-{uuid.uuid4().hex[:8]}"

    # Wrap that ticket ID into LangGraph's config dictionary so `SqliteSaver` writes to the right slot in `checkpoints.db`.
    config = {"configurable": {"thread_id": thread_id}}

    # Build the starting state dictionary matching every field of `BankAgentState` from File 2.
    initial_state = {
        # Save the ticket ID inside state so `execute_tool` can build a unique receipt ID for `bank.db` later.
        "thread_id": thread_id,
        # Save who initiated this request on disk so Separation of Duties survives even if the server restarts.
        "initiator_id": x_user_id,
        # Put the customer's text inside a `HumanMessage` list so `agent_node` can pass it straight to Gemini.
        "messages": [HumanMessage(content=req.message)],
        # Start with no human decision yet because Gemini has not even proposed a tool call.
        "approval_status": "NONE",
        # Start with empty approval metadata until a compliance officer reviews a dangerous action.
        "approval_details": None,
    }

    # Run our Gemini graph with `durability="sync"` so every checkpoint commits to disk before this request returns.
    result = graph.invoke(initial_state, config=config, durability="sync")

    # Peek at `checkpoints.db` right away to see whether this ticket finished or paused for human approval.
    snapshot = graph.get_state(config)

    # Use our Block 2 helper to check cleanly whether this ticket is frozen at `approval_gate`.
    pending_review = get_pending_interrupt(snapshot)

    # If a pending review payload exists, the transfer paused safely on disk waiting for a human officer.
    if pending_review:
        # Return right away—our web worker is now free while the paused transfer waits safely in `checkpoints.db`.
        return {
            # Signal clearly that money has NOT moved yet and human authorization is required.
            "status": "PAUSED_FOR_APPROVAL",
            # Return the ticket ID so compliance can locate or wake up this specific transfer.
            "thread_id": thread_id,
            # Record who initiated the request so compliance knows who is blocked from approving it.
            "initiator_id": x_user_id,
            # Display the raw arguments and SHA-256 tamper seal—not an AI-written summary.
            "approval_required": pending_review,
        }

    # If no interrupt fired (like a safe balance check), extract Gemini's final reply using our Block 2 helper.
    final_answer = read_ai_text(result["messages"][-1])

    # Return the completed answer directly to the caller with zero human delay.
    return {
        # Confirm that the workflow reached the END station cleanly.
        "status": "COMPLETED",
        # Return the ticket ID for tracing and logs.
        "thread_id": thread_id,
        # Send Gemini's grounded answer back to the user.
        "response": final_answer,
    }


# Register a GET route that lists every transfer currently frozen and waiting for human sign-off.
@app.get("/approvals")
def list_pending_approvals():
    # Open `checkpoints.db` directly so we can look up all saved ticket IDs stored by LangGraph.
    conn = sqlite3.connect(CHECKPOINTS_DB_PATH)

    # Query every distinct `thread_id` that LangGraph has written into its internal `checkpoints` table.
    rows = conn.execute("SELECT DISTINCT thread_id FROM checkpoints").fetchall()

    # Close the connection right away now that we have the list of ticket IDs in memory.
    conn.close()

    # Create an empty list to collect only the tickets that are still actively frozen at `approval_gate`.
    pending_queue = []

    # Loop through every saved ticket ID we found in `checkpoints.db`.
    for (thread_id,) in rows:
        # Ask LangGraph to load the latest saved snapshot for this ticket ID.
        snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})

        # Use our Block 2 helper to check if this ticket currently has an unanswered `interrupt()`.
        pending_review = get_pending_interrupt(snapshot)

        # Keep this ticket in the inbox only if it is actively waiting for a human compliance decision.
        if pending_review:
            # Add the frozen transfer summary to our compliance inbox list.
            pending_queue.append(
                {
                    # Include the ticket ID so the officer knows which transfer to decide on.
                    "thread_id": thread_id,
                    # Show which employee started the transfer (to enforce Separation of Duties).
                    "initiator_id": snapshot.values.get("initiator_id"),
                    # Show the exact graph station where it paused (`('approval_gate',)`).
                    "paused_at_station": snapshot.next,
                    # Include the raw arguments (`from_id`, `to_id`, `amount`), tamper seal, and deadline.
                    "approval_required": pending_review,
                }
            )

    # Return the count and full list of transfers waiting for human review.
    return {
        # Tell the compliance dashboard how many transfers need attention right now.
        "pending_count": len(pending_queue),
        # Return the array of frozen transfer details.
        "pending_approvals": pending_queue,
    }


# Register a GET route to inspect one specific paused transfer by its ticket ID.
@app.get("/approvals/{thread_id}")
def inspect_pending_approval(thread_id: str):
    # Build LangGraph's config pointing to the requested ticket slot in `checkpoints.db`.
    config = {"configurable": {"thread_id": thread_id}}

    # Hydrate the frozen checkpoint snapshot from disk into memory.
    snapshot = graph.get_state(config)

    # Use our Block 2 helper to pull the paused approval payload (or None if not paused).
    pending_review = get_pending_interrupt(snapshot)

    # If the ticket does not exist or already finished earlier, return HTTP 404 Not Found.
    if not pending_review:
        # Raise a clean FastAPI 404 error instead of crashing with an index error.
        raise HTTPException(
            status_code=404,
            detail=f"No pending approval found for ticket '{thread_id}'.",
        )

    # Return the exact paused state waiting for human review.
    return {
        # Echo back the inspected ticket ID.
        "thread_id": thread_id,
        # Pull who started this transfer straight from the saved disk state.
        "initiator_id": snapshot.values.get("initiator_id"),
        # Prove which station is paused (`('approval_gate',)`).
        "paused_at_station": snapshot.next,
        # Return the raw transfer arguments, SHA-256 tamper seal, and expiration timestamp.
        "approval_required": pending_review,
    }


# Register the POST route where a compliance officer submits their Approve or Reject decision.
@app.post("/approvals/{thread_id}/decide")
def decide_approval(
    # Grab the ticket ID from the URL path so we wake up the exact right save-game slot.
    thread_id: str,
    # Validate the officer's JSON payload against our `ApprovalDecision` form from Block 2.
    decision: ApprovalDecision,
    # Read the compliance officer's identity from an HTTP header (defaults to "officer_jane" for testing).
    x_approver_id: str = Header(default="officer_jane"),
):
    # Point LangGraph to this ticket ID inside `checkpoints.db`.
    config = {"configurable": {"thread_id": thread_id}}

    # Load the current saved state from disk before allowing any decision to run.
    snapshot = graph.get_state(config)

    # Pull out the saved interrupt payload using our Block 2 helper.
    saved_interrupt = get_pending_interrupt(snapshot)

    # Guard 1 (No Double-Approvals): If this ticket is no longer paused, block the duplicate request.
    if not saved_interrupt:
        # Return HTTP 409 Conflict so the officer knows someone already processed this ticket.
        raise HTTPException(
            status_code=409,
            detail="This transaction is not awaiting approval (already decided or missing).",
        )

    # Read who originally initiated this transfer from our saved checkpoint state.
    initiator_id = snapshot.values.get("initiator_id")

    # Guard 2 (Separation of Duties): Block the initiator from approving their own money transfer.
    if initiator_id == x_approver_id:
        # Return HTTP 403 Forbidden while keeping the transfer safely paused for a different officer.
        raise HTTPException(
            status_code=403,
            detail=f"Self-approval blocked: '{x_approver_id}' initiated this transfer and cannot approve it.",
        )

    # Build the exact decision dictionary that `approval_gate` in File 2 expects back from `interrupt()`.
    resume_payload = {
        # Tell `approval_gate` whether the officer approved (True) or rejected (False).
        "approved": decision.approved,
        # Forward the officer's tamper seal so `approval_gate` verifies nothing changed while paused.
        "tamper_seal": decision.tamper_seal,
        # Forward the verified officer's ID so `bank_db.py` records it permanently in the receipt book.
        "approver_id": x_approver_id,
        # Forward the rejection reason (if any) so `handle_rejection` can tell Gemini what went wrong.
        "reason": decision.reason,
        # Forward the original expiration timestamp so `approval_gate` can block expired approvals.
        "expires_at": saved_interrupt["expires_at"],
    }

    # Wrap the resume call in `try` so a bad tamper seal turns into a clean HTTP 400 error.
    try:
        # WAKE UP! Inject `resume_payload` into `approval_gate` and flush the completed run synchronously to disk.
        final_state = graph.invoke(
            Command(resume=resume_payload),
            config=config,
            durability="sync",
        )
    # Catch the ValueError that `approval_gate` raises when `tamper_seal` does not match disk.
    except ValueError as err:
        # Return HTTP 400 Bad Request with the security alert while keeping the transfer paused.
        raise HTTPException(status_code=400, detail=str(err))

    # Extract Gemini's final response after it reads the bank transfer receipt or compliance block notice.
    final_answer = read_ai_text(final_state["messages"][-1])

    # Return the completed outcome to the compliance officer.
    return {
        # Confirm that the frozen workflow resumed and reached END cleanly.
        "status": "COMPLETED",
        # Echo back the closed ticket ID.
        "thread_id": thread_id,
        # Record which compliance officer made the final call.
        "decided_by": x_approver_id,
        # Return Gemini's natural-language confirmation or rejection explanation.
        "response": final_answer,
    }


# Register a GET route that returns live account balances and recorded transfer receipts from `bank.db`.
@app.get("/ledger")
def view_bank_ledger():
    # Open `bank.db` directly using the shared `DB_PATH` constant imported from File 1.
    conn = sqlite3.connect(DB_PATH)

    # Set `row_factory` to `sqlite3.Row` so each SQL row can be turned cleanly into a JSON dictionary.
    conn.row_factory = sqlite3.Row

    # Fetch all customer accounts ordered by account ID (`ACC-001`, `ACC-002`).
    accounts = [
        dict(row)
        for row in conn.execute("SELECT * FROM accounts ORDER BY account_id").fetchall()
    ]

    # Fetch all completed transfer receipts ordered with the newest transfer first.
    transactions = [
        dict(row)
        for row in conn.execute("SELECT * FROM transactions ORDER BY created_at DESC").fetchall()
    ]

    # Close the database connection cleanly now that both tables are loaded into Python lists.
    conn.close()

    # Return both live balances and the permanent compliance receipt book as JSON.
    return {
        "accounts": accounts,
        "transactions": transactions,
    }