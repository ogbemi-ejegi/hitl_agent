import sqlite3
from datetime import datetime, timezone
DB_PATH = "bank.db"

#Define the startup function that builds our bank tables if they do not exist yet
def init_bank_db() -> None:
    conn = sqlite3.connect(DB_PATH)

    cursor = conn.cursor()

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS accounts(
        account_id TEXT PRIMARY KEY,
        owner_name TEXT NOT NULL,
        balance REAL NOT NULL CHECK(balance >= 0)
        )
        """
    )

    cursor.execute(
        """ CREATE TABLE IF NOT EXISTS transactions(
            transfer_receipt_id TEXT PRIMARY KEY,
            from_id TEXT NOT NULL,
            to_id TEXT NOT NULL,
            amount REAL NOT NULL,
            approver_id TEXT NOT NULL,
            created_at TEXT NOT NULL
        )"""
    )

    #Put Alice in the account table
    cursor.execute(
        "INSERT OR IGNORE INTO accounts VALUES ('ACC-001', 'Alice', 5000.00)"
    )

    #Put Bob in the account table
    cursor.execute(
        "INSERT OR IGNORE INTO accounts VALUES ('ACC-002', 'Bob', 1200.00)"
    )

    #Saves everything into the bank.db
    conn.commit()

    #close the database file
    conn.close()

def get_balance(account_id: str) -> str:
    conn = sqlite3.connect(DB_PATH)

    row = conn.execute(
        "SELECT owner_name, balance FROM accounts WHERE account_id = ?", (account_id,),
    ).fetchone()

    #close connetion
    conn.close()

    if not row:
        return f"Account '{account_id}' was not found"

    return f"Account {account_id} ({row[0]}) has a balance of ${row[1]:,.2f}."

#Define the money transfer function
def transfer_funds(
    from_id: str,
    to_id: str,
    amount: float,
    transfer_receipt_id: str,
    approver_id: str,
) -> str:
    if amount <= 0:
        return "Transfer failed: Amount must be greater than zero"

    #open bank.db
    conn = sqlite3.connect(DB_PATH, isolation_level=None)
    cursor = conn.cursor()

    try:
        cursor.execute("BEGIN IMMEDIATE")

        already_done = cursor.execute(
            "SELECT amount, from_id, to_id FROM transactions WHERE transfer_receipt_id = ?", (transfer_receipt_id,),
        ).fetchone()

        if already_done:
            cursor.execute("ROLLBACK")
            return(
                f"ALREADY COMPLETED: Transfer of ${already_done[0]:,.2f} was already processed"
            )
        sender = cursor.execute(
            "SELECT balance FROM accounts WHERE account_id = ?",(from_id,),
        ).fetchone()

        receipient = cursor.execute(
            "SELECT account_id FROM accounts WHERE account_id = ?",(to_id,),
        ).fetchone()

        if not sender:
            cursor.execute("ROLLBACK")
            return f"Transfer failed: Sender account '{from_id}' not found"

        if not receipient:
            cursor.execute("ROLLBACK")
            return f"Transfer failed: Recipeint account '{to_id}' not found"

        if sender[0] < amount:
            cursor.execute("ROLLBACK")
            return f"Transfer failed: Insufficient funds in {from_id} (Balance: ${sender[0]:,.2f})."

        #update senders account
        cursor.execute(
            "UPDATE accounts SET balance = balance - ? WHERE account_id = ?",(amount, from_id),
        )

        #update recipient account
        cursor.execute(
            "UPDATE accounts SET balance = balance + ? WHERE account_id = ?",(amount, to_id)
        )

        #capture timestamp
        timestamp = datetime.now(timezone.utc).isoformat()

        cursor.execute(
            "INSERT INTO transactions VALUES (?,?,?,?,?,?)",(transfer_receipt_id, from_id, to_id, amount, approver_id, timestamp),
        )

        cursor.execute("COMMIT")

        #return official receipt for our agent 
        return f"SUCCESS: Transferred ${amount:,.2f} from {from_id} to {to_id} (Approved by {approver_id})."
    except Exception as err:
        cursor.execute("ROLLBACK")
        return f"Transfer failed due to database error: {err}"
    finally:
        conn.close()

if __name__ == "__main__":
    init_bank_db()
    print(get_balance("ACC-001"))
    print(get_balance("ACC-002"))





    