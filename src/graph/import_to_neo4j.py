
import pandas as pd
from src.graph.neo4j_connection import get_driver

DATA_PATH = "Dataset/upi_transaction.csv"

def import_transactions():
    df = pd.read_csv(DATA_PATH)

    transactions = []

    for row in df.itertuples(index=False):
        transactions.append({
            "sender": str(row.sender_id),
            "receiver": str(row.receiver_id),
            "amount": float(row.amount_inr),
        })

    driver = get_driver()

    try:
        with driver.session() as session:
            session.run("""
                CREATE CONSTRAINT account_id_unique IF NOT EXISTS
                FOR (a:Account)
                REQUIRE a.account_id IS UNIQUE
            """)

            session.run("""
                UNWIND $transactions AS txn
                MERGE (s:Account {account_id: txn.sender})
                MERGE (r:Account {account_id: txn.receiver})
                CREATE (s)-[:TRANSFERRED {
                    amount: txn.amount
                }]->(r)
            """, transactions=transactions)

        print("Transactions imported successfully!")
        print("Total transactions:", len(transactions))

    finally:
        driver.close()


if __name__ == "__main__":
    import_transactions()
