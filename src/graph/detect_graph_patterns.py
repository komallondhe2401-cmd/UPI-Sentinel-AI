
import pandas as pd
import networkx as nx
from pathlib import Path

# Load dataset
df = pd.read_csv("Dataset/upi_transaction.csv")

# Build directed graph
G = nx.DiGraph()

for row in df.itertuples(index=False):
    sender = str(row.sender_id)
    receiver = str(row.receiver_id)

    if G.has_edge(sender, receiver):
        G[sender][receiver]["weight"] += 1
    else:
        G.add_edge(sender, receiver, weight=1)

# ------------------------------------------------
# 1. Many-to-one pattern
# ------------------------------------------------

many_to_one = []

for account in G.nodes():
    senders = list(G.predecessors(account))

    if len(senders) >= 10:
        many_to_one.append({
            "account_id": account,
            "unique_senders": len(senders),
            "pattern": "Many-to-One"
        })

# ------------------------------------------------
# 2. One-to-many pattern
# ------------------------------------------------

one_to_many = []

for account in G.nodes():
    receivers = list(G.successors(account))

    if len(receivers) >= 10:
        one_to_many.append({
            "account_id": account,
            "unique_receivers": len(receivers),
            "pattern": "One-to-Many"
        })

# ------------------------------------------------
# 3. Circular transaction pattern
# ------------------------------------------------

cycles = []

for cycle in nx.simple_cycles(G, length_bound=4):
    if len(cycle) >= 3:
        cycles.append({
            "accounts": " -> ".join(cycle + [cycle[0]]),
            "cycle_length": len(cycle),
            "pattern": "Circular Transaction"
        })

# ------------------------------------------------
# Save results
# ------------------------------------------------

Path("reports").mkdir(exist_ok=True)

pd.DataFrame(many_to_one).to_csv(
    "reports/many_to_one_patterns.csv",
    index=False
)

pd.DataFrame(one_to_many).to_csv(
    "reports/one_to_many_patterns.csv",
    index=False
)

pd.DataFrame(cycles).to_csv(
    "reports/circular_transaction_patterns.csv",
    index=False
)

print("\nGRAPH PATTERN DETECTION RESULTS")

print("Many-to-One accounts:", len(many_to_one))
print("One-to-Many accounts:", len(one_to_many))
print("Circular transaction cycles:", len(cycles))

print("\nTOP MANY-TO-ONE PATTERNS")
print(pd.DataFrame(many_to_one).head(10).to_string(index=False))

print("\nTOP ONE-TO-MANY PATTERNS")
print(pd.DataFrame(one_to_many).head(10).to_string(index=False))

print("\nCIRCULAR TRANSACTION EXAMPLES")
print(pd.DataFrame(cycles).head(10).to_string(index=False))

print("\nReports saved in reports/")
