
import pandas as pd
import networkx as nx
from pathlib import Path
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. Load dataset
# --------------------------------------------------

df = pd.read_csv("Dataset/upi_transaction.csv")

print("Dataset loaded:", df.shape)


# --------------------------------------------------
# 2. Validate required columns
# --------------------------------------------------

required_columns = [
    "sender_id",
    "receiver_id",
    "amount_inr",
    "is_suspicious"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df.dropna(subset=["sender_id", "receiver_id"])


# --------------------------------------------------
# 3. Create directed transaction graph
# --------------------------------------------------

G = nx.DiGraph()

for row in df.itertuples(index=False):

    sender = str(row.sender_id)
    receiver = str(row.receiver_id)

    if G.has_edge(sender, receiver):
        G[sender][receiver]["transaction_count"] += 1
        G[sender][receiver]["total_amount"] += float(row.amount_inr)
    else:
        G.add_edge(
            sender,
            receiver,
            transaction_count=1,
            total_amount=float(row.amount_inr)
        )


# --------------------------------------------------
# 4. Print graph statistics
# --------------------------------------------------

print("\nTRANSACTION GRAPH STATISTICS")

print("Total nodes:", G.number_of_nodes())
print("Total edges:", G.number_of_edges())
print("Sender nodes:", len(set(df["sender_id"].astype(str))))
print("Receiver nodes:", len(set(df["receiver_id"].astype(str))))

print(
    "Average degree:",
    round(sum(dict(G.degree()).values()) / G.number_of_nodes(), 2)
)


# --------------------------------------------------
# 5. Find top receivers
# --------------------------------------------------

receiver_degrees = dict(G.in_degree())

top_receivers = sorted(
    receiver_degrees.items(),
    key=lambda x: x[1],
    reverse=True
)[:10]

print("\nTOP 10 RECEIVERS")

for receiver, count in top_receivers:
    print(receiver, ":", count, "incoming connections")


# --------------------------------------------------
# 6. Save graph
# --------------------------------------------------

Path("reports").mkdir(exist_ok=True)

nx.write_graphml(
    G,
    "reports/upi_transaction_graph.graphml"
)

print("\nGraph saved: reports/upi_transaction_graph.graphml")


# --------------------------------------------------
# 7. Visualize a small sample
# --------------------------------------------------

sample_nodes = list(G.nodes())[:40]

subgraph = G.subgraph(sample_nodes)

plt.figure(figsize=(12, 8))

pos = nx.spring_layout(subgraph, seed=42)

nx.draw_networkx(
    subgraph,
    pos,
    node_size=500,
    font_size=7,
    with_labels=True,
    arrows=True
)

plt.title("UPI Transaction Network - Sample")
plt.axis("off")
plt.tight_layout()

plt.savefig(
    "reports/upi_transaction_graph.png",
    dpi=300
)

plt.show()

print("Graph visualization saved.")
