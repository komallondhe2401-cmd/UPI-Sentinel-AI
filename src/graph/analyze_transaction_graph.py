
import pandas as pd
import networkx as nx
from pathlib import Path

# Load transaction data
df = pd.read_csv("Dataset/upi_transaction.csv")

# Build directed graph
G = nx.DiGraph()

for row in df.itertuples(index=False):
    sender = str(row.sender_id)
    receiver = str(row.receiver_id)

    if G.has_edge(sender, receiver):
        G[sender][receiver]["weight"] += 1
        G[sender][receiver]["total_amount"] += float(row.amount_inr)
    else:
        G.add_edge(
            sender,
            receiver,
            weight=1,
            total_amount=float(row.amount_inr)
        )

print("Graph loaded:", G.number_of_nodes(), "nodes")

# Calculate graph metrics
in_degree = dict(G.in_degree())
out_degree = dict(G.out_degree())

pagerank = nx.pagerank(G, weight="weight")

betweenness = nx.betweenness_centrality(
    G,
    normalized=True,
    weight=None
)

# Create account-level results
accounts = pd.DataFrame({
    "account_id": list(G.nodes()),
    "in_degree": [in_degree[n] for n in G.nodes()],
    "out_degree": [out_degree[n] for n in G.nodes()],
    "pagerank": [pagerank[n] for n in G.nodes()],
    "betweenness": [betweenness[n] for n in G.nodes()]
})

# Incoming transaction statistics
incoming = (
    df.groupby("receiver_id")
    .agg(
        incoming_txn_count=("transaction_id", "count"),
        incoming_amount=("amount_inr", "sum")
    )
    .reset_index()
    .rename(columns={"receiver_id": "account_id"})
)

accounts = accounts.merge(
    incoming,
    on="account_id",
    how="left"
)

accounts["incoming_txn_count"] = (
    accounts["incoming_txn_count"].fillna(0)
)

accounts["incoming_amount"] = (
    accounts["incoming_amount"].fillna(0)
)

# Rank accounts by incoming connections
accounts = accounts.sort_values(
    "in_degree",
    ascending=False
)

# Save results
Path("reports").mkdir(exist_ok=True)

accounts.to_csv(
    "reports/graph_account_metrics.csv",
    index=False
)

print("\nTOP 15 ACCOUNTS BY IN-DEGREE")
print(
    accounts[
        ["account_id", "in_degree", "out_degree",
         "pagerank", "incoming_txn_count", "incoming_amount"]
    ].head(15).to_string(index=False)
)

print("\nSaved: reports/graph_account_metrics.csv")
