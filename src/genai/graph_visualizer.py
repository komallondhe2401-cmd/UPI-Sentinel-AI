
from pyvis.network import Network
from src.genai.data_loader import load_graph_transactions


def create_transaction_graph(transaction_id: str) -> str:
    df = load_graph_transactions()

    matches = df[
        df["transaction_id"].astype(str) == transaction_id.strip()
    ]

    if matches.empty:
        raise ValueError("Transaction not found.")

    selected = matches.iloc[0]

    sender = str(selected["sender_id"])
    receiver = str(selected["receiver_id"])

    # Find transactions connected to either account
    related = df[
        (df["sender_id"].astype(str).isin([sender, receiver]))
        | (df["receiver_id"].astype(str).isin([sender, receiver]))
    ].copy()

    # Keep the graph readable
    related = related.head(100)

    net = Network(
        height="600px",
        width="100%",
        directed=True,
        bgcolor="#ffffff",
        font_color="#222222"
    )

    accounts = set()

    for row in related.itertuples(index=False):
        source = str(row.sender_id)
        target = str(row.receiver_id)

        accounts.add(source)
        accounts.add(target)

        is_selected = str(row.transaction_id) == transaction_id.strip()

        net.add_node(
            source,
            label=source,
            color="#2563eb",
            title=f"Sender account: {source}"
        )

        net.add_node(
            target,
            label=target,
            color="#16a34a",
            title=f"Receiver account: {target}"
        )

        net.add_edge(
            source,
            target,
            label=f"₹{float(row.amount_inr):,.0f}",
            color="#dc2626" if is_selected else "#94a3b8",
            width=4 if is_selected else 1
        )

    # Highlight the selected transaction's accounts
    net.get_node(sender)["color"] = "#f59e0b"
    net.get_node(receiver)["color"] = "#f59e0b"

    net.set_options("""
    {
      "physics": {
        "enabled": true,
        "barnesHut": {
          "gravitationalConstant": -3000,
          "springLength": 150
        }
      },
      "edges": {
        "arrows": {
          "to": {"enabled": true}
        },
        "smooth": true
      }
    }
    """)

    output_path = "transaction_network.html"
    net.write_html(output_path)

    return output_path
