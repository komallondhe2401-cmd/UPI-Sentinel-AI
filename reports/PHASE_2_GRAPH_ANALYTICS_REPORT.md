# Phase 2: Graph-Based Fraud Analytics

## 1. Overview

Phase 2 extends the UPI Sentinel AI project by introducing
graph-based transaction analytics.

Instead of examining transactions only as individual records,
this phase represents accounts as nodes and money transfers
as directed relationships.

The objective is to identify account relationships, transaction
patterns and historical account behaviour that can provide
additional context for suspicious transaction analysis.

## 2. Technologies Used

- Python
- NetworkX
- Neo4j AuraDB
- Cypher Query Language
- Pandas
- Matplotlib
- XGBoost
- Scikit-learn

## 3. Transaction Graph Construction

A directed transaction graph was created using sender and
receiver account identifiers.

- Nodes represent unique accounts.
- Directed edges represent sender-to-receiver transfers.
- Edge attributes store transaction count and total amount.

### Graph Statistics

| Parameter | Result |
|---|---:|
| Total transactions | 10,000 |
| Unique accounts (nodes) | 1,244 |
| Directed edges | 7,131 |
| Sender accounts | 250 |
| Receiver accounts | 1,153 |
| Average degree | 11.46 |

## 4. Graph Analytics

The following graph metrics were calculated:

- In-degree: Number of distinct incoming account connections.
- Out-degree: Number of distinct outgoing account connections.
- PageRank: Measures the relative importance of an account
  within the transaction network.
- Betweenness centrality: Measures how often an account lies
  on shortest paths between other accounts.

Account-level metrics were exported to
`graph_account_metrics.csv`.

High connectivity is treated as a behavioural indicator,
not proof of fraudulent activity.

## 5. Graph Pattern Detection

Three transaction patterns were investigated:

### Many-to-One

Identifies accounts receiving transfers from multiple
distinct senders.

Detected accounts: 280

### One-to-Many

Identifies accounts sending transfers to multiple
distinct receivers.

Detected accounts: 224

### Circular Transaction Patterns

The graph was checked for directed cycles of length
three or four.

Detected cycles: 0

These patterns describe network structure and do not
independently establish fraud.

## 6. Neo4j Integration

The transaction network was imported into Neo4j AuraDB.

Imported data:
- 1,244 unique account nodes.
- 10,000 TRANSFERRED relationships.

Cypher queries were used to investigate:

- Accounts receiving money from multiple senders.
- Accounts transferring money to multiple receivers.
- Sender-receiver pairs with high transfer amounts.
- Repeated transactions between the same accounts.

Neo4j provides a graph database environment for
interactive relationship investigation.

## 7. Graph Feature Engineering

Seven historical graph features were generated for each
transaction.

1. sender_unique_receivers_before
2. sender_txn_count_before
3. sender_total_sent_before
4. receiver_unique_senders_before
5. receiver_txn_count_before
6. receiver_total_received_before
7. sender_receiver_txn_count_before

These features capture account behaviour before the
current transaction and were merged into the original
transaction dataset.

## 8. Graph-Enhanced Machine Learning

An XGBoost classifier was trained using the original
transaction features and seven additional graph features.

The model used the same chronological train-test approach
as the Phase 1 baseline.

### Model Performance Comparison

| Metric | Phase 1 XGBoost | Graph-Enhanced XGBoost | Change |
|---|---:|---:|---:|
| Precision | 0.9495 | 1.0000 | +0.0505 |
| Recall | 0.9691 | 0.9381 | -0.0310 |
| F1 Score | 0.9592 | 0.9681 | +0.0089 |
| ROC-AUC | 0.9997 | 0.9997 | +0.0000 |
| Average Precision | 0.9945 | 0.9955 | +0.0010 |

### Observations

- Precision increased from 0.9495 to 1.0000.
- Recall decreased from 0.9691 to 0.9381.
- F1 score increased from 0.9592 to 0.9681.
- ROC-AUC remained 0.9997.
- Average Precision increased from 0.9945 to 0.9955.

The graph-enhanced model achieved better precision and
F1 score, while recall declined slightly.

These metrics measure prediction of the dataset's synthetic
`is_suspicious` labels. They do not establish performance
against independently verified real-world fraud cases.

## 9. Phase 2 Conclusion

Phase 2 successfully introduced graph-based transaction
analysis into UPI Sentinel AI.

The project now combines:

- Tabular machine learning.
- Account relationship analysis.
- Network-based pattern detection.
- Historical graph feature engineering.
- Neo4j-powered transaction investigation.

Graph analytics adds relationship-level context beyond
individual transaction attributes and provides a foundation
for further investigation capabilities.

## 10. Output Files

Important generated files:

- `upi_transaction_graph.graphml`
- `upi_transaction_graph.png`
- `graph_account_metrics.csv`
- `graph_transaction_features.csv`
- `upi_transaction_with_graph_features.csv`
- `graph_enhanced_metrics.json`
- `xgboost_graph_enhanced.joblib`

---

**Project:** UPI Sentinel AI  
**Phase:** 2 - Graph-Based Fraud Analytics  
**Report generated:** 17-12-2026
