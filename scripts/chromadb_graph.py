import sys
from pathlib import Path
import chromadb
import networkx as nx
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config

client = chromadb.PersistentClient(path=config.CHROMA_DB_PATH)
collection = client.get_collection(config.COLLECTION_NAME)

# Get all data, embeddings, and metadata
data = collection.get(include=["embeddings", "metadatas", "documents"])
ids = data["ids"]
embeddings = np.array(data["embeddings"])
metadatas = data["metadatas"]

# Calculate cosine similarity matrix
similarity_matrix = cosine_similarity(embeddings)

G = nx.Graph()

# Add nodes with attributes
for i, doc_id in enumerate(ids):
  G.add_node(
      doc_id, metadata=metadatas[i] if metadatas else {}, vector=embeddings[i]
  )

# Add edges for top-k nearest neighbors (e.g., k = 3)
k = 3
for i in range(len(ids)):
  # Get top k similar items (excluding self)
  similar_indices = np.argsort(similarity_matrix[i])[
      ::-1
  ][1 : k + 1]
  for j in similar_indices:
    score = similarity_matrix[i][j]
    G.add_edge(ids[i], ids[j], weight=score)


nx.draw(G, with_labels=True, node_color='lightblue', node_size=500)
plt.show()
