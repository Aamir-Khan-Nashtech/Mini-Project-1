import json
import numpy as np
from pathlib import Path
from heapq import nlargest

#NEW: import Firestore client
from firebase_client import db

def cosine_similarity(vec1: list, vec2: list) -> float:
    a = np.array(vec1)
    b = np.array(vec2)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# def find_top_matches(query_embedding: list, embeddings_dir: Path, top_k: int) -> list:
#     all_matches = []
#     embeddings_path = Path(embeddings_dir)
    
#     for emb_file in embeddings_path.glob("*.json"):
#         data = json.loads(emb_file.read_text())
#         rows = data.get("rows", [])
#         source_file = data.get("source_file", emb_file.name)
        
#         for row in rows:
#             stored_embedding = row.get("embedding", [])
#             if stored_embedding:
#                 score = cosine_similarity(query_embedding, stored_embedding)
#                 all_matches.append({
#                     "row_data": row.get("row_data", {}),
#                     "score": score,
#                     "source_file": source_file
#                 })
    
#     all_matches.sort(key=lambda x: x["score"], reverse=True)
#     return all_matches[:top_k]


def find_top_matches(query_embedding: list, embeddings_dir: Path, top_k: int) -> list:
    query_vec = np.array(query_embedding, dtype=np.float32)
    query_norm = np.linalg.norm(query_vec)
    all_matches = []
    print(f"Embeddings Directory: {embeddings_dir}")
    for emb_file in Path(embeddings_dir).glob("*.json"):
        # Stream JSON instead of reading full text
        # print(f"Processing embedding file: {emb_file.name}")
        with emb_file.open("r", encoding="utf-8") as f:
            data = json.load(f)
            #print(f"Loaded data from {data}")

        rows = data.get("rows", [])
        # print(f"File Name: {emb_file.name}")
        source_file = data.get("source_file", emb_file.name)

        # Collect embeddings and row data
        embeddings_list = []
        row_data_list = []
        for row in rows:
            emb = row.get("embedding")
            if emb:
                embeddings_list.append(emb)
                row_data_list.append(row.get("row_data", {}))

        if embeddings_list:
            # Convert to NumPy for batch similarity
            embeddings_matrix = np.array(embeddings_list, dtype=np.float32)
            norms = np.linalg.norm(embeddings_matrix, axis=1)
            scores = (embeddings_matrix @ query_vec) / (norms * query_norm)
            #print(f"Computed scores for {scores} embeddings from {source_file}")
            row_numbers = [row.get("rownumber") for row in rows]
            # Store matches
            all_matches.extend(
                {"row_data": rd, "score": s, "source_file": source_file, "row_number": row_num}
                for rd, s, row_num in zip(row_data_list, scores, row_numbers)
            )

    # Use heapq.nlargest for efficient top-k selection (O(n log k))
    return nlargest(top_k, all_matches, key=lambda x: x["score"])

def find_top_matches_from_firestore(query_embedding: list, top_k: int) -> list:
    query_vec = np.array(query_embedding, dtype=np.float32)
    query_norm = np.linalg.norm(query_vec)
    if query_norm == 0:
        raise ValueError("Query embedding has zero norm")

    all_matches = []

    # 1) Stream all embedding_files
    file_docs = db.collection("embedding_files").stream()

    for file_doc in file_docs:
        file_data = file_doc.to_dict() or {}
        source_file = file_data.get("source_file") or file_doc.id

        # 2) Stream all rows under this file
        row_docs = list(file_doc.reference.collection("rows").stream())

        embeddings_list = []
        row_numbers = []
        row_texts=[]

        for rdoc in row_docs:
            rdata = rdoc.to_dict() or {}
            emb = rdata.get("embedding")
            row_number = rdata.get("row_number")
            row_text = rdata.get("row_text")

            if emb is None or row_number is None or row_text is None:
                continue

            embeddings_list.append(emb)
            row_numbers.append(row_number)
            row_texts.append(row_text)

        if not embeddings_list:
            continue

        # 3) Batch cosine similarity
        embeddings_matrix = np.array(embeddings_list, dtype=np.float32)
        norms = np.linalg.norm(embeddings_matrix, axis=1)

        # avoid division by zero
        norms[norms == 0] = 1e-8

        scores = (embeddings_matrix @ query_vec) / (norms * query_norm)

        # 4) Collect matches, row_data is {} here because we reconstruct later from CSV
        for row_num, score, row_text in zip(row_numbers, scores, row_texts):
            all_matches.append({
                "row_data": {},             
                "score": float(score),
                "source_file": source_file,
                "row_number": row_num,
                "row_text": row_text
            })

    # 5) Top-k
    return nlargest(top_k, all_matches, key=lambda x: x["score"])