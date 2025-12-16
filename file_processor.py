import json
import math
from pathlib import Path
import pandas as pd

from text_cleaner import clean_text
from llm_service import get_embeddings

# import Firestore client
from firebase_client import db
from google.cloud import firestore


def load_csv(file_path: Path) -> list[dict]:
    df = pd.read_csv(file_path)
    return df.to_dict('records')


def generate_row_embeddings(file_path: Path, embeddings_dir: Path) -> Path:
    file_path = Path(file_path)
    embeddings_dir = Path(embeddings_dir)
    
    data = load_csv(file_path)
    first_column = next(iter(data[0].keys())) # Get the name of the first column
    
    # Generate embeddings for each row
    rows_with_embeddings = []
    # for idx, row in enumerate(data, start=1):
    for row in data:
        original_id = row.get(first_column)
        # Skip columns where value is NaN
        filtered_items = {
            k: v for k, v in row.items()
            if not (v is None or (isinstance(v, float) and math.isnan(v)))
        }

        row_text = ", ".join([f"{k}: {v}" for k, v in filtered_items.items()])
        cleaned_row = clean_text(row_text)
        embedding = get_embeddings(cleaned_row)
        print(f"Generated embedding for row {original_id}")
        rows_with_embeddings.append({
            # "row_data": filtered_items,
            "row_text": row_text,
            # "cleaned_text": cleaned_row,
            "rownumber": original_id,
            "embedding": embedding
        })
        # print(f"Generated embedding for row {idx}")

    # Payload object we'll save to JSON AND Firestore
    embeddings_obj = {
        "source_file": file_path.name,
        "total_rows": len(rows_with_embeddings),
        "rows": rows_with_embeddings,
    }
    
    # Save embeddings to JSON file
    output_path = embeddings_dir / f"{file_path.stem}_embeddings.json"
    output_path.write_text(json.dumps({
        "source_file": file_path.name,
        "total_rows": len(rows_with_embeddings),
        "rows": rows_with_embeddings
    }, indent=2))
    
     # 2)NEW: Save the same embeddings to Firestore
    store_embeddings_in_firestore(embeddings_obj)

    return output_path

# 🔹 Helper to push one file's embeddings to Firestore
def store_embeddings_in_firestore(embeddings_obj: dict):
    """
    embeddings_obj format:
    {
        "source_file": "Aamir_1.csv",
        "total_rows": 1000,
        "rows": [
            {
                "rownumber": 1,
                "embedding": [...],
            },
            ...
        ]
    }
    """
    source_file = embeddings_obj["source_file"]
    total_rows = embeddings_obj.get("total_rows", 0)
    rows = embeddings_obj.get("rows", [])

    print(f"Writing to Firestore for file: {source_file}, rows: {len(rows)}")

    # File-level doc
    file_doc_ref = db.collection("embedding_files").document(source_file)
    file_doc_ref.set({
        "source_file": source_file,
        "total_rows": total_rows,
        "created_at": firestore.SERVER_TIMESTAMP,
    })

    rows_collection = file_doc_ref.collection("rows")

    # SIMPLE version: 1 write per row (easy to debug)
    written = 0
    for row in rows:
        row_number = row.get("rownumber")
        embedding = row.get("embedding")
        row_text = row.get("row_text")

        if row_number is None or embedding is None:
            print(f"Skipping row with missing data: {row}")
            continue

        doc_id = str(row_number)
        rows_collection.document(doc_id).set({
            "row_number": row_number,
            "embedding": embedding,
            "row_text": row_text
        })
        written += 1

    print(f"Written {written} row docs into subcollection 'rows' for {source_file}")