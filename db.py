from google.cloud import firestore
from google.oauth2 import service_account

# 1. Path to your JSON key (adjust if your filename is different)
SERVICE_ACCOUNT_FILE = r"D:\Gen AI\Mini Project 1\Mini Project 1\secrets\firebase-key.json"

# 2. Create credentials object
credentials = service_account.Credentials.from_service_account_file(
    SERVICE_ACCOUNT_FILE
)

# 3. Create Firestore client with explicit credentials
db = firestore.Client(credentials=credentials)

def test_connection():
    # write a tiny test doc
    doc_ref = db.collection("test_collection").document("hello")
    doc_ref.set({"message": "Hello from Python VS Code!"})

    # read it back
    snapshot = doc_ref.get()
    print("Read from Firestore:", snapshot.to_dict())


if __name__ == "__main__":
    test_connection()
