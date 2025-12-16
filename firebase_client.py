from pathlib import Path
from google.cloud import firestore
from google.oauth2 import service_account

# Adjust this path to where your Firebase service account JSON really is
SERVICE_ACCOUNT_FILE = r"D:\Gen AI\Mini Project 1\Mini Project 1\secrets\firebase-key.json"


credentials = service_account.Credentials.from_service_account_file(
    SERVICE_ACCOUNT_FILE
)

# Create a Firestore client using these credentials
db = firestore.Client(credentials=credentials, project=credentials.project_id)