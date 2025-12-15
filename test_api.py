import requests
import json
import time

time.sleep(2)

BASE_URL = "http://127.0.0.1:8003"

print("=" * 70)
print("API ENDPOINT TESTS")
print("=" * 70)

print("\n[TEST 1] /search Endpoint - Semantic Search")
print("-" * 70)
try:
    response = requests.post(
        f"{BASE_URL}/search",
        json={"question": "how many stock available in warehouse a?"},
        timeout=30
    )
    result = response.json()
    print(f"Status Code: {response.status_code}")
    print(f"Response:\n{json.dumps(result, indent=2)}")
    print(f"\n✓ Total matches found: {result.get('total_matches', 0)}")
except Exception as e:
    print(f"✗ Error: {e}")

# Test 2: Chat Endpoint
print("\n" + "=" * 70)
print("[TEST 2] /chat Endpoint - With LLM Response")
print("-" * 70)
try:
    response = requests.post(
        f"{BASE_URL}/chat",
        json={"question": "what is the reorder level of warehouse a?"},
        timeout=60
    )
    result = response.json()
    print(f"Status Code: {response.status_code}")
    print(f"Response:\n{json.dumps(result, indent=2)}")
except Exception as e:
    print(f"✗ Error: {e}")

print("\n" + "=" * 70)
print("TESTS COMPLETED")
print("=" * 70)
