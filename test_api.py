import requests

# Make sure your Uvicorn server is running on port 8000!

# 1. Test the Ingest API (Uses multipart/form-data)
print("--- Testing /ingest ---")
try:
    # Open the file in binary mode
    with open('test.txt', 'rb') as f:
        # 'files' tells requests to send it as multipart/form-data
        # 'data' sends the strategy as a form field
        response = requests.post(
            'http://127.0.0.1:8000/ingest',
            data={'strategy': 'semantic'},
            files={'file': f},
            
        )
    print("Status Code:", response.status_code)
    print("Response:", response.json())
except Exception as e:
    print("Error during ingest:", e)


# 2. Test the Search API (Uses application/json)
print("\n--- Testing /search ---")
search_payload = {
    "query": "Who walked on the moon?", 
    "top_k": 1
}
# 'json=' automatically sets the Content-Type to application/json
response = requests.post('http://127.0.0.1:8000/search', json=search_payload)

print("Status Code:", response.status_code)
if response.status_code == 200:
    print("Response:", response.json())
else:
    # This will print the exact error FastAPI is complaining about
    print("Error Text:", response.text) 