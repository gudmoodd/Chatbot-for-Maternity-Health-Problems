import requests

collection_name = "maternity_rag_chunks"  # Replace with your collection name
qdrant_url = f"http://localhost:6333/collections/{collection_name}"

response = requests.delete(qdrant_url)

if response.status_code == 200:
    print(f"Collection '{collection_name}' deleted successfully.")
else:
    print(f"Failed to delete collection '{collection_name}'. Status code: {response.status_code}")
    print("Response:", response.text)