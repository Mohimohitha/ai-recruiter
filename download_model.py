# download_model.py
import os
from sentence_transformers import SentenceTransformer

# Create the exact directory structure your rank.py expects
target_dir = "./models/all-MiniLM-L6-v2"
os.makedirs(target_dir, exist_ok=True)

print("Downloading and caching all-MiniLM-L6-v2 weights locally...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# Save directly to your project folder
model.save(target_dir)
print(f"Weights successfully secured in: {target_dir}")