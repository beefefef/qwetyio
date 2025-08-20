import os
from huggingface_hub import snapshot_download

# Create the directory if it doesn't exist
output_dir = "dialofred_model"
os.makedirs(output_dir, exist_ok=True)

# Download the model files
snapshot_download(repo_id="TeraSpace/dialofred", local_dir=output_dir)

print(f"Модель TeraSpace/dialofred успешно скачана в папку: {output_dir}")
