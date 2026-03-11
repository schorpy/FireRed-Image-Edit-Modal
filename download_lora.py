
from pathlib import Path
import os
import urllib.request
import modal

CACHE_DIR = Path("/cache")
LORA_DIR  = Path("/loras")

cache_volume = modal.Volume.from_name("hf-hub-cache", create_if_missing=True)
lora_volume  = modal.Volume.from_name("lora-cache",   create_if_missing=True)

# ✅ Define image with requests installed
image = modal.Image.debian_slim().pip_install("requests")

app = modal.App("lora-app")

@app.function(
    image=image,   # ✅ attach image to the function
    volumes={str(LORA_DIR): lora_volume}
)
def download_lora():
    model_id = "2181911"    # numeric ID from CivitAI URL
    token    = "xxxx"   # from civitai.com/user/account

    # ✅ Token goes in the URL as a query param (per CivitAI docs)
    url  = f"https://civitai.com/api/download/models/{model_id}?token={token}"
    path = LORA_DIR / "loras" / "boreal-qwen.safetensors"
    os.makedirs(path.parent, exist_ok=True)

    if not path.exists():
        print("Downloading...")
        req = urllib.request.Request(url, headers={
            "User-Agent": "Mozilla/5.0"
        })

        # ✅ Use requests instead of urllib — it follows redirects automatically
        import requests
        response = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, stream=True)

        if response.status_code == 200:
            with open(path, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            print(f"Download complete! Saved to {path}")
            lora_volume.commit()   # ✅ persist to Modal volume
        else:
            print(f"HTTP Error: {response.status_code} - {response.text}")
    else:
        print(f"LoRA already exists at: {path}")