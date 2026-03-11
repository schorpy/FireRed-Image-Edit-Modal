from io import BytesIO
from pathlib import Path
from typing import Optional
import uuid
import random
import os
import base64
import hashlib
import math
import boto3
from botocore.config import Config

import modal
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Image / environment
# ---------------------------------------------------------------------------

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu22.04",
        add_python="3.11",
    )
    .entrypoint([])
    .apt_install("git")
    .pip_install("uv")
    .run_commands(
        "uv pip install --system --compile-bytecode "
        "fastapi uvicorn torch==2.7.1 boto3 requests pillow peft "
        "accelerate safetensors torchvision "
        "--extra-index-url https://download.pytorch.org/whl/cu128"
    )
    .run_commands(
        "uv pip install --system --compile-bytecode "
        "git+https://github.com/huggingface/transformers "
        "git+https://github.com/huggingface/diffusers "
        "pillow-heif"
    )
    .env({
        "HF_HOME": "/cache",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TRANSFORMERS_NO_ADVISORY_WARNINGS": "1",
        "DISABLE_CACHING_ALLOCATOR_WARMUP": "1",
    })
)

MODEL_NAME = "FireRedTeam/FireRed-Image-Edit-1.1"
LORA_REPO  = "FireRedTeam/FireRed-Image-Edit-LoRA-Zoo"

# Built-in LoRAs from FireRedTeam
BUILTIN_ADAPTERS = {
    "covercraft": "FireRed-Image-Edit-Covercraft.safetensors",
    "lightning":  "FireRed-Image-Edit-Lightning-8steps-v1.0.safetensors",
    "makeup":     "FireRed-Image-Edit-Makeup.safetensors",
}

LIGHTNING_STEPS = 8
LIGHTNING_CFG   = 1.0
DEFAULT_STEPS   = 15
DEFAULT_CFG     = 4.0

CACHE_DIR = Path("/cache")
LORA_DIR  = Path("/loras")

cache_volume = modal.Volume.from_name("hf-hub-cache", create_if_missing=True)
lora_volume  = modal.Volume.from_name("lora-cache",   create_if_missing=True)

app = modal.App("firered-image-edit")

with image.imports():
    import torch
    from PIL import Image
    from diffusers import QwenImageEditPlusPipeline
    from fastapi import HTTPException


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------

class LoraSpec(BaseModel):
    """
    Pass a character / style LoRA by its path inside the lora-cache volume.

    Upload your LoRA once:
      modal volume put lora-cache <local.safetensors> loras/<local.safetensors>

    Then reference it in every request:
      { "id_or_url": "my-character.safetensors", "weight": 0.8 }

    Accepted formats (same as Z-Image):
      "my-character.safetensors"              -> /loras/loras/my-character.safetensors
      "loras/my-character.safetensors"        -> /loras/loras/my-character.safetensors
      "/loras/loras/my-character.safetensors" -> absolute path
    """
    id_or_url: str
    weight: float = 1.0


class GenerateRequest(BaseModel):
    prompt: str
    input_images_b64: list[str] = Field(default_factory=list)

    loras: Optional[list[LoraSpec]] = None

    # Built-in FireRedTeam LoRA: "covercraft" | "lightning" | "makeup"
    builtin_lora: Optional[str] = None

    height: Optional[int] = None
    width: Optional[int] = None
    guidance_scale: float = DEFAULT_CFG
    steps: int = DEFAULT_STEPS
    seed: Optional[int] = None
    num_images: int = Field(default=1, ge=1, le=4)


class ImageResult(BaseModel):
    url: str
    object_key: str
    seed: int


class GenerateResponse(BaseModel):
    images: list[ImageResult]
    format: str
    loras_used: list[str] = []


# ---------------------------------------------------------------------------
# R2 upload helper
# ---------------------------------------------------------------------------

def upload_to_r2(image_bytes: bytes, object_key: str) -> str:
    s3 = boto3.client(
        "s3",
        endpoint_url=os.environ["R2_ENDPOINT_URL"],
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        config=Config(signature_version="s3v4"),
        region_name="auto",
    )
    s3.put_object(
        Bucket=os.environ["R2_BUCKET_NAME"],
        Key=object_key,
        Body=image_bytes,
        ContentType="image/png",
    )
    public_base = os.environ.get("R2_PUBLIC_URL", "").rstrip("/")
    return f"{public_base}/{object_key}"


# ---------------------------------------------------------------------------
# Dimension helpers
# ---------------------------------------------------------------------------

def snap_dimensions(w: int, h: int, divisor: int = 32) -> tuple[int, int]:
    return (round(w / divisor) * divisor, round(h / divisor) * divisor)


def auto_dimensions(images: list, max_area: int = 1024 * 1024) -> tuple[int, int]:
    if not images:
        return 1024, 1024
    img = images[0]
    ratio = img.width / img.height
    w = math.sqrt(max_area * ratio)
    h = w / ratio
    return snap_dimensions(int(w), int(h))


# ---------------------------------------------------------------------------
# LoRA volume path resolver  (identical logic to Z-Image)
# ---------------------------------------------------------------------------

def resolve_lora_path(id_or_url: str) -> Path:
    path = Path(id_or_url)
    if path.is_absolute():
        lora_path = path
    elif id_or_url.startswith("loras/"):
        lora_path = LORA_DIR / path
    else:
        lora_path = LORA_DIR / "loras" / path.name

    if not lora_path.exists():
        raise HTTPException(
            status_code=404,
            detail=(
                f"LoRA not found at {lora_path}. "
                f"Upload it with: modal volume put lora-cache "
                f"<file.safetensors> loras/<file.safetensors>"
            ),
        )
    print(f"[LoRA] Resolved: {lora_path}")
    return lora_path


# ---------------------------------------------------------------------------
# One-time model download
# modal run firered_modal.py::download_model
# ---------------------------------------------------------------------------

@app.function(
    image=image,
    volumes={CACHE_DIR: cache_volume},
    timeout=30 * 60,
    secrets=[modal.Secret.from_name("hf-secret")],
)
def download_model():
    from huggingface_hub import snapshot_download
    hf_token = os.environ.get("HF_TOKEN")
    print(f"Downloading {MODEL_NAME} ...")
    snapshot_download(MODEL_NAME, cache_dir=CACHE_DIR, token=hf_token)
    cache_volume.commit()
    print("Done.")


# ---------------------------------------------------------------------------
# GPU model class + endpoint
# ---------------------------------------------------------------------------

@app.cls(
    image=image,
    gpu="L40S",
    volumes={CACHE_DIR: cache_volume, LORA_DIR: lora_volume},
    scaledown_window=120,
    timeout=10 * 60,
    secrets=[modal.Secret.from_name("hf-secret")],
)
class FireRedEditModel:

    @modal.enter()
    def load_model(self):
        hf_token = os.environ.get("HF_TOKEN")

        self.pipe = QwenImageEditPlusPipeline.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.bfloat16,
            cache_dir=CACHE_DIR,
            token=hf_token,
            local_files_only=True,
            device_map="balanced",
        )

        torch.cuda.empty_cache()
        self._loaded_adapters: set[str] = set()

    # ------------------------------------------------------------------
    # LoRA loading
    # ------------------------------------------------------------------

    def _load_builtin_lora(self, name: str) -> str:
        """Load an official FireRedTeam LoRA. Returns adapter_name."""
        name = name.lower()
        weight_file = BUILTIN_ADAPTERS.get(name)
        if not weight_file:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown built-in LoRA '{name}'. "
                       f"Available: {list(BUILTIN_ADAPTERS)}",
            )
        adapter_name = f"builtin_{name}"
        if adapter_name not in self._loaded_adapters:
            print(f"[LoRA] Loading built-in: {name}")
            self.pipe.load_lora_weights(
                LORA_REPO,
                weight_name=weight_file,
                adapter_name=adapter_name,
            )
            self._loaded_adapters.add(adapter_name)
        return adapter_name

    def _load_volume_lora(self, spec: LoraSpec) -> str:
        """Load a LoRA from the lora-cache volume. Returns adapter_name."""
        lora_path    = resolve_lora_path(spec.id_or_url)
        adapter_name = f"vol_{hashlib.md5(str(lora_path).encode()).hexdigest()[:10]}"

        if adapter_name not in self._loaded_adapters:
            print(f"[LoRA] Loading from volume: {lora_path.name}")
            self.pipe.load_lora_weights(
                str(lora_path),
                adapter_name=adapter_name,
            )
            self._loaded_adapters.add(adapter_name)
        return adapter_name

    def _apply_loras(self, req: GenerateRequest) -> list[str]:
        """
        Collect all adapters, set their weights, return human-readable labels.

        Stacking order:
          1. volume LoRAs  (character / style) — applied first
          2. built-in LoRA (makeup / covercraft / lightning) — applied on top
        """
        if req.loras:
            lora_volume.reload()

        adapter_names:   list[str]   = []
        adapter_weights: list[float] = []
        labels:          list[str]   = []

        # --- volume LoRAs (character / style) ---
        if req.loras:
            for spec in req.loras:
                name = self._load_volume_lora(spec)
                adapter_names.append(name)
                adapter_weights.append(spec.weight)
                labels.append(Path(spec.id_or_url).name)

        # --- built-in LoRA ---
        if req.builtin_lora:
            name = self._load_builtin_lora(req.builtin_lora)
            adapter_names.append(name)
            adapter_weights.append(1.0)
            labels.append(req.builtin_lora.lower())

        if adapter_names:
            self.pipe.set_adapters(adapter_names, adapter_weights=adapter_weights)
        else:
            if self._loaded_adapters:
                self.pipe.set_adapters([], adapter_weights=[])

        return labels

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def _decode_images(self, b64_list: list[str]) -> list:
        result = []
        for b64 in b64_list:
            raw = base64.b64decode(b64)
            img = Image.open(BytesIO(raw)).convert("RGB")
            result.append(img)
        return result

    def _run_inference(self, req: GenerateRequest) -> GenerateResponse:
        loras_used = self._apply_loras(req)

        # Lightning forces fixed settings
        steps = req.steps
        cfg   = req.guidance_scale
        if req.builtin_lora and req.builtin_lora.lower() == "lightning":
            steps = LIGHTNING_STEPS
            cfg   = LIGHTNING_CFG

        pil_images = self._decode_images(req.input_images_b64)

        if req.height and req.width:
            w, h = snap_dimensions(req.width, req.height)
        else:
            w, h = auto_dimensions(pil_images)

        seed      = req.seed if req.seed is not None else random.randint(0, 2**32 - 1)
        generator = torch.Generator(device="cuda").manual_seed(seed)

        try:
            output = self.pipe(
                image=pil_images if pil_images else None,
                prompt=req.prompt,
                height=h,
                width=w,
                negative_prompt=" ",
                num_inference_steps=steps,
                true_cfg_scale=cfg,
                generator=generator,
                num_images_per_prompt=req.num_images,
            )
        finally:
            # Unload after every request — keeps VRAM clean for next call
            if loras_used:
                self.pipe.unload_lora_weights()
                self._loaded_adapters.clear()
                torch.cuda.empty_cache()

        results = []
        for img in output.images:
            buf = BytesIO()
            img.save(buf, format="PNG")
            object_key = f"firered/{uuid.uuid4()}.png"
            url = upload_to_r2(buf.getvalue(), object_key)
            results.append(ImageResult(url=url, object_key=object_key, seed=seed))

        return GenerateResponse(images=results, format="png", loras_used=loras_used)

    @modal.fastapi_endpoint(method="POST", requires_proxy_auth=True)
    def generate(self, req: GenerateRequest) -> GenerateResponse:
        if not req.prompt:
            raise HTTPException(status_code=400, detail="'prompt' is required")
        return self._run_inference(req)


# ---------------------------------------------------------------------------
# Local entrypoint for testing
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def main():
    import requests as req_lib

    server       = FireRedEditModel()
    endpoint_url = server.generate.get_web_url()
    print(f"Endpoint: {endpoint_url}")

    test_image_b64 = []
    if os.path.exists("test_input.jpg"):
        with open("test_input.jpg", "rb") as f:
            test_image_b64 = [base64.b64encode(f.read()).decode()]

    payload = GenerateRequest(
        prompt="wearing a red dress, standing in a garden",
        input_images_b64=test_image_b64,
        loras=[LoraSpec(id_or_url="my-character.safetensors", weight=0.8)],
        builtin_lora="makeup",
        steps=25,
        guidance_scale=4.0,
        num_images=1,
    )

    resp = req_lib.post(endpoint_url, json=payload.model_dump())
    resp.raise_for_status()
    result = GenerateResponse(**resp.json())
    for img in result.images:
        print(f"  URL       : {img.url}")
        print(f"  seed      : {img.seed}")
    print(f"  loras used: {result.loras_used}")