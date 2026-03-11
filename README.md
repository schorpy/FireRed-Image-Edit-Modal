IMAGE_B64=$(base64 -w 0 input/image.jpg)
curl -X POST "https://firered-image-edit-dev.modal.run" \
  -H "Content-Type: application/json" \
  -H "Modal-Key: wk-" \
  -H "Modal-Secret: ws-" \
  -d "{
    \"prompt\": \"photorealistic man wear black jacket\",
    \"input_images_b64\": [\"$IMAGE_B64\"],
    \"loras\": [{\"id_or_url\": \"boreal-qwen.safetensors\", \"weight\": 0.8}]
  }"