# AutoProcessor — loads the correct input processor for a given model
from transformers import AutoProcessor
# Qwen2_5_VLForConditionalGeneration — the vision-language model class for Qwen2.5-VL
from transformers import Qwen2_5_VLForConditionalGeneration # type: ignore
# process_vision_info — utility to prepare image inputs for Qwen
from qwen_vl_utils import process_vision_info
# Path — for handling file and directory paths
from pathlib import Path
import torch

# Load model and processor once at module level so we don't reload per page
MODEL_NAME = "Qwen/Qwen2.5-VL-7B-Instruct"

processor = AutoProcessor.from_pretrained(MODEL_NAME)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_NAME,
    # Load in float16 to reduce VRAM usage
    torch_dtype=torch.float16,
    # Automatically place model on GPU if available
    device_map="auto"
)

def images_to_text(image_paths: list, cache_dir: str = "output/text_cache") -> list:
    # Create cache directory if it doesn't exist
    Path(cache_dir).mkdir(parents=True, exist_ok=True)

    extracted_texts = []

    for image_path in image_paths:
        # Build a cache filename based on the image filename
        page_name = Path(image_path).stem
        cache_path = f"{cache_dir}/{page_name}.txt"

        # If we already extracted this page, load from disk instead
        if Path(cache_path).exists():
            print(f"Loading from cache: {cache_path}")
            with open(cache_path, "r") as f:
                extracted_texts.append(f.read())
            continue

        # Build the message in the format Qwen expects
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": "Extract all the text from this page exactly as it appears."}
                ]
            }
        ]

        # Process inputs into tensors the model can read
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text],
            images=image_inputs,
            return_tensors="pt"
        ).to("cuda")

        # Run inference
        with torch.no_grad():
            output_ids = model.generate(**inputs, max_new_tokens=2048)

        # Decode the output tokens back into a string
        output_text = processor.batch_decode(output_ids, skip_special_tokens=True)[0]
        extracted_texts.append(output_text)

        # Save to cache
        with open(cache_path, "w") as f:
            f.write(output_text)

        print(f"Extracted: {image_path}")

    return extracted_texts