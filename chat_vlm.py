import os
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_image
from mlx_vlm.video_generate import process_vision_info

def main():
    # Path provided by user
    model_path = "mlx-community/Qwen2-VL-2B-Instruct-4bit"
    
    print(f"Loading model from {model_path}...")
    try:
        model, processor = load(model_path)
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Please ensure the path points to a valid model directory (e.g., inside 'snapshots/<hash>').")
        return

    print("Model loaded. Type 'quit' to exit.")

    while True:
        try:
            user_input = input("\nUser: ")
        except KeyboardInterrupt:
            break

        if user_input.lower() in ['quit', 'exit']:
            break
            
        # Construct messages
        # Qwen2-VL and other VLMs often handle images via the processor or specific prompt formatting.
        # mlx-vlm's generate function takes 'image' as an argument.
        # For chat history, we maintain the text list.
        
        # Collect optional images for this turn
        image_paths_raw = input("Image paths for this message (comma-separated, blank for none): ").strip()
        images = []
        if image_paths_raw:
            for path in [p.strip() for p in image_paths_raw.split(',') if p.strip()]:
                images.append(path)

        audio_paths_raw = input("Audio paths for this message (comma-separated, blank for none): ").strip()
        audios = []
        if audio_paths_raw:
            for path in [p.strip() for p in audio_paths_raw.split(',') if p.strip()]:
                audios.append(path)

        prompt = apply_chat_template(
            prompt=user_input,
            config=model.config,
            processor=processor,
            add_generation_prompt=True,
            num_images=len(images),
            num_audios=len(audios),
            )

        print("Assistant: ", end="", flush=True)
        
        # mlx_vlm.generate expects an iterable when images are provided
        response_obj = generate(
            model, 
            processor, 
            prompt=prompt, 
            image=images if images else None,
            audio=audios if audios else None,
            verbose=True
        )
        response_text = response_obj if isinstance(response_obj, str) else getattr(response_obj, "text", str(response_obj))
        
        # If verbose=True didn't print a newline at the end, we might want one.
        if not response_text.endswith("\n"):
            print()
            
        messages.append({"role": "assistant", "content": response_text})

if __name__ == "__main__":
    main()
