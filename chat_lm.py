from mlx_lm import load, stream_generate

def main():
    # Path provided by user
    model_path = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
    
    print(f"Loading model from {model_path}...")
    try:
        model, tokenizer = load(model_path)
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Please ensure the path points to a valid model directory (e.g., inside 'snapshots/<hash>').")
        return

    print("Model loaded. Type 'quit' to exit.")
    
    messages = []
    
    while True:
        try:
            user_input = input("\nUser: ")
        except KeyboardInterrupt:
            break
            
        if user_input.lower() in ['quit', 'exit']:
            break
            
        messages.append({"role": "user", "content": user_input})
        
        # Apply chat template
        if hasattr(tokenizer, "apply_chat_template"):
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            # Fallback if no chat template (unlikely for Instruct models)
            prompt = f"User: {user_input}\nAssistant:"
        
        print("Assistant: ", end="", flush=True)
        
        response_text = ""
        # stream_generate yields response objects
        for response in stream_generate(model, tokenizer, prompt=prompt, max_tokens=1024):
            print(response.text, end="", flush=True)
            response_text += response.text
            
        print() # Newline after generation
        messages.append({"role": "assistant", "content": response_text})

if __name__ == "__main__":
    main()
