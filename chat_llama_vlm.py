import base64
import mimetypes
import os
from pathlib import Path

from huggingface_hub import hf_hub_download
from llama_cpp import Llama


def encode_image_to_data_url(path: str) -> str:
    """Convert an image file to a base64 data URL accepted by llama.cpp."""
    with open(path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("ascii")
    mime_type, _ = mimetypes.guess_type(path)
    mime_type = mime_type or "application/octet-stream"
    return f"data:{mime_type};base64,{encoded}"


def load_model(model_path: str) -> Llama:
    """Initialize the llama.cpp model."""
    return Llama(
        model_path=model_path,
        n_ctx=int(os.getenv("LLAMA_CONTEXT", "4096")),
        n_gpu_layers=int(os.getenv("LLAMA_GPU_LAYERS", "-1")),
        chat_format=os.getenv("LLAMA_CHAT_FORMAT", "qwen2"),
        logits_all=False,
        verbose=False,
    )


def resolve_model_file() -> Path:
    """Find or download the requested GGUF file using Hugging Face Hub."""
    env_path = os.getenv("LLAMA_MODEL_PATH")
    if env_path:
        env_path_obj = Path(env_path).expanduser()
        if env_path_obj.exists():
            return env_path_obj

    default_repo = os.getenv("LLAMA_REPO_ID", "Liyulingyue/PaddleOCR-VL-half-GGUF")
    default_filename = os.getenv("LLAMA_REPO_FILENAME", "PaddleOCR-VL-half-GGUF.gguf")

    user_source = input(f"Local GGUF path or Hugging Face repo id [{default_repo}]: ").strip()
    if not user_source:
        user_source = default_repo

    source_path = Path(user_source).expanduser()
    if source_path.exists():
        if source_path.is_dir():
            raise ValueError(f"Provided path {source_path} is a directory; point to the GGUF file itself.")
        return source_path

    filename = input(f"Filename inside the repo [{default_filename}]: ").strip() or default_filename

    print(f"Downloading {filename} from {user_source} via Hugging Face Hub...")
    downloaded = hf_hub_download(repo_id=user_source, filename=filename)
    return Path(downloaded)


def main() -> None:
    try:
        model_path = resolve_model_file()
    except Exception as exc:
        print(f"Failed to obtain model file: {exc}")
        return

    print(f"Using model file: {model_path}")
    print("Loading model... (this can take a bit)")
    try:
        llm = load_model(str(model_path))
    except Exception as exc:
        print(f"Failed to load model: {exc}")
        return

    system_prompt = os.getenv("LLAMA_SYSTEM_PROMPT", "You are a helpful multimodal assistant.")
    messages = [{"role": "system", "content": system_prompt}]

    print("Model ready. Type 'quit' or 'exit' to stop.")

    while True:
        try:
            user_text = input("\nUser: ")
        except KeyboardInterrupt:
            print("\nExiting...")
            break

        if user_text.strip().lower() in {"quit", "exit"}:
            break

        image_paths_raw = input("Image paths (comma-separated, blank for none): ").strip()
        data_urls = []
        if image_paths_raw:
            for raw in image_paths_raw.split(","):
                candidate = raw.strip()
                if not candidate:
                    continue
                if not Path(candidate).exists():
                    print(f"  Skipping missing image: {candidate}")
                    continue
                try:
                    data_urls.append(encode_image_to_data_url(candidate))
                    print(f"  Loaded image: {candidate}")
                except Exception as exc:
                    print(f"  Failed to read {candidate}: {exc}")

        # Compose multimodal content for this user message
        content = [{"type": "image_url", "image_url": {"url": url}} for url in data_urls]
        content.append({"type": "text", "text": user_text})
        messages.append({"role": "user", "content": content})

        print("Assistant: ", end="", flush=True)
        assistant_reply = ""
        try:
            stream = llm.create_chat_completion(
                messages=messages,
                stream=True,
            )
            for chunk in stream:
                choice = chunk["choices"][0]
                delta = choice.get("delta", {})
                token = delta.get("content")
                if token:
                    print(token, end="", flush=True)
                    assistant_reply += token
            print()
        except Exception as exc:
            print(f"\nGeneration error: {exc}")
            continue

        messages.append({"role": "assistant", "content": assistant_reply})


if __name__ == "__main__":
    main()
