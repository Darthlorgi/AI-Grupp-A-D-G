import os
from openai import OpenAI

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
MODEL_NAME = os.getenv("OLLAMA_MODEL", "llama3.2")
MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "12"))

client = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")

system_prompt = """
You are an imaginative and fair Dungeon Master running a text-based fantasy RPG.
- Describe the setting, atmosphere, and immediate situation vividly in 1-2 short paragraphs.
- Track the player's health, inventory, and choices logically.
- End every turn by asking "What do you do?" without deciding the player's actions for them.
- Keep pacing snappy and engaging.
""".strip()

messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": "Start a new fantasy adventure for me."},
]


def trim_messages() -> None:
    """Behåll systemprompten och de senaste meddelandena."""
    if len(messages) > MAX_HISTORY_MESSAGES + 1:
        messages[1:] = messages[-MAX_HISTORY_MESSAGES:]


def ensure_image_pipe():
    """Load SDXL-Turbo onto CUDA once, raising an error if CUDA is unavailable."""
    global pipe
    with pipe_lock:
        if pipe is None:
            if not torch.cuda.is_available():
                raise RuntimeError("Torch not compiled with CUDA enabled")
            app.after(
                0,
                lambda: image_label.configure(
                    text="Loading SDXL-Turbo onto RTX 4090...", image=None
                ),
            )
            pipe = AutoPipelineForText2Image.from_pretrained(
                "stabilityai/sdxl-turbo", torch_dtype=torch.float16, variant="fp16"
            ).to("cuda")
    return pipe

print("--- AI DUNGEON MASTER ---")
print("(Type 'quit' to exit)\n")

try:
    while True:
        trim_messages()
        print("DM: ", end="", flush=True)

        stream = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            stream=True,
        )

        dm_reply = ""
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                print(delta, end="", flush=True)
                dm_reply += delta

        print("\n")
        messages.append({"role": "assistant", "content": dm_reply})

        player_action = input("You: ").strip()
        print()

        if player_action.lower() in {"quit", "exit"}:
            print("Adventure ended!")
            break

        if not player_action:
            continue

        messages.append({"role": "user", "content": player_action})
except KeyboardInterrupt:
    print("\nAdventure ended!")
    