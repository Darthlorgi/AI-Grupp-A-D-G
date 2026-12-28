﻿import threading
import customtkinter as ctk
import torch
from diffusers import AutoPipelineForText2Image
from openai import OpenAI

# 1. Connect to local Ollama
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
MODEL_NAME = "llama3.2"

# 2. Load local SDXL-Turbo onto your RTX 4090
print("Loading image generator onto RTX 4090 (first run downloads ~6GB)...")
pipe = AutoPipelineForText2Image.from_pretrained(
    "stabilityai/sdxl-turbo", torch_dtype=torch.float16, variant="fp16"
).to("cuda")

system_prompt = """
You are the Dungeon Master running Baldur's Gate 1 as an open-ended text RPG.
- Never present numbered dialogue options. Let the player speak naturally.
- Prevent cheating or spawning unearned items.
- End EVERY reply with a [STATE] line and an line describing the visual scene in 10 words.

FORMAT:
(1-2 paragraphs of story)
What do you do?

[STATE | Location: Candlekeep | HP: 12/12 | Gold: 20 | Inventory: Quarterstaff, Leather Armor]
[IMAGE | medieval stone library courtyard at dusk, fantasy oil painting]
"""

messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": "Begin in Candlekeep as Gorion approaches me urgently."}
]

# 3. Build the Desktop Window
ctk.set_appearance_mode("dark")
app = ctk.CTk()
app.title("Baldur's Gate AI Dungeon Master (RTX 4090 Edition)")
app.geometry("950x800")

image_label = ctk.CTkLabel(app, text="Generating opening scene...", width=512, height=320)
image_label.pack(pady=10)

state_label = ctk.CTkLabel(app, text="[STATE | Loading...]", font=("Consolas", 13, "bold"), text_color="#e0b050")
state_label.pack(pady=5)

story_box = ctk.CTkTextbox(app, width=880, height=310, font=("Georgia", 15), wrap="word")
story_box.pack(pady=10)

input_frame = ctk.CTkFrame(app)
input_frame.pack(pady=10, fill="x", padx=35)

user_entry = ctk.CTkEntry(input_frame, placeholder_text="What do you say or do?", font=("Georgia", 14))
user_entry.pack(side="left", fill="x", expand=True, padx=(0, 10))

def generate_turn():
    response = client.chat.completions.create(model=MODEL_NAME, messages=messages)
    full_reply = response.choices[0].message.content
    messages.append({"role": "assistant", "content": full_reply})

    story_lines = []
    image_prompt = "high fantasy"
    for line in full_reply.splitlines():
        if line.startswith("[STATE"):
            state_label.configure(text=line)
        elif line.startswith("[IMAGE"):
            image_prompt = line.replace("[IMAGE |", "").replace("]", "").strip() + ", high fantasy"
        else:
            story_lines.append(line)

    clean_story = "\n".join(story_lines).strip()
    story_box.insert("end", f"DM:\n{clean_story}\n\n" + "-"*60 + "\n\n")
    story_box.see("end")

    img = pipe(prompt=image_prompt, num_inference_steps=4, guidance_scale=0.0, width=512, height=320).images[0]
    ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=(512, 320))
    image_label.configure(image=ctk_img, text="")

def send_action(event=None):
    action = user_entry.get().strip()
    if not action:
        return
    user_entry.delete(0, "end")
    story_box.insert("end", f"YOU: {action}\n\n")
    messages.append({"role": "user", "content": action})
    threading.Thread(target=generate_turn, daemon=True).start()

send_btn = ctk.CTkButton(input_frame, text="Act", command=send_action, width=100)
send_btn.pack(side="right")
user_entry.bind("<Return>", send_action)

threading.Thread(target=generate_turn, daemon=True).start()
app.mainloop()
