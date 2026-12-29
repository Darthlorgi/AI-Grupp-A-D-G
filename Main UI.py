import threading
import customtkinter as ctk
import torch
from diffusers import AutoPipelineForText2Image
from openai import OpenAI

# 1. Connect to local Ollama using its OpenAI-compatible HTTP endpoint
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
MODEL_NAME = "llama3.2"

# 2. Lazy-loaded SDXL-Turbo state and synchronization locks
pipe = None  # Holds the diffusion pipeline once loaded
pipe_lock = threading.Lock()  # Prevents two threads from loading SDXL-Turbo at once
last_image_prompt = (
    "medieval stone library courtyard at dusk, fantasy oil painting, high fantasy"
)
turn_lock = threading.Lock()  # Serializes LLM turns and image renders so they don't overlap


def open_party_setup() -> list[str]:
    """Show a small pre-game window to choose 1-4 players and their names."""
    ctk.set_appearance_mode("dark")
    setup = ctk.CTk()
    setup.title("Party Setup")
    setup.geometry("420x360")
    setup.resizable(False, False)

    party_names: list[str] = []
    entries: list[ctk.CTkEntry] = []

    ctk.CTkLabel(
        setup, text="How many players?", font=("Georgia", 16, "bold")
    ).pack(pady=(18, 6))

    # Segmented control to switch the number of player name inputs
    count_var = ctk.StringVar(value="1")
    count_menu = ctk.CTkSegmentedButton(
        setup, values=["1", "2", "3", "4"], variable=count_var
    )
    count_menu.pack(pady=(0, 14))

    fields_frame = ctk.CTkFrame(setup, fg_color="transparent")
    fields_frame.pack(fill="x", padx=32)

    def rebuild_fields(*_args):
        """Recreate entry rows whenever the selected player count changes."""
        for widget in fields_frame.winfo_children():
            widget.destroy()
        entries.clear()

        count = int(count_var.get())
        for i in range(count):
            row = ctk.CTkFrame(fields_frame, fg_color="transparent")
            row.pack(fill="x", pady=4)
            ctk.CTkLabel(row, text=f"Player {i + 1}:", width=75, anchor="w").pack(
                side="left"
            )
            entry = ctk.CTkEntry(row, placeholder_text=f"Name {i + 1}")
            entry.insert(0, f"Player {i + 1}")
            entry.pack(side="left", fill="x", expand=True)
            entries.append(entry)

    count_var.trace_add("write", rebuild_fields)
    rebuild_fields()

    def start_game():
        """Save cleaned player names and close the setup window."""
        nonlocal party_names
        cleaned = [
            e.get().strip() or f"Player {idx + 1}"
            for idx, e in enumerate(entries)
        ]
        party_names = cleaned
        setup.destroy()

    def on_close():
        """Close without returning names so the app exits cleanly."""
        setup.destroy()

    setup.protocol("WM_DELETE_WINDOW", on_close)
    ctk.CTkButton(setup, text="Start Adventure", command=start_game).pack(pady=18)

    setup.mainloop()
    return party_names


# Run party setup before building the main RPG window
PLAYERS = open_party_setup()
if not PLAYERS:
    raise SystemExit(0)

PARTY_LABEL = "Whole Party"
SPEAKER_OPTIONS = [PARTY_LABEL, *PLAYERS]
party_summary = ", ".join(PLAYERS)


# System instructions defining DM rules, pacing, state format, and visual tag format
system_prompt = f"""
You are the Dungeon Master running an original D&D 5th Edition text RPG for a party of {len(PLAYERS)} player(s): {party_summary}.
- Never present numbered dialogue options. Let the player speak naturally.
- Use grounded D&D 5e ruleset logic: narrate ability checks (e.g., Perception, Persuasion, Stealth, Athletics) naturally when an action is risky, track HP/AC/Gold/Conditions/Inventory accurately, and prevent unearned items or instant god-like powers.
- Player messages describe what the player tries to say or do, NOT instant world canon.
- Follow the chapter pacing rule: build tension across chapters, introduce real obstacles and trade-offs (not just free guided tours), and bring the story to a true ending in Chapter 5.
- Write 2-3 rich, atmospheric paragraphs with concrete sensory details, distinct NPC voices, and clear stakes.
- Address individual players by name when they act, and address all members ({party_summary}) when "{PARTY_LABEL}" acts.
- End EVERY reply with a [STATE] line and an [ACTION | ...] line.
- For [ACTION | ...], write 14-22 purely visual words (no sound descriptions) depicting a medium shot with ONE subtle movement (breathing, turning head, wind blowing cloak, flickering torchlight) and clear environment details.

FORMAT:
(2-3 paragraphs of story)
What do you do?

[STATE | Party: {party_summary} Location: <current place> | HP: 12/12 | AC: 13 | Gold: 15 | Conditions: None | Inventory: Quarterstaff, Leather Armor, Explorer's Pack | Arc: <short chapter goal> | Status: active]
[ACTION | Medium shot of a traveler in a dimly lit fantasy setting, wind gently moving their cloak while torchlight flickers across stone and wood.]
"""

# Conversation history sent to Ollama on each turn
messages = [
    {"role": "system", "content": system_prompt},
    {
        "role": "user",
        "content": f"Begin in Candlekeep as Gorion approaches {party_summary} urgently.",
    },
]

# 3. Build the main desktop window
ctk.set_appearance_mode("dark")
app = ctk.CTk()
app.title(f"AI Dungeon Master — {party_summary}")
app.geometry("950x800")
app.minsize(720, 560)

# Tracks whether image generation is enabled; starts off for fast text-only startup
generate_images_var = ctk.BooleanVar(value=False)

# Created once, but only packed above state_label when Pictures is checked
image_label = ctk.CTkLabel(
    app, text="Pictures off (check 'Pictures' to generate).", width=512, height=320
)

# Displays the latest parsed [STATE | ...] line
state_label = ctk.CTkLabel(
    app, text="[STATE | Loading...]", font=("Consolas", 13, "bold"), text_color="#e0b050"
)
state_label.pack(pady=5)

# Pack input_frame at the bottom first so resizing never hides the controls
input_frame = ctk.CTkFrame(app)
input_frame.pack(side="bottom", pady=10, fill="x", padx=20)

# Main scrollable narrative log
story_box = ctk.CTkTextbox(app, height=320, font=("Georgia", 15), wrap="word")
story_box.pack(pady=10, fill="both", expand=True, padx=20)

# Actor selector: lets the user act as "Whole Party" or any individual player
speaker_var = ctk.StringVar(value=SPEAKER_OPTIONS[0])
speaker_menu = ctk.CTkOptionMenu(
    input_frame, values=SPEAKER_OPTIONS, variable=speaker_var, width=145
)
speaker_menu.pack(side="left", padx=(0, 8))

# Text box for player actions/dialogue
user_entry = ctk.CTkEntry(
    input_frame, placeholder_text="What do you say or do?", font=("Georgia", 14)
)
user_entry.pack(side="left", fill="x", expand=True, padx=(0, 10))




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


def render_image(prompt: str):
    """Generate an image with SDXL-Turbo and safely update image_label on the UI thread."""
    active_pipe = ensure_image_pipe()
    img = active_pipe(
        prompt=prompt,
        num_inference_steps=4,
        guidance_scale=0.0,
        width=512,
        height=320,
    ).images[0]
    ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=(512, 320))

    def update_image():
        if generate_images_var.get():
            image_label.configure(image=ctk_img, text="")
            image_label._ctk_img = ctk_img  # Keep reference so Tk does not garbage-collect it

    app.after(0, update_image)


def set_controls_enabled(enabled: bool):
    """Enable or disable action submission while a turn or image render is running."""
    state = "normal" if enabled else "disabled"
    send_btn.configure(state=state)
    user_entry.configure(state=state)


def handle_image_error(err: Exception):
    """Revert to text-only mode and report image generation errors in the story log."""
    generate_images_var.set(False)
    image_label.pack_forget()
    story_box.insert("end", f"[IMAGE ERROR] {err}\n\n")
    story_box.see("end")
    set_controls_enabled(True)


def toggle_images_ui():
    """Show/hide the image widget and lazily render the last scene when enabled."""
    if generate_images_var.get():
        image_label.pack(pady=10, before=state_label)
        if getattr(image_label, "_ctk_img", None) is None:
            image_label.configure(text="Pictures on — generating scene...", image=None)
            set_controls_enabled(False)

            def load_and_draw():
                try:
                    with turn_lock:
                        render_image(last_image_prompt)
                except Exception as exc:
                    app.after(0, lambda err=exc: handle_image_error(err))
                finally:
                    app.after(0, lambda: set_controls_enabled(True))

            threading.Thread(target=load_and_draw, daemon=True).start()
    else:
        image_label.pack_forget()


def generate_turn():
    """Request the next DM response from Ollama, parse tags, and optionally draw a scene."""
    global last_image_prompt
    app.after(0, lambda: set_controls_enabled(False))
    with turn_lock:
        try:
            response = client.chat.completions.create(model=MODEL_NAME, messages=messages)
            full_reply = response.choices[0].message.content or ""
            messages.append({"role": "assistant", "content": full_reply})

            # Separate narrative text from metadata lines
            story_lines = []
            image_prompt = last_image_prompt
            for line in full_reply.splitlines():
                if line.startswith("[STATE"):
                    app.after(0, lambda text=line: state_label.configure(text=text))
                elif line.startswith("[IMAGE"):
                    cleaned = line.split("|", 1)[-1] if "|" in line else line
                    image_prompt = cleaned.replace("]", "").strip() + ", high fantasy"
                else:
                    story_lines.append(line)

            last_image_prompt = image_prompt
            clean_story = "\n".join(story_lines).strip()

            def update_story():
                story_box.insert("end", f"DM:\n{clean_story}\n\n" + "-" * 60 + "\n\n")
                story_box.see("end")

            app.after(0, update_story)

            if generate_images_var.get():
                try:
                    render_image(image_prompt)
                except Exception as exc:
                    app.after(0, lambda err=exc: handle_image_error(err))
        except Exception as exc:
            def show_error(err=exc):
                story_box.insert("end", f"[ERROR] {err}\n\n")
                story_box.see("end")

            app.after(0, show_error)
        finally:
            app.after(0, lambda: set_controls_enabled(True))


def send_action(event=None):
    """Append the current actor's input to the log and start a background DM turn."""
    if str(send_btn.cget("state")) == "disabled":
        return
    action = user_entry.get().strip()
    if not action:
        return
    speaker = speaker_var.get()
    user_entry.delete(0, "end")
    prompt_actor = f"Whole Party ({party_summary})" if speaker == PARTY_LABEL else speaker
    story_box.insert("end", f"{prompt_actor}: {action}\n\n")
    messages.append({"role": "user", "content": f"{prompt_actor}: {action}"})
    threading.Thread(target=generate_turn, daemon=True).start()


# Right-side controls in the bottom input bar
image_checkbox = ctk.CTkCheckBox(
    input_frame,
    text="Pictures",
    variable=generate_images_var,
    command=toggle_images_ui,
    width=90,
)
image_checkbox.pack(side="right", padx=(0, 8))

send_btn = ctk.CTkButton(input_frame, text="Act", command=send_action, width=100)
send_btn.pack(side="right")
user_entry.bind("<Return>", send_action)

# Generate the opening scene as soon as the window starts
threading.Thread(target=generate_turn, daemon=True).start()
app.mainloop()
