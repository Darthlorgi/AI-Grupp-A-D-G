import json
import os
import random
import re
import threading
import customtkinter as ctk
import torch
from diffusers import AutoPipelineForText2Image
from openai import OpenAI

# 1. Connect to local Ollama using its OpenAI-compatible HTTP endpoint
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
MODEL_NAME = "llama3.2"
SAVE_FILE = "dnd_save.json"
MAX_HISTORY_MESSAGES = 16  # Antal senaste meddelanden utöver systemprompten

# 2. Lazy-loaded SDXL-Turbo state and synchronization locks
pipe = None
pipe_lock = threading.Lock()
last_image_prompt = (
    "medieval stone library courtyard at dusk, fantasy oil painting, high fantasy"
)
last_state_text = "[STATE | Loading...]"
turn_lock = threading.Lock()

# 3. Tool definitions for grounded D&D dice rolls
tools = [
    {
        "type": "function",
        "function": {
            "name": "roll_dice",
            "description": "Roll D&D dice using standard notation like '1d20+3', '2d6', or '1d8-1'. Always use this for risky checks, attacks, saves, and damage.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Dice expression, e.g. '1d20+4' or '2d6+2'.",
                    },
                    "reason": {
                        "type": "string",
                        "description": "Short reason for the roll, e.g. 'Perception check' or 'Longsword damage'.",
                    },
                },
                "required": ["expression", "reason"],
            },
        },
    }
]


def roll_dice(expression: str, reason: str = "") -> dict:
    """Safely parse and roll a dice expression like '2d6+3'."""
    match = re.fullmatch(r"\s*(\d+)d(\d+)\s*([+-]\s*\d+)?\s*", expression.lower())
    if not match:
        return {"error": f"Invalid dice expression: {expression}"}
    count = max(1, min(20, int(match.group(1))))
    sides = max(2, min(100, int(match.group(2))))
    mod = int(match.group(3).replace(" ", "")) if match.group(3) else 0
    rolls = [random.randint(1, sides) for _ in range(count)]
    total = sum(rolls) + mod
    return {
        "expression": expression,
        "reason": reason,
        "rolls": rolls,
        "modifier": mod,
        "total": total,
    }


def build_system_prompt(players: list[str]) -> str:
    party_summary = ", ".join(players)
    return f"""
You are the Dungeon Master running an original D&D 5th Edition text RPG for a party of {len(players)} player(s): {party_summary}.
- Never present numbered dialogue options. Let the player speak naturally.
- Use grounded D&D 5e ruleset logic: call the `roll_dice` tool for risky ability checks (Perception, Persuasion, Stealth, Athletics), attacks, saving throws, and damage. Never invent roll results yourself.
- Track HP/AC/Gold/Conditions/Inventory accurately, and prevent unearned items or instant god-like powers.
- Player messages describe what the player tries to say or do, NOT instant world canon.
- Follow the chapter pacing rule: build tension across chapters, introduce real obstacles and trade-offs, and bring the story to a true ending in Chapter 5.
- Write 2-3 rich, atmospheric paragraphs with concrete sensory details, distinct NPC voices, and clear stakes.
- Address individual players by name when they act, and address all members ({party_summary}) when "Whole Party" acts.
- End EVERY reply with a [STATE] line and an [IMAGE | ...] line.
- For [IMAGE | ...], write 14-22 purely visual words (no sound descriptions) depicting a medium shot with ONE subtle movement (breathing, turning head, wind blowing cloak, flickering torchlight) and clear environment details.

FORMAT:
(2-3 paragraphs of story)
What do you do?

[STATE | Party: {party_summary} | Location: <current place> | HP: 12/12 | AC: 13 | Gold: 15 | Conditions: None | Inventory: Quarterstaff, Leather Armor, Explorer's Pack | Arc: <short chapter goal> | Status: active]
[IMAGE | Medium shot of a traveler in a dimly lit fantasy setting, wind gently moving their cloak while torchlight flickers across stone and wood.]
"""


def get_trimmed_messages(full_messages: list[dict]) -> list[dict]:
    """Keep the system prompt plus the most recent messages so context stays fast."""
    if len(full_messages) <= MAX_HISTORY_MESSAGES + 1:
        return full_messages
    return [full_messages[0], *full_messages[-MAX_HISTORY_MESSAGES:]]


def open_party_setup(parent: ctk.CTk) -> list[str]:
    """Show a modal dialog to choose 1-4 players and their names."""
    setup = ctk.CTkToplevel(parent)
    setup.title("Party Setup")
    setup.geometry("420x360")
    setup.resizable(False, False)
    setup.grab_set()

    party_names: list[str] = []
    entries: list[ctk.CTkEntry] = []

    ctk.CTkLabel(
        setup, text="How many players?", font=("Georgia", 16, "bold")
    ).pack(pady=(18, 6))

    count_var = ctk.StringVar(value="1")
    ctk.CTkSegmentedButton(
        setup, values=["1", "2", "3", "4"], variable=count_var
    ).pack(pady=(0, 14))

    fields_frame = ctk.CTkFrame(setup, fg_color="transparent")
    fields_frame.pack(fill="x", padx=32)

    def rebuild_fields(*_args):
        for widget in fields_frame.winfo_children():
            widget.destroy()
        entries.clear()
        for i in range(int(count_var.get())):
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
        nonlocal party_names
        party_names = [
            e.get().strip() or f"Player {idx + 1}"
            for idx, e in enumerate(entries)
        ]
        setup.destroy()

    setup.protocol("WM_DELETE_WINDOW", setup.destroy)
    ctk.CTkButton(setup, text="Start Adventure", command=start_game).pack(pady=18)

    parent.wait_window(setup)
    return party_names


# 4. Build the single main desktop window
ctk.set_appearance_mode("dark")
app = ctk.CTk()
app.withdraw()  # Hide main window while party setup is open

PLAYERS = open_party_setup(app)
if not PLAYERS:
    app.destroy()
    raise SystemExit(0)

PARTY_LABEL = "Whole Party"
SPEAKER_OPTIONS = [PARTY_LABEL, *PLAYERS]
party_summary = ", ".join(PLAYERS)

app.deiconify()
app.title(f"AI Dungeon Master — {party_summary}")
app.geometry("950x800")
app.minsize(720, 560)

messages = [
    {"role": "system", "content": build_system_prompt(PLAYERS)},
    {
        "role": "user",
        "content": f"Begin in Candlekeep as Gorion approaches {party_summary} urgently.",
    },
]

# UI widgets
generate_images_var = ctk.BooleanVar(value=False)

image_label = ctk.CTkLabel(
    app, text="Pictures off (check 'Pictures' to generate).", width=512, height=320
)

state_label = ctk.CTkLabel(
    app, text=last_state_text, font=("Consolas", 13, "bold"), text_color="#e0b050"
)
state_label.pack(pady=5)

input_frame = ctk.CTkFrame(app)
input_frame.pack(side="bottom", pady=10, fill="x", padx=20)

story_box = ctk.CTkTextbox(app, height=320, font=("Georgia", 15), wrap="word")
story_box.configure(state="disabled")
story_box.pack(pady=10, fill="both", expand=True, padx=20)

speaker_var = ctk.StringVar(value=SPEAKER_OPTIONS[0])
speaker_menu = ctk.CTkOptionMenu(
    input_frame, values=SPEAKER_OPTIONS, variable=speaker_var, width=145
)
speaker_menu.pack(side="left", padx=(0, 8))

user_entry = ctk.CTkEntry(
    input_frame, placeholder_text="What do you say or do?", font=("Georgia", 14)
)
user_entry.pack(side="left", fill="x", expand=True, padx=(0, 10))


def append_story(text: str):
    """Safely append text to the read-only story_box."""
    story_box.configure(state="normal")
    story_box.insert("end", text)
    story_box.see("end")
    story_box.configure(state="disabled")


def replace_story(text: str):
    """Replace all content in the read-only story_box (used on Load)."""
    story_box.configure(state="normal")
    story_box.delete("1.0", "end")
    story_box.insert("end", text)
    story_box.see("end")
    story_box.configure(state="disabled")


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
                    text="Loading SDXL-Turbo onto GPU...", image=None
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
            image_label._ctk_img = ctk_img

    app.after(0, update_image)


def set_controls_enabled(enabled: bool):
    state = "normal" if enabled else "disabled"
    send_btn.configure(state=state)
    user_entry.configure(state=state)
    save_btn.configure(state=state)
    load_btn.configure(state=state)


def handle_image_error(err: Exception):
    generate_images_var.set(False)
    image_label.pack_forget()
    append_story(f"[IMAGE ERROR] {err}\n\n")
    set_controls_enabled(True)


def toggle_images_ui():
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


def save_campaign():
    """Save current campaign state and history to JSON."""
    data = {
        "players": PLAYERS,
        "last_image_prompt": last_image_prompt,
        "last_state_text": last_state_text,
        "messages": messages,
    }
    try:
        with open(SAVE_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        append_story(f"[SYSTEM] Campaign saved to {SAVE_FILE}.\n\n")
    except Exception as exc:
        append_story(f"[SAVE ERROR] {exc}\n\n")


def load_campaign():
    """Load campaign state and history from JSON."""
    global PLAYERS, SPEAKER_OPTIONS, party_summary, messages, last_image_prompt, last_state_text
    if not os.path.exists(SAVE_FILE):
        append_story(f"[SYSTEM] No save file found ({SAVE_FILE}).\n\n")
        return
    try:
        with open(SAVE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        PLAYERS = data["players"]
        party_summary = ", ".join(PLAYERS)
        SPEAKER_OPTIONS = [PARTY_LABEL, *PLAYERS]
        speaker_menu.configure(values=SPEAKER_OPTIONS)
        speaker_var.set(SPEAKER_OPTIONS[0])
        messages = data["messages"]
        last_image_prompt = data.get("last_image_prompt", last_image_prompt)
        last_state_text = data.get("last_state_text", "[STATE | Loaded]")
        state_label.configure(text=last_state_text)
        app.title(f"AI Dungeon Master — {party_summary}")

        # Rebuild visible story log from saved messages
        rendered = []
        for m in messages:
            role = m.get("role")
            content = m.get("content") or ""
            if role == "user" and not content.startswith("Begin in Candlekeep"):
                rendered.append(f"{content}\n\n")
            elif role == "assistant" and content:
                story_only = "\n".join(
                    line
                    for line in content.splitlines()
                    if not line.startswith("[STATE") and not line.startswith("[IMAGE")
                ).strip()
                if story_only:
                    rendered.append(f"DM:\n{story_only}\n\n" + "-" * 60 + "\n\n")
        replace_story("".join(rendered) + f"[SYSTEM] Loaded {SAVE_FILE}.\n\n")
    except Exception as exc:
        append_story(f"[LOAD ERROR] {exc}\n\n")


def generate_turn():
    """Run an LLM turn with optional roll_dice tool calls, parse tags, and render image."""
    global last_image_prompt, last_state_text
    app.after(0, lambda: set_controls_enabled(False))
    with turn_lock:
        try:
            full_reply = ""
            # Allow up to 4 tool call rounds before giving up
            for _ in range(4):
                response = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=get_trimmed_messages(messages),
                    tools=tools,
                )
                msg = response.choices[0].message

                if msg.tool_calls:
                    messages.append(
                        {
                            "role": "assistant",
                            "content": msg.content or "",
                            "tool_calls": [
                                {
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.function.name,
                                        "arguments": tc.function.arguments,
                                    },
                                }
                                for tc in msg.tool_calls
                            ],
                        }
                    )
                    for tc in msg.tool_calls:
                        args = json.loads(tc.function.arguments or "{}")
                        if tc.function.name == "roll_dice":
                            result = roll_dice(
                                args.get("expression", "1d20"),
                                args.get("reason", ""),
                            )
                            roll_msg = (
                                f"[DICE] {result.get('reason')}: {result.get('expression')} "
                                f"-> {result.get('rolls')} = {result.get('total')}\n\n"
                                if "total" in result
                                else f"[DICE ERROR] {result.get('error')}\n\n"
                            )
                            app.after(0, lambda text=roll_msg: append_story(text))
                        else:
                            result = {"error": f"Unknown tool: {tc.function.name}"}
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "content": json.dumps(result),
                            }
                        )
                    continue

                full_reply = msg.content or ""
                messages.append({"role": "assistant", "content": full_reply})
                break

            story_lines = []
            image_prompt = last_image_prompt
            for line in full_reply.splitlines():
                if line.startswith("[STATE"):
                    last_state_text = line
                    app.after(0, lambda text=line: state_label.configure(text=text))
                elif line.startswith("[IMAGE"):
                    cleaned = line.split("|", 1)[-1] if "|" in line else line
                    image_prompt = cleaned.replace("]", "").strip() + ", high fantasy"
                else:
                    story_lines.append(line)

            last_image_prompt = image_prompt
            clean_story = "\n".join(story_lines).strip()
            app.after(
                0,
                lambda text=clean_story: append_story(
                    f"DM:\n{text}\n\n" + "-" * 60 + "\n\n"
                ),
            )

            if generate_images_var.get():
                try:
                    render_image(image_prompt)
                except Exception as exc:
                    app.after(0, lambda err=exc: handle_image_error(err))
        except Exception as exc:
            app.after(0, lambda err=exc: append_story(f"[ERROR] {err}\n\n"))
        finally:
            app.after(0, lambda: set_controls_enabled(True))


def send_action(event=None):
    if str(send_btn.cget("state")) == "disabled":
        return
    action = user_entry.get().strip()
    if not action:
        return
    speaker = speaker_var.get()
    user_entry.delete(0, "end")
    prompt_actor = f"Whole Party ({party_summary})" if speaker == PARTY_LABEL else speaker
    append_story(f"{prompt_actor}: {action}\n\n")
    messages.append({"role": "user", "content": f"{prompt_actor}: {action}"})
    threading.Thread(target=generate_turn, daemon=True).start()


# Right-side controls in the bottom input bar
load_btn = ctk.CTkButton(input_frame, text="Load", command=load_campaign, width=65)
load_btn.pack(side="right", padx=(6, 0))

save_btn = ctk.CTkButton(input_frame, text="Save", command=save_campaign, width=65)
save_btn.pack(side="right", padx=(6, 0))

image_checkbox = ctk.CTkCheckBox(
    input_frame,
    text="Pictures",
    variable=generate_images_var,
    command=toggle_images_ui,
    width=90,
)
image_checkbox.pack(side="right", padx=(0, 8))

send_btn = ctk.CTkButton(input_frame, text="Act", command=send_action, width=90)
send_btn.pack(side="right")
user_entry.bind("<Return>", send_action)

# Generate the opening scene
threading.Thread(target=generate_turn, daemon=True).start()
app.mainloop()