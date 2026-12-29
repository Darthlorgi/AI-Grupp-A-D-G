import copy
from datetime import datetime
import json
import os
import re
import threading
import tkinter as tk
import customtkinter as ctk
from PIL import Image, ImageTk
import torch
from diffusers import (
    AutoencoderKL,
    DPMSolverMultistepScheduler,
    StableDiffusionPipeline,
)
from openai import OpenAI

# 1. Anslutning till lokal Ollama (OpenAI-kompatibelt API) och konfiguration
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
MODEL_NAME = os.getenv("OLLAMA_MODEL", "llama3.2")
UNLOAD_LLM_AFTER_TURN = os.getenv("UNLOAD_LLM_AFTER_TURN", "auto").lower()

client = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")
MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "12"))
MAX_CHAPTERS = 5

# Visningsstorlek i GUI:t vs. intern genereringsupplösning (lägre för snabbare körning/VRAM)
IMG_WIDTH = 560
IMG_HEIGHT = 360

GEN_WIDTH = int(os.getenv("GEN_WIDTH", "320"))
GEN_HEIGHT = int(os.getenv("GEN_HEIGHT", "256"))
GUIDANCE_SCALE = float(os.getenv("GUIDANCE_SCALE", "6.5"))
NUM_INFERENCE_STEPS = int(os.getenv("NUM_INFERENCE_STEPS", "10"))

# SD 1.5-modell, separat VAE och prompt-ankare för konsekvent bildstil
SD15_MODEL_ID = "SG161222/Realistic_Vision_V5.1_noVAE"
VAE_MODEL_ID = "stabilityai/sd-vae-ft-mse"

STYLE_ANCHOR = (
    "Classic fantasy RPG sourcebook illustration, traditional oil painting, "
    "rich brushwork, textured canvas, muted earth tones, warm torchlight, "
    "dramatic lighting: "
)

NEGATIVE_PROMPT = (
    "nude, nudity, naked, topless, shirtless, "
    "deformed face, extra limbs, mutated hands, bad anatomy, "
    "extra fingers, fused fingers, missing fingers, "
    "watermark, text, logo"
)


def detect_compute_config() -> tuple[str, torch.dtype, float | None, bool]:
    """Välj hårdvara (CUDA/MPS/CPU), dtype, VRAM och låg-VRAM-läge."""
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024**3)
        # TF32 kräver Ampere (SM 8.0) eller nyare; undviks t.ex. på äldre kort som GTX 1060
        if props.major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
        low_vram = vram_gb <= 6.5
        return "cuda", torch.float16, vram_gb, low_vram

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps", torch.float32, None, True

    return "cpu", torch.float32, None, True


DEVICE, TORCH_DTYPE, CUDA_VRAM_GB, LOW_VRAM_MODE = detect_compute_config()
pipe = None
pipe_lock = threading.Lock()   # Skyddar lazy-initiering av Stable Diffusion
state_lock = threading.Lock()  # Skyddar world_state, messages, snapshots och state_history


def should_unload_llm_now(visuals_enabled: bool) -> bool:
    """Avgör om Ollama ska beordras att släppa LLM-vikter (keep_alive: 0) efter rundan."""
    if UNLOAD_LLM_AFTER_TURN in ("1", "true", "yes"):
        return True
    if UNLOAD_LLM_AFTER_TURN in ("0", "false", "no"):
        return False
    # I auto-läge frigörs VRAM för bildsteget endast på låg-VRAM-GPU:er
    return bool(visuals_enabled and LOW_VRAM_MODE)


def frame_player_action_for_dm(raw_action: str) -> str:
    """Frame any player input as an attempted D&D action without inventing extra intent."""
    cleaned = re.sub(r"\s+", " ", (raw_action or "")).strip()
    if not cleaned:
        return cleaned
    return (
        f"[Player attempted action]: {cleaned}\n"
        f"Resolve this naturally within the D&D 5e scene, including any appropriate "
        f"ability check, NPC reaction, or consequence."
    )


def extract_visual_subject_from_dm(story_text: str, max_words: int = 12) -> str:
    """Derive a concise visual focus from the latest DM reply without altering story text."""
    text = re.sub(r"\s+", " ", (story_text or "")).strip()
    if not text:
        return "fantasy scene, torchlit stone and wood"

    first_part = re.split(r"(?<=[.!?])\s+", text)[0]
    words = re.findall(r"[A-Za-z0-9'-]+", first_part)
    if not words:
        words = re.findall(r"[A-Za-z0-9'-]+", text)
    return " ".join(words[:max_words])


def get_sd_pipeline(status_callback=None) -> StableDiffusionPipeline:
    """Ladda och cacha SD 1.5 + VAE först när bildgenerering faktiskt behövs."""
    global pipe
    with pipe_lock:
        if pipe is not None:
            return pipe

        if status_callback:
            msg = (
                f"Loading image model ({DEVICE.upper()} low-VRAM mode)..."
                if LOW_VRAM_MODE
                else f"Loading image model ({DEVICE.upper()})..."
            )
            status_callback(msg)

        # VAE-slicing och tiling minskar minnestoppar vid avkodning av bilder
        vae = AutoencoderKL.from_pretrained(VAE_MODEL_ID, dtype=TORCH_DTYPE)
        if hasattr(vae, "enable_slicing"):
            vae.enable_slicing()
        if LOW_VRAM_MODE and hasattr(vae, "enable_tiling"):
            vae.enable_tiling()

        loaded_pipe = StableDiffusionPipeline.from_pretrained(
            SD15_MODEL_ID,
            vae=vae,
            dtype=TORCH_DTYPE,
            safety_checker=None,
            requires_safety_checker=False,
        )
        loaded_pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            loaded_pipe.scheduler.config,
            use_karras_sigmas=True,
            algorithm_type="dpmsolver++",
        )

        if hasattr(loaded_pipe, "enable_attention_slicing"):
            loaded_pipe.enable_attention_slicing()

        # Placera pipen efter hårdvara; sekventiell CPU-offload sparar VRAM på små CUDA-kort
        if DEVICE == "cuda":
            if LOW_VRAM_MODE and hasattr(loaded_pipe, "enable_sequential_cpu_offload"):
                loaded_pipe.enable_sequential_cpu_offload()
            else:
                loaded_pipe = loaded_pipe.to("cuda")
        elif DEVICE == "mps":
            loaded_pipe = loaded_pipe.to("mps")
        else:
            loaded_pipe = loaded_pipe.to("cpu")

        pipe = loaded_pipe
        return pipe


# 2. Världstillstånd (D&D 5e), kapitelklocka, historiklogg och Undo-snapshots
world_state = {
    "location": "Uncharted Start",
    "hp": "12/12",
    "ac": 13,
    "gold": 15,
    "inventory": ["Quarterstaff", "Leather Armor", "Explorer's Pack"],
    "conditions": [],
    "chapter": 1,
    "max_chapters": MAX_CHAPTERS,
    "arc": "Opening Hook",
    "clock": 0,
    "clock_max": 4,
    "status": "active",  # "active" | "completed"
    "last_beat": "New D&D 5e adventure beginning in a dynamic location.",
}
state_history = []  # Ringbuffert (max 100 poster) för felsökning/spårning
snapshots = []      # Ringbuffert (max 12 poster) för Undo-återställning


def format_state_line(st: dict) -> str:
    """Formatera world_state till en kompakt statusrad för GUI:t."""
    inv = ", ".join(st.get("inventory") or []) or "None"
    cond = ", ".join(st.get("conditions") or []) or "None"
    ch = st.get("chapter", 1)
    max_ch = st.get("max_chapters", MAX_CHAPTERS)
    ch_label = f"Ch {ch}/{max_ch}" + (" [FINAL]" if ch >= max_ch else "")
    return (
        f"[STATE | {ch_label} | Location: {st.get('location', 'Unknown')} | "
        f"HP: {st.get('hp', '12/12')} | AC: {st.get('ac', 13)} | Gold: {st.get('gold', 0)} | "
        f"Conditions: {cond} | Inventory: {inv} | Arc: {st.get('arc', 'Active')} "
        f"({st.get('clock', 0)}/{st.get('clock_max', 4)}) | Status: {st.get('status', 'active')}]"
    )


def record_snapshot(reason: str) -> None:
    """Spara djupa kopior av tillstånd och chatthistorik före en spelarhandling."""
    with state_lock:
        snapshots.append(
            {
                "reason": reason,
                "state": copy.deepcopy(world_state),
                "messages": copy.deepcopy(messages),
            }
        )
        if len(snapshots) > 12:
            snapshots.pop(0)


def append_state_log(event: str) -> None:
    """Lägg till en tidsstämplad händelse i state_history."""
    with state_lock:
        state_history.append(
            {
                "ts": datetime.now().strftime("%H:%M:%S"),
                "event": event,
                "state": copy.deepcopy(world_state),
            }
        )
        if len(state_history) > 100:
            state_history.pop(0)


def build_state_context() -> str:
    """Bygg systemkontext med ground-truth state och kapitelberoende PACING_RULE."""
    with state_lock:
        ch = world_state["chapter"]
        max_ch = world_state["max_chapters"]
        at_clock_end = world_state["clock"] >= world_state["clock_max"]
        status = world_state["status"]
        state_copy = copy.deepcopy(world_state)

    if status == "completed":
        pacing_hint = (
            "The campaign is COMPLETED. Write a brief epilogue only if the player asks."
        )
    elif ch >= max_ch and at_clock_end:
        pacing_hint = (
            "FINAL CHAPTER CLIMAX REACHED: Resolve the main threat/mystery decisively, "
            "deliver a satisfying ending, and include Status: completed."
        )
    elif ch >= max_ch:
        pacing_hint = (
            f"FINAL CHAPTER ({ch}/{max_ch}): Escalate toward the climax and guide "
            "events toward a definitive ending before the clock finishes."
        )
    elif at_clock_end:
        pacing_hint = (
            f"Chapter {ch} clock is full: wrap up this chapter cleanly and introduce "
            f"a fresh Arc title for Chapter {ch + 1} of {max_ch}."
        )
    else:
        pacing_hint = (
            f"Chapter {ch} of {max_ch}: fail forward and advance the story toward the "
            "end of the current chapter."
        )

    return (
        "CURRENT_WORLD_STATE (ground truth; obey unless an explicit in-story event changes it):\n"
        + json.dumps(state_copy, indent=2)
        + f"\nPACING_RULE: {pacing_hint}"
    )


system_prompt = """
You are the Dungeon Master running an original D&D 5th Edition text RPG.
- Never present numbered dialogue options. Let the player speak naturally.
- Use grounded D&D 5e ruleset logic: narrate ability checks (e.g., Perception, Persuasion, Stealth, Athletics) naturally when an action is risky, track HP/AC/Gold/Conditions/Inventory accurately, and prevent unearned items or instant god-like powers.
- Player messages describe what the player tries to say or do, NOT instant world canon.
- Follow the chapter pacing rule: build tension across chapters, introduce real obstacles and trade-offs (not just free guided tours), and bring the story to a true ending in Chapter 5.
- Write 2-3 rich, atmospheric paragraphs with concrete sensory details, distinct NPC voices, and clear stakes.
- End EVERY reply with a [STATE] line and an [ACTION | ...] line.
- For [ACTION | ...], write 14-22 purely visual words (no sound descriptions) depicting a medium shot with ONE subtle movement (breathing, turning head, wind blowing cloak, flickering torchlight) and clear environment details.

FORMAT:
(2-3 paragraphs of story)
What do you do?

[STATE | Location: <current place> | HP: 12/12 | AC: 13 | Gold: 15 | Conditions: None | Inventory: Quarterstaff, Leather Armor, Explorer's Pack | Arc: <short chapter goal> | Status: active]
[ACTION | Medium shot of a traveler in a dimly lit fantasy setting, wind gently moving their cloak while torchlight flickers across stone and wood.]
"""

# Initial meddelandelista; CURRENT_WORLD_STATE injiceras på index 1 via sync_state_context()
messages = [
    {"role": "system", "content": system_prompt},
    {
        "role": "user",
        "content": (
            "Begin a brand-new D&D 5th Edition adventure in a vivid, interesting location "
            "of your choice (no fixed starting town) and introduce an immediate hook."
        ),
    },
]
append_state_log("Initial state")

# 3. CustomTkinter-GUI och widget-hierarki
ctk.set_appearance_mode("dark")
app = ctk.CTk()
vram_label = f"{CUDA_VRAM_GB:.1f}GB" if CUDA_VRAM_GB is not None else DEVICE.upper()
app.title(f"D&D 5e AI Dungeon Master ({DEVICE.upper()} · {vram_label})")
app.geometry("900x700")
app.minsize(700, 560)

visual_enabled_var = tk.BooleanVar(value=False)

# Fast bildbehållare så att textstatus och bilder inte ändrar fönsterlayouten
image_container = ctk.CTkFrame(app, width=IMG_WIDTH, height=IMG_HEIGHT)
image_container.pack(pady=(8, 4))
image_container.pack_propagate(False)

image_label = tk.Label(
    image_container,
    text="Visuals off (check 'Visuals' below to generate scene pictures).",
    bg="#2b2b2b",
    fg="#e5e5e5",
    font=("Segoe UI", 11),
)
image_label.pack(fill="both", expand=True)

state_label = ctk.CTkLabel(
    app,
    text=format_state_line(world_state),
    font=("Consolas", 11, "bold"),
    text_color="#e0b050",
    wraplength=840,
)
state_label.pack(pady=(2, 4))

# Packa inmatningsraden nederst först så att knappar alltid syns vid små fönster
input_frame = ctk.CTkFrame(app)
input_frame.pack(side="bottom", pady=10, fill="x", padx=25)

story_box = ctk.CTkTextbox(app, width=850, height=150, font=("Georgia", 14), wrap="word")
story_box.pack(pady=(4, 4), fill="both", expand=True, padx=25)

user_entry = ctk.CTkEntry(
    input_frame, placeholder_text="What do you say or do?", font=("Georgia", 14)
)
user_entry.pack(side="left", fill="x", expand=True, padx=(0, 10))

current_photo = None  # Håller referens till PhotoImage så GC inte rensar bilden
is_busy = False       # Enkel upptagen-flagga för att blockera parallella rundor


def preload_sd_in_background() -> None:
    """Förladda bildpipen i en bakgrundstråd och uppdatera GUI-status säkert."""
    try:
        def update_status(msg: str) -> None:
            if not is_busy and visual_enabled_var.get() and app.winfo_exists():
                app.after(0, lambda m=msg: image_label.configure(image="", text=m))

        get_sd_pipeline(status_callback=update_status)

        if not is_busy and visual_enabled_var.get() and app.winfo_exists():
            hint = (
                "Visuals ready (CPU image generation can be slow)."
                if DEVICE == "cpu"
                else "Visuals ready (send an action to generate a scene picture)."
            )
            app.after(0, lambda h=hint: image_label.configure(image="", text=h))
    except Exception as exc:
        err_text = str(exc)
        if app.winfo_exists():
            app.after(
                0,
                lambda e=err_text: image_label.configure(
                    image="", text=f"Image model load error: {e}"
                ),
            )


def on_visual_toggle() -> None:
    """Hantera av/på-växling för bildgenerering."""
    if is_busy:
        return
    if visual_enabled_var.get():
        if pipe is None:
            image_label.configure(image="", text="Loading image model...")
            threading.Thread(target=preload_sd_in_background, daemon=True).start()
        else:
            image_label.configure(
                image="",
                text="Visuals on (send an action to generate a scene picture).",
            )
    else:
        image_label.configure(
            image="",
            text="Visuals off (check 'Visuals' below to generate scene pictures).",
        )
        image_label.image = None


def trim_messages() -> None:
    """Korta historiken men behåll systemprompt, state-kontext och senaste rundor."""
    max_total = MAX_HISTORY_MESSAGES + 1
    if len(messages) > max_total:
        head = messages[:2]
        recent = messages[-(max_total - 2) :]
        messages[:] = [*head, *recent]


def sync_state_context() -> None:
    """Synka CURRENT_WORLD_STATE på index 1 i messages innan LLM-anrop."""
    state_msg = {"role": "system", "content": build_state_context()}
    with state_lock:
        if len(messages) >= 2 and messages[1].get("content", "").startswith(
            "CURRENT_WORLD_STATE"
        ):
            messages[1] = state_msg
        else:
            messages.insert(1, state_msg)


def parse_and_update_state(state_line: str, beat_summary: str, is_opening: bool) -> str:
    """Tolka [STATE | ...] från LLM och uppdatera kapitel/klocka deterministiskt."""
    with state_lock:
        st = world_state
        parsed_arc = None
        parsed_status = None

        if state_line:
            body = state_line.strip()
            if body.startswith("[STATE"):
                body = body[6:].lstrip(" |:").rstrip("]").strip()

            for part in body.split("|"):
                if ":" not in part:
                    continue
                key, val = part.split(":", 1)
                k = key.strip().lower()
                v = val.strip()
                if not v:
                    continue

                if k == "location":
                    st["location"] = v
                elif k == "hp":
                    st["hp"] = v
                elif k == "ac":
                    m = re.search(r"\d+", v)
                    if m:
                        st["ac"] = int(m.group(0))
                elif k == "gold":
                    m = re.search(r"-?\d+", v)
                    if m:
                        st["gold"] = max(0, int(m.group(0)))
                elif k == "conditions":
                    if v.lower() == "none":
                        st["conditions"] = []
                    else:
                        st["conditions"] = [x.strip() for x in v.split(",") if x.strip()][:6]
                elif k == "inventory":
                    if v.lower() == "none":
                        st["inventory"] = []
                    else:
                        items = [x.strip() for x in v.split(",") if x.strip()]
                        if items:
                            st["inventory"] = items[:12]
                elif k == "arc":
                    arc_clean = re.sub(r"\s*\(\d+/\d+\)\s*$", "", v).strip()
                    if arc_clean:
                        parsed_arc = arc_clean
                elif k == "status":
                    parsed_status = v.lower()

        # Öka klockan efter varje spelarrunda (inte vid själva öppningsscenen)
        if not is_opening and st["status"] == "active":
            st["clock"] += 1

        if parsed_arc:
            st["arc"] = parsed_arc

        # Kapitelväxling eller kampanjavslut när klockan fyllts
        if st["status"] == "active" and st["clock"] >= st["clock_max"]:
            if st["chapter"] >= st["max_chapters"]:
                st["clock"] = st["clock_max"]
                st["status"] = "completed"
                st["last_beat"] = f"Campaign completed: {beat_summary[:100]}"
            else:
                st["chapter"] += 1
                st["clock"] = 0
                if not parsed_arc or parsed_arc == "Opening Hook":
                    st["arc"] = f"Chapter {st['chapter']}"
                st["last_beat"] = (
                    f"Advanced to Chapter {st['chapter']}/{st['max_chapters']}: {beat_summary[:80]}"
                )
        else:
            if parsed_status == "completed" and st["chapter"] >= st["max_chapters"]:
                st["status"] = "completed"
            st["last_beat"] = beat_summary[:120]

        log_event = st["last_beat"]
        formatted = format_state_line(st)

    append_state_log(log_event)
    return formatted


def set_controls_enabled(enabled: bool) -> None:
    """Aktivera eller lås inmatning och knappar; Undo kräver sparad snapshot."""
    state_str = "normal" if enabled else "disabled"
    user_entry.configure(state=state_str)
    send_btn.configure(state=state_str)
    visual_checkbox.configure(state=state_str)
    with state_lock:
        has_snapshots = bool(snapshots)
    undo_btn.configure(state="normal" if (enabled and has_snapshots) else "disabled")


def generate_turn(is_opening: bool = False):
    """Kör en full runda: LLM-svar, state-parsing och (valfritt) bildgenerering."""
    try:
        sync_state_context()
        with state_lock:
            trim_messages()
            req_messages = copy.deepcopy(messages)

        should_draw = bool(visual_enabled_var.get())
        extra_body = {"keep_alive": 0} if should_unload_llm_now(should_draw) else None

        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=req_messages,
            temperature=0.75,
            frequency_penalty=0.4,
            presence_penalty=0.3,
            extra_body=extra_body,
        )
        full_reply = response.choices[0].message.content or ""
        with state_lock:
            messages.append({"role": "assistant", "content": full_reply})

        # Separera berättelsetext från kontrollraderna [STATE ...] och [ACTION ...]
        story_lines = []
        raw_state_line = ""

        for line in full_reply.splitlines():
            stripped = line.strip()
            if stripped.startswith("[STATE"):
                raw_state_line = stripped
            elif stripped.startswith("[ACTION") or stripped.startswith("[IMAGE"):
                # Ignored for visual generation; derived directly from latest clean_story below
                continue
            else:
                story_lines.append(line)

        clean_story = "\n".join(story_lines).strip()
        first_sentence = clean_story.split(".")[0].strip() if clean_story else "Turn updated."
        formatted_state = parse_and_update_state(raw_state_line, first_sentence, is_opening)

        with state_lock:
            is_completed = world_state["status"] == "completed"

        def apply_text_and_state():
            state_label.configure(text=formatted_state)
            story_box.insert("end", f"DM:\n{clean_story}\n\n" + "-" * 60 + "\n\n")
            if is_completed:
                story_box.insert("end", "[CAMPAIGN COMPLETE — Use Undo to replay the finale]\n\n")
            story_box.see("end")
            # Om inga bilder ska ritas är rundan klar här
            if not should_draw:
                global is_busy
                is_busy = False
                set_controls_enabled(True)
                user_entry.focus()

        app.after(0, apply_text_and_state)

        if should_draw:
            def update_img_status(msg: str) -> None:
                app.after(0, lambda m=msg: image_label.configure(image="", text=m))

            sd_pipe = get_sd_pipeline(status_callback=update_img_status)
            update_img_status("Generating picture...")

            raw_action = extract_visual_subject_from_dm(clean_story, max_words=12)
            image_prompt = f"{STYLE_ANCHOR}{raw_action}"
            print(f"\n[SD 1.5 PROMPT ({DEVICE})]: {image_prompt}\n")

            with torch.inference_mode():
                pil_image = sd_pipe(
                    prompt=image_prompt,
                    negative_prompt=NEGATIVE_PROMPT,
                    width=GEN_WIDTH,
                    height=GEN_HEIGHT,
                    num_inference_steps=NUM_INFERENCE_STEPS,
                    guidance_scale=GUIDANCE_SCALE,
                ).images[0]

            if DEVICE == "cuda":
                torch.cuda.empty_cache()

            resized = pil_image.resize((IMG_WIDTH, IMG_HEIGHT), Image.Resampling.LANCZOS)

            def apply_image():
                global current_photo, is_busy
                if app.winfo_exists():
                    current_photo = ImageTk.PhotoImage(resized)
                    image_label.configure(image=current_photo, text="")
                    image_label.image = current_photo
                is_busy = False
                set_controls_enabled(True)
                user_entry.focus()

            app.after(0, apply_image)

    except Exception as exc:
        err_text = str(exc)

        def apply_err():
            global is_busy
            is_busy = False
            story_box.insert("end", f"[Turn error: {err_text}]\n\n")
            story_box.see("end")
            set_controls_enabled(True)
            user_entry.focus()

        app.after(0, apply_err)


def undo_last_turn():
    """Återställ world_state och messages till senaste sparade snapshot."""
    global world_state, messages, is_busy
    if is_busy:
        return
    with state_lock:
        if not snapshots:
            return
        snap = snapshots.pop()
        world_state = snap["state"]
        messages[:] = snap["messages"]
        reason = snap["reason"]
        state_text = format_state_line(world_state)

    append_state_log(f"Rolled back ({reason})")
    state_label.configure(text=state_text)
    story_box.insert(
        "end",
        f"[Rolled back state to before: {reason}]\n\n" + "-" * 60 + "\n\n",
    )
    story_box.see("end")
    set_controls_enabled(True)


def send_action(event=None):
    """Skicka spelarens handling, ta snapshot och starta bakgrundsrunda."""
    global is_busy
    if is_busy:
        return
    action = user_entry.get().strip()
    if not action:
        return

    is_busy = True
    record_snapshot(action[:60])

    user_entry.delete(0, "end")
    story_box.insert("end", f"YOU: {action}\n\n")
    story_box.see("end")
    set_controls_enabled(False)
    if visual_enabled_var.get():
        image_label.configure(image="", text="Generating picture...")
        image_label.image = None
    framed_action = frame_player_action_for_dm(action)
    with state_lock:
        messages.append({"role": "user", "content": framed_action})
    threading.Thread(target=generate_turn, daemon=True).start()


# Kontrollknappar i bottenraden
visual_checkbox = ctk.CTkCheckBox(
    input_frame,
    text="Visuals",
    variable=visual_enabled_var,
    command=on_visual_toggle,
    width=85,
)
visual_checkbox.pack(side="right", padx=(0, 8))

send_btn = ctk.CTkButton(input_frame, text="Act", command=send_action, width=90)
send_btn.pack(side="right")

undo_btn = ctk.CTkButton(
    input_frame, text="Undo", command=undo_last_turn, width=80, fg_color="#4a4a55"
)
undo_btn.pack(side="right", padx=(0, 8))

user_entry.bind("<Return>", send_action)

# Starta öppningsrundan i bakgrunden och kör Tkinter-loopen
is_busy = True
set_controls_enabled(False)
threading.Thread(target=generate_turn, args=(True,), daemon=True).start()
print(f"GUI starting on {DEVICE.upper()} ({vram_label})...")
app.mainloop()