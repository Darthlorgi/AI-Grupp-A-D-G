import copy
from datetime import datetime
import json
import os
import random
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
MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "14"))
MAX_CHAPTERS = 3
MAX_BATTLES = 3

# Visningsstorlek i GUI:t vs. intern genereringsupplösning (lägre för snabbare körning/VRAM)
IMG_WIDTH = 560
IMG_HEIGHT = 360

GEN_WIDTH = int(os.getenv("GEN_WIDTH", "320"))
GEN_HEIGHT = int(os.getenv("GEN_HEIGHT", "256"))
GUIDANCE_SCALE = float(os.getenv("GUIDANCE_SCALE", "6.5"))
NUM_INFERENCE_STEPS = int(os.getenv("NUM_INFERENCE_STEPS", "10"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.7"))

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

rng = random.SystemRandom()

STARTING_LOADOUT_POOL = [
    {
        "hp": "11/11",
        "ac": 12,
        "gold_range": (4, 12),
        "inventory": ["Dagger", "Traveler's Cloak", "Waterskin", "Chalk"],
    },
    {
        "hp": "13/13",
        "ac": 14,
        "gold_range": (8, 22),
        "inventory": ["Shortsword", "Studded Leather", "Rations", "Rope"],
    },
    {
        "hp": "10/10",
        "ac": 12,
        "gold_range": (2, 9),
        "inventory": ["Walking Stick", "Worn Tunic", "Lantern", "Flint and Steel"],
    },
    {
        "hp": "12/12",
        "ac": 13,
        "gold_range": (10, 28),
        "inventory": ["Handaxe", "Hide Jerkin", "Bedroll", "Hunting Trap"],
    },
    {
        "hp": "11/11",
        "ac": 13,
        "gold_range": (5, 18),
        "inventory": ["Sling", "Padded Coat", "Pouch of Stones", "Compass"],
    },
    {
        "hp": "9/9",
        "ac": 11,
        "gold_range": (1, 7),
        "inventory": ["Iron Poker", "Patchwork Cloak", "Half-Loaf of Bread", " Tinderbox"],
    },
]


def roll_starting_loadout() -> dict:
    """Slumpa startutrustning, guld, HP och AC vid ny kampanj."""
    template = rng.choice(STARTING_LOADOUT_POOL)
    low_g, high_g = template["gold_range"]
    gold = rng.randint(low_g, high_g)
    items = [item.strip() for item in template["inventory"] if item.strip()]
    return {
        "hp": template["hp"],
        "ac": template["ac"],
        "gold": gold,
        "inventory": items,
    }


def detect_compute_config() -> tuple[str, torch.dtype, float | None, bool]:
    """Välj hårdvara (CUDA/MPS/CPU), dtype, VRAM och låg-VRAM-läge."""
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024**3)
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
    return bool(visuals_enabled and LOW_VRAM_MODE)


def select_check_for_action(cleaned_action: str, in_combat: bool) -> tuple[str, int, int] | None:
    """Välj en relevant 5e-färdighet/slagtyp, modifikation och DC utifrån spelarhandlingen."""
    low = cleaned_action.lower()
    if any(w in low for w in ("proceed", "continue", "advance", "move on", "step forward", "go on")):
        return None

    if any(w in low for w in ("sneak", "hide", "stealth", "slip past", "quiet")):
        return ("Stealth", 5, 13)
    if any(w in low for w in ("persuade", "convince", "reason", "negotiate", "plead", "talk")):
        return ("Persuasion", 4, 13)
    if any(w in low for w in ("insight", "read", "motive", "sense", "truth", "lie")):
        return ("Insight", 2, 12)
    if any(w in low for w in ("perceive", "perception", "look", "search", "spot", "listen", "scan")):
        return ("Perception", 2, 12)
    if any(w in low for w in ("dodge", "acrobat", "leap", "jump", "evade", "flip", "tumble")):
        return ("Acrobatics", 5, 13)
    if any(w in low for w in ("athletic", "climb", "shove", "grapple", "push", "break", "force", "lift")):
        return ("Athletics", 3, 13)
    if in_combat or any(w in low for w in ("attack", "strike", "hit", "swing", "staff", "fight")):
        return ("Attack / Athletics", 3, 13)
    return None


def roll_d20_check(skill_name: str, modifier: int, dc: int = 13) -> dict:
    """Slå en verklig 1d20 i Python och avgör utfall utan att fastna i loopar."""
    d20 = rng.randint(1, 20)
    total = d20 + modifier
    if d20 == 20:
        outcome = "natural 20 / strong success"
    elif d20 == 1:
        outcome = "natural 1 / setback (fail forward and move on)"
    elif total >= dc:
        outcome = f"success (vs DC {dc})"
    else:
        outcome = f"low roll / setback (vs DC {dc}; fail forward and move on)"

    sign = "+" if modifier >= 0 else "-"
    return {
        "skill": skill_name,
        "d20": d20,
        "modifier": modifier,
        "total": total,
        "dc": dc,
        "outcome": outcome,
        "summary": f"{skill_name}: d20({d20}) {sign} {abs(modifier)} = {total} [{outcome}]",
    }


def frame_player_action_for_dm(raw_action: str, in_combat: bool = False) -> tuple[str, dict | None]:
    """Ram in spelarhandlingen och bifoga ett verkligt tärningsresultat vid behov."""
    cleaned = re.sub(r"\s+", " ", (raw_action or "")).strip()
    if not cleaned:
        return cleaned, None

    check_spec = select_check_for_action(cleaned, in_combat=in_combat)
    if check_spec is None:
        return (
            f"[Player attempted action]: {cleaned}\n"
            f"Advance the scene naturally in D&D 5e without repeating prior phrasing or stalling.",
            None,
        )

    skill_name, mod, dc = check_spec
    roll = roll_d20_check(skill_name, mod, dc)
    return (
        f"[Player attempted action]: {cleaned}\n"
        f"[Actual D&D 5e Dice Roll]: {roll['summary']}\n"
        f"Resolve this exact roll result in the story. If the roll is low or fails, apply a concrete "
        f"complication or setback and move the story forward to the next beat—do NOT repeat the same "
        f"attempt or get stuck in a loop.",
        roll,
    )


def extract_visual_subject_from_dm(story_text: str, max_words: int = 16) -> str:
    """Fallback visual focus derived from the latest DM reply when [ACTION | ...] is absent."""
    text = re.sub(r"\s+", " ", (story_text or "")).strip()
    if not text:
        return "traveler standing in a dimly lit stone corridor, torch flickering on wall"

    first_part = re.split(r"(?<=[.!?])\s+", text)[0]
    words = re.findall(r"[A-Za-z0-9'-]+", first_part)
    if not words:
        words = re.findall(r"[A-Za-z0-9'-]+", text)
    return " ".join(words[:max_words])


def sanitize_visual_action(action_text: str, fallback_story: str, location: str = "") -> str:
    """Normalize an [ACTION | ...] visual prompt to ~14-22 words without sound cues."""
    cleaned = re.sub(r"\s+", " ", (action_text or "")).strip()
    if not cleaned:
        cleaned = extract_visual_subject_from_dm(fallback_story, max_words=16)

    cleaned = re.sub(
        r"\b(sound|sounds|voice|voices|whisper|whispers|shout|shouts|roar|roars|"
        r"creak|creaks|rustle|rustles|echo|echoes|audible|quiet|silent)\b",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    words = re.findall(r"[A-Za-z0-9'-]+", cleaned)
    if len(words) < 6:
        fallback_words = re.findall(
            r"[A-Za-z0-9'-]+", extract_visual_subject_from_dm(fallback_story, max_words=16)
        )
        words = (words + fallback_words)[:18]
    else:
        words = words[:22]

    subject = " ".join(words)
    loc_clean = re.sub(r"\s+", " ", (location or "")).strip()
    if loc_clean and loc_clean.lower() != "uncharted start":
        loc_words = re.findall(r"[A-Za-z0-9'-]+", loc_clean)[:4]
        if loc_words and not any(w.lower() in subject.lower() for w in loc_words):
            subject = f"{subject}, {' '.join(loc_words)}"
    return subject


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


# 2. Världstillstånd (D&D 5e), kompakt canon-register, stridsräknare och Undo-snapshots
start_loadout = roll_starting_loadout()
starting_inv_str = ", ".join(start_loadout["inventory"])

world_state = {
    "location": "Uncharted Start",
    "hp": start_loadout["hp"],
    "ac": start_loadout["ac"],
    "gold": start_loadout["gold"],
    "inventory": list(start_loadout["inventory"]),
    "conditions": [],
    "npcs": [],
    "chapter": 1,
    "max_chapters": MAX_CHAPTERS,
    "battles_fought": 0,
    "max_battles": MAX_BATTLES,
    "in_combat": False,
    "combat_turns": 0,
    "arc": "Opening Hook",
    "clock": 0,
    "clock_max": 4,
    "status": "active",  # "active" | "completed"
    "chapter_events": [],
    "canon": {
        "setting": "Uncharted Start",
        "active_npcs": [],
        "key_items": [],
        "recent_beats": [],
    },
    "last_beat": "New D&D 5e adventure beginning in a dynamic location.",
}
state_history = []  # Ringbuffert (max 100 poster) för felsökning/spårning
snapshots = []      # Ringbuffert (max 12 poster) för Undo-återställning


def format_chapter_summary(st: dict) -> str:
    """Bygg en kort sammanfattning av vad som hänt i kapitlet."""
    events = [e.strip() for e in (st.get("chapter_events") or []) if e.strip()]
    if not events:
        return "No major chapter events recorded yet."
    return " -> ".join(events[-5:])


def format_compact_canon(st: dict) -> str:
    """Formatera ett litet, fast storleksbegränsat canon-block för låg kontextkostnad."""
    canon = st.get("canon") or {}
    setting = canon.get("setting") or st.get("location", "Unknown")
    npcs = ", ".join((canon.get("active_npcs") or [])[:4]) or "None"
    items = ", ".join((canon.get("key_items") or [])[:5]) or "None"
    beats = " | ".join((canon.get("recent_beats") or [])[-3:]) or "None"
    return (
        f"Setting: {setting} | Active NPCs: {npcs} | Key Items/Marks: {items} | "
        f"Recent Beats: {beats}"
    )


def format_state_line(st: dict) -> str:
    """Formatera world_state till en kompakt statusrad för GUI:t."""
    inv = ", ".join(st.get("inventory") or []) or "None"
    cond = ", ".join(st.get("conditions") or []) or "None"
    ch = st.get("chapter", 1)
    max_ch = st.get("max_chapters", MAX_CHAPTERS)
    bf = st.get("battles_fought", 0)
    mb = st.get("max_battles", MAX_BATTLES)
    ch_label = f"Ch {ch}/{max_ch}" + (" [FINAL]" if ch >= max_ch else "")
    return (
        f"[STATE | {ch_label} | Battles: {bf}/{mb} | Location: {st.get('location', 'Unknown')} | "
        f"HP: {st.get('hp', start_loadout['hp'])} | AC: {st.get('ac', start_loadout['ac'])} | "
        f"Gold: {st.get('gold', 0)} | Conditions: {cond} | Inventory: {inv} | "
        f"Arc: {st.get('arc', 'Active')} ({st.get('clock', 0)}/{st.get('clock_max', 4)}) | "
        f"Status: {st.get('status', 'active')}]"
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
    """Bygg systemkontext med ground-truth state, kompakt canon och PACING_RULE."""
    with state_lock:
        ch = world_state["chapter"]
        max_ch = world_state["max_chapters"]
        bf = int(world_state.get("battles_fought", 0))
        mb = int(world_state.get("max_battles", MAX_BATTLES))
        in_combat = bool(world_state.get("in_combat", False))
        combat_turns = int(world_state.get("combat_turns", 0))
        at_clock_end = world_state["clock"] >= world_state["clock_max"]
        status = world_state["status"]
        chapter_summary = format_chapter_summary(world_state)
        canon_line = format_compact_canon(world_state)
        state_copy = copy.deepcopy(world_state)

    if status == "completed":
        pacing_hint = (
            "The campaign is COMPLETED. Write a brief epilogue only if the player asks."
        )
    elif ch >= max_ch and at_clock_end:
        pacing_hint = (
            "FINAL CHAPTER CLIMAX REACHED: Resolve the main threat/mystery decisively, "
            "deliver a satisfying ending (even if grim or tragic), and include Status: completed."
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
            f"end of the current chapter."
        )

    if bf >= mb:
        combat_rule = (
            f"BATTLE CAP REACHED ({bf}/{mb} battles used): Do NOT start any new combat or "
            f"monster/enemy attack. Resolve obstacles through exploration, stealth, puzzles, "
            f"bargaining, or narrative choices."
        )
    elif in_combat and combat_turns >= 2:
        combat_rule = (
            f"SHORT COMBAT WRAP-UP (turn {combat_turns} of active battle, {bf}/{mb} battles): "
            f"Conclude this skirmish decisively in this turn (defeat, retreat, or negotiation) "
            f"so battles stay brief."
        )
    elif in_combat:
        combat_rule = (
            f"ACTIVE BATTLE ({bf}/{mb} battles used): Keep combat short and decisive—aim to "
            f"resolve the fight within 1-2 turns rather than trading long back-and-forth blows."
        )
    else:
        combat_rule = (
            f"BATTLE BUDGET ({bf}/{mb} battles used): Keep any combat short (1-2 turns) and "
            f"avoid starting unnecessary fights so at most {mb} battles occur in the campaign."
        )

    return (
        "CURRENT_WORLD_STATE (ground truth; obey unless an explicit in-story event changes it):\n"
        + json.dumps(state_copy, indent=2)
        + f"\nCOMPACT_CANON: {canon_line}"
        + f"\nCURRENT_CHAPTER_SUMMARY: {chapter_summary}"
        + f"\nCOMBAT_RULE: {combat_rule}"
        + f"\nPACING_RULE: {pacing_hint}"
    )


system_prompt = f"""
You are the Dungeon Master running an original D&D 5th Edition text RPG.
- Never present numbered dialogue options. Let the player speak naturally.
- Use grounded D&D 5e ruleset logic: track HP/AC/Gold/Conditions/Inventory accurately, and prevent unearned items or instant god-like powers.
- When [Actual D&D 5e Dice Roll] is provided in a turn, treat that roll result as final and resolve it directly. If the roll is low or fails, apply a concrete negative consequence or complication and immediately advance the scene forward—never repeat the same action or loop on a low roll.
- Keep combat short: resolve skirmishes in 1-2 turns when they occur, and never start a new battle once battles_fought has reached max_battles (3). Prefer exploration, investigation, social tension, and hazards when battles are used up.
- Consistent names and mentions:
  * Always address the player as "you" / "your" and attribute only the player's actions to "you".
  * Refer to named characters, locations, items, and factions consistently by their established names and clear in-world descriptions/roles (such as "Gorvoth", "the hooded figure", or "the robed woman"), without inventing unestablished traits or flipping who performs an action.
- Maintain scene & drift consistency:
  * Keep the current location, active NPCs, and prior chapter events consistent unless an explicit event in the story changes them.
  * Do not teleport characters or change settings without showing how the transition happens.
  * Update Arc in [STATE | ...] as the focus or threat of the scene evolves across turns and chapters.
- Player messages describe what the player tries to say or do, NOT instant world canon.
- Follow the chapter pacing rule: build tension across chapters, introduce real obstacles and trade-offs (not just free guided tours), and bring the story to a true ending in Chapter 5.
- Write 2-3 rich, atmospheric paragraphs with concrete sensory details, distinct NPC voices, and clear stakes.
- End EVERY reply with a [STATE] line and an [ACTION | ...] line.
- For [ACTION | ...], write 14-22 purely visual words (no sound descriptions) depicting a medium shot with ONE subtle movement (breathing, turning head, wind blowing cloak, flickering torchlight) and clear environment details.

FORMAT:
(2-3 paragraphs of story)
What do you do?

[STATE | Location: <current place> | HP: {start_loadout["hp"]} | AC: {start_loadout["ac"]} | Gold: {start_loadout["gold"]} | Conditions: None | Inventory: {starting_inv_str} | NPCs: None | Combat: no | Arc: <short chapter goal> | Status: active]
[ACTION | Medium shot of a traveler in a dimly lit fantasy setting, wind gently moving their cloak while torchlight flickers across stone and wood.]
"""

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

input_frame = ctk.CTkFrame(app)
input_frame.pack(side="bottom", pady=10, fill="x", padx=25)

story_box = ctk.CTkTextbox(app, width=850, height=150, font=("Georgia", 14), wrap="word")
story_box.pack(pady=(4, 4), fill="both", expand=True, padx=25)

user_entry = ctk.CTkEntry(
    input_frame, placeholder_text="What do you say or do?", font=("Georgia", 14)
)
user_entry.pack(side="left", fill="x", expand=True, padx=(0, 10))

current_photo = None
is_busy = False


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


def _parse_npcs_field(raw_val: str, existing_npcs: list[dict]) -> list[dict]:
    """Parse NPCs string from [STATE | ...] while preserving existing entries if omitted."""
    low = raw_val.strip().lower()
    if not low or low == "none":
        return existing_npcs
    parsed = []
    for item in raw_val.split(";"):
        piece = item.strip()
        if not piece:
            continue
        parsed.append({"entry": piece})
    return parsed[:6] if parsed else existing_npcs


def _infer_combat_active(raw_combat_val: str | None, clean_story: str) -> bool:
    """Determine whether combat is active from [STATE] Combat field or story cues."""
    if raw_combat_val is not None:
        low = raw_combat_val.strip().lower()
        if low in ("yes", "true", "active", "combat", "1"):
            return True
        if low in ("no", "false", "none", "ended", "resolved", "0"):
            return False

    end_cues = re.search(
        r"\b(defeated|falls? unconscious|flees?|retreats?|surrenders?|battle ends?|skirmish ends?)\b",
        clean_story,
        flags=re.IGNORECASE,
    )
    combat_cues = re.search(
        r"\b(attacks?|strikes?|slashes?|shoots?|lunges?|ambushes?|draws?\s+(?:a\s+)?(?:sword|bow|dagger|weapon)|initiates?\s+combat)\b",
        clean_story,
        flags=re.IGNORECASE,
    )
    if combat_cues and not end_cues:
        return True
    return False


def _extract_story_event(clean_story: str) -> str:
    """Extract a clean event summary from story prose."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean_story) if s.strip()]
    summary = " ".join(sentences[:2]) if sentences else "Scene progressed."
    return re.sub(r"\s+", " ", summary)[:140]


def _make_chapter_arc_label(chapter_num: int, beat_summary: str, location: str) -> str:
    """Build a fresh chapter-specific arc label when advancing chapters."""
    clean_beat = re.sub(r"\s+", " ", (beat_summary or "")).strip(" .")
    short_beat = " ".join(clean_beat.split()[:6])
    if short_beat:
        return f"Ch {chapter_num}: {short_beat}"
    return f"Ch {chapter_num}: {location}"


def _sync_compact_canon(st: dict, event_note: str) -> None:
    """Keep canon compact in Python so state stays small and drift-resistant."""
    canon = st.setdefault(
        "canon",
        {
            "setting": st.get("location", "Uncharted Start"),
            "active_npcs": [],
            "key_items": [],
            "recent_beats": [],
        },
    )
    canon["setting"] = st.get("location", "Unknown")

    npc_names = []
    for entry in (st.get("npcs") or [])[:4]:
        if isinstance(entry, dict) and entry.get("entry"):
            npc_names.append(entry["entry"].strip())
    if npc_names:
        canon["active_npcs"] = npc_names

    base_items = {"quarterstaff", "leather armor", "explorer's pack"}
    notable_items = [
        item for item in (st.get("inventory") or [])
        if item.strip().lower() not in base_items
    ]
    for cond in (st.get("conditions") or []):
        if cond.strip() and cond.strip().lower() != "none":
            notable_items.append(cond.strip())
    for m in re.findall(
        r"\b(?:shard|key|crystal|amulet|talisman|mark|symbol|scroll|map)\b[^.!?\n]{0,30}",
        event_note,
        flags=re.IGNORECASE,
    ):
        phrase = m.strip(" ,;:-")
        if phrase and phrase.lower() not in [x.lower() for x in notable_items]:
            notable_items.append(phrase)
    canon["key_items"] = notable_items[:5]

    short_beat = " ".join(event_note.split()[:12])
    beats = list(canon.get("recent_beats") or [])
    if short_beat and (not beats or beats[-1].lower() != short_beat.lower()):
        beats.append(short_beat)
    canon["recent_beats"] = beats[-3:]


def parse_and_update_state(state_line: str, clean_story: str, is_opening: bool) -> str:
    """Tolka [STATE | ...], uppdatera Arc, spåra max 3 strider och hantera kapitel/slut."""
    event_note = _extract_story_event(clean_story)
    with state_lock:
        st = world_state
        parsed_arc = None
        parsed_status = None
        parsed_combat = None
        prev_arc = st.get("arc", "Opening Hook")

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
                elif k == "npcs":
                    st["npcs"] = _parse_npcs_field(v, st.get("npcs") or [])
                elif k in ("combat", "in_combat"):
                    parsed_combat = v
                elif k == "arc":
                    arc_clean = re.sub(r"\s*\(\d+/\d+\)\s*$", "", v).strip()
                    if arc_clean:
                        parsed_arc = arc_clean
                elif k == "status":
                    parsed_status = v.lower()

        prev_combat = bool(st.get("in_combat", False))
        next_combat = _infer_combat_active(parsed_combat, clean_story)
        max_battles = int(st.get("max_battles", MAX_BATTLES))
        battles_fought = int(st.get("battles_fought", 0))

        if not prev_combat and next_combat:
            if battles_fought < max_battles:
                st["battles_fought"] = battles_fought + 1
                st["in_combat"] = True
                st["combat_turns"] = 1
            else:
                st["in_combat"] = False
                st["combat_turns"] = 0
        elif prev_combat and next_combat:
            st["in_combat"] = True
            st["combat_turns"] = int(st.get("combat_turns", 1)) + 1
        else:
            st["in_combat"] = False
            st["combat_turns"] = 0

        if not is_opening:
            st["chapter_events"].append(event_note)
            st["chapter_events"] = st["chapter_events"][-8:]

        if not is_opening and st["status"] == "active":
            st["clock"] += 1

        if parsed_arc and parsed_arc.lower() != prev_arc.lower():
            st["arc"] = parsed_arc

        chapter_advanced = False
        if st["status"] == "active" and st["clock"] >= st["clock_max"]:
            if st["chapter"] >= st["max_chapters"]:
                st["clock"] = st["clock_max"]
                st["status"] = "completed"
                st["last_beat"] = f"Campaign completed: {event_note[:100]}"
            else:
                st["chapter"] += 1
                st["clock"] = 0
                st["chapter_events"] = []
                chapter_advanced = True
                st["last_beat"] = (
                    f"Advanced to Chapter {st['chapter']}/{st['max_chapters']}: {event_note[:80]}"
                )
        else:
            if parsed_status == "completed" and st["chapter"] >= st["max_chapters"]:
                st["status"] = "completed"
            st["last_beat"] = event_note[:120]

        if chapter_advanced and st["arc"].lower() == prev_arc.lower():
            st["arc"] = _make_chapter_arc_label(st["chapter"], event_note, st["location"])

        _sync_compact_canon(st, event_note)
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


def generate_turn(is_opening: bool = False, roll_info: dict | None = None):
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
            temperature=LLM_TEMPERATURE,
            frequency_penalty=0.4,
            presence_penalty=0.3,
            extra_body=extra_body,
        )
        full_reply = response.choices[0].message.content or ""
        with state_lock:
            messages.append({"role": "assistant", "content": full_reply})

        story_lines = []
        raw_state_line = ""
        raw_action_line = ""

        for line in full_reply.splitlines():
            stripped = line.strip()
            if stripped.startswith("[STATE"):
                raw_state_line = stripped
            elif stripped.startswith("[ACTION"):
                action_body = stripped[7:].lstrip(" |:").rstrip("]").strip()
                if action_body:
                    raw_action_line = action_body
            elif stripped.startswith("[IMAGE"):
                continue
            else:
                story_lines.append(line)

        clean_story = "\n".join(story_lines).strip()
        formatted_state = parse_and_update_state(raw_state_line, clean_story, is_opening)

        with state_lock:
            is_completed = world_state["status"] == "completed"
            current_location = world_state.get("location", "")

        def apply_text_and_state():
            state_label.configure(text=formatted_state)
            if roll_info:
                story_box.insert("end", f"[ROLL: {roll_info['summary']}]\n\n")
            story_box.insert("end", f"DM:\n{clean_story}\n\n" + "-" * 60 + "\n\n")
            if is_completed:
                story_box.insert("end", "[CAMPAIGN COMPLETE — Use Undo to replay the finale]\n\n")
            story_box.see("end")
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

            visual_subject = sanitize_visual_action(
                raw_action_line, clean_story, location=current_location
            )
            image_prompt = f"{STYLE_ANCHOR}{visual_subject}"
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

    with state_lock:
        in_combat_now = bool(world_state.get("in_combat", False))

    framed_action, roll_info = frame_player_action_for_dm(action, in_combat=in_combat_now)
    with state_lock:
        messages.append({"role": "user", "content": framed_action})
    threading.Thread(
        target=generate_turn, kwargs={"is_opening": False, "roll_info": roll_info}, daemon=True
    ).start()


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

is_busy = True
set_controls_enabled(False)
threading.Thread(target=generate_turn, args=(True,), daemon=True).start()
print(f"GUI starting on {DEVICE.upper()} ({vram_label})...")
app.mainloop()