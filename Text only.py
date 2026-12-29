import copy
from datetime import datetime
import json
import os
import re
from openai import OpenAI

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
MODEL_NAME = os.getenv("OLLAMA_MODEL", "llama3.2")
MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "12"))
MAX_CHAPTERS = 5

client = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")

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
state_history = []
snapshots = []

system_prompt = """
You are the Dungeon Master running an original D&D 5th Edition text RPG.
- Never present numbered dialogue options. Let the player speak naturally.
- Use grounded D&D 5e ruleset logic: narrate ability checks (e.g., Perception, Persuasion, Stealth, Athletics) naturally when an action is risky, track HP/AC/Gold/Conditions/Inventory accurately, and prevent unearned items or instant god-like powers.
- Player messages describe what the player tries to say or do, NOT instant world canon.
- Follow the chapter pacing rule: build tension across chapters, introduce real obstacles and trade-offs (not just free guided tours), and bring the story to a true ending in Chapter 5.
- Write 2-3 rich, atmospheric paragraphs with concrete sensory details, distinct NPC voices, and clear stakes.
- End EVERY reply with a [STATE | ...] line.

FORMAT:
(2-3 paragraphs of story)
What do you do?

[STATE | Location: <current place> | HP: 12/12 | AC: 13 | Gold: 15 | Conditions: None | Inventory: Quarterstaff, Leather Armor, Explorer's Pack | Arc: <short chapter goal> | Status: active]
""".strip()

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


def format_state_line(st: dict) -> str:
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
    ch = world_state["chapter"]
    max_ch = world_state["max_chapters"]
    at_clock_end = world_state["clock"] >= world_state["clock_max"]
    status = world_state["status"]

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
        + json.dumps(world_state, indent=2)
        + f"\nPACING_RULE: {pacing_hint}"
    )


def sync_state_context() -> None:
    state_msg = {"role": "system", "content": build_state_context()}
    if len(messages) >= 2 and messages[1].get("content", "").startswith(
        "CURRENT_WORLD_STATE"
    ):
        messages[1] = state_msg
    else:
        messages.insert(1, state_msg)


def trim_messages() -> None:
    max_total = MAX_HISTORY_MESSAGES + 1
    if len(messages) > max_total:
        head = messages[:2]
        recent = messages[-(max_total - 2) :]
        messages[:] = [*head, *recent]


def parse_and_update_state(state_line: str, beat_summary: str, is_opening: bool) -> str:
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
                st["conditions"] = (
                    [] if v.lower() == "none" else [x.strip() for x in v.split(",") if x.strip()][:6]
                )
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

    if not is_opening and st["status"] == "active":
        st["clock"] += 1

    if parsed_arc:
        st["arc"] = parsed_arc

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

    append_state_log(st["last_beat"])
    return format_state_line(st)


def undo_last_turn() -> None:
    global world_state, messages
    if not snapshots:
        print("[Nothing to undo]\n")
        return
    snap = snapshots.pop()
    world_state = snap["state"]
    messages[:] = snap["messages"]
    append_state_log(f"Rolled back ({snap['reason']})")
    print(f"[Rolled back to before: {snap['reason']}]")
    print(format_state_line(world_state) + "\n")


def run_turn(is_opening: bool = False) -> None:
    sync_state_context()
    trim_messages()

    print("DM: ", end="", flush=True)
    stream = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        temperature=0.75,
        frequency_penalty=0.4,
        presence_penalty=0.3,
        stream=True,
    )

    full_reply = ""
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            print(delta, end="", flush=True)
            full_reply += delta

    print("\n")
    messages.append({"role": "assistant", "content": full_reply})

    story_lines = []
    raw_state_line = ""
    for line in full_reply.splitlines():
        stripped = line.strip()
        if stripped.startswith("[STATE"):
            raw_state_line = stripped
        elif stripped.startswith("[ACTION") or stripped.startswith("[IMAGE"):
            continue
        else:
            story_lines.append(line)

    clean_story = "\n".join(story_lines).strip()
    first_sentence = clean_story.split(".")[0].strip() if clean_story else "Turn updated."
    formatted_state = parse_and_update_state(raw_state_line, first_sentence, is_opening)

    print(formatted_state)
    if world_state["status"] == "completed":
        print("[CAMPAIGN COMPLETE — Type 'undo' to replay the finale]")
    print("-" * 60 + "\n")


append_state_log("Initial state")
print("--- AI DUNGEON MASTER (CLI) ---")
print("Commands: 'undo', 'state', 'quit'\n")

try:
    run_turn(is_opening=True)

    while True:
        player_action = input("You: ").strip()
        print()

        if not player_action:
            continue

        cmd = player_action.lower()
        if cmd in {"quit", "exit"}:
            print("Adventure ended!")
            break
        if cmd == "undo":
            undo_last_turn()
            continue
        if cmd == "state":
            print(format_state_line(world_state) + "\n")
            continue

        record_snapshot(player_action[:60])
        messages.append({"role": "user", "content": player_action})
        run_turn(is_opening=False)
except KeyboardInterrupt:
    print("\nAdventure ended!")
    