import json
import random
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)

MODEL = "llama3.2:1b"

print("--- AI DUNGEON MASTER ---")

while True:
    try:
        num_players = int(input("How many players are playing? (1-6): "))
        if 1 <= num_players <= 6:
            break
        print("Please enter a number between 1 and 6.")
    except ValueError:
        print("Please enter a valid number.")

player_names = []
for i in range(1, num_players + 1):
    name = input(f"Enter name for Player {i}: ").strip()
    if not name:
        name = f"Player {i}"
    player_names.append(name)

party_list = ", ".join(player_names)

def roll_dice(sides: int = 20, count: int = 1) -> dict:
    sides = max(2, int(sides))
    count = max(1, min(20, int(count)))
    rolls = [random.randint(1, sides) for _ in range(count)]
    return {"rolls": rolls, "total": sum(rolls)}

tools = [
    {
        "type": "function",
        "function": {
            "name": "roll_dice",
            "description": "Roll dice to resolve actions or checks instead of guessing outcomes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sides": {"type": "integer", "default": 20},
                    "count": {"type": "integer", "default": 1},
                },
            },
        },
    },
]

print(f"\nStarting adventure for {party_list}!\n(Type 'quit' to exit)\n")

system_prompt = f"""
You are an imaginative and fair Dungeon Master running a text-based fantasy RPG.
There are {num_players} player(s) in this party: {party_list}.
- Use the roll_dice tool to resolve uncertain actions, attacks, or checks instead of guessing outcomes.
- Address the players by their names when relevant.
- Describe the setting, atmosphere, and immediate situation vividly in 1-2 short paragraphs.
- End every turn by asking "What do you do?" without deciding the players' actions for them.
- Keep pacing snappy and engaging.
- Do NOT provide a list of choices or numbered options.
"""

messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": f"Start a new fantasy adventure for our party: {party_list}."},
]

def run_dm_turn(messages: list, max_steps: int = 5) -> str:
    for _ in range(max_steps):
        resp = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )
        msg = resp.choices[0].message

        if not msg.tool_calls:
            reply = msg.content or ""
            messages.append({"role": "assistant", "content": reply})
            return reply

        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in msg.tool_calls
            ],
        })

        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}

            if tc.function.name == "roll_dice" and isinstance(args, dict):
                try:
                    result = roll_dice(
                        sides=args.get("sides", 20),
                        count=args.get("count", 1),
                    )
                except (TypeError, ValueError) as e:
                    result = {"error": f"Invalid dice arguments: {e}"}
            else:
                result = {"error": "Unknown tool"}

            print(f"  [DICE] {args} -> {result}")
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": json.dumps(result),
            })

    return "Turn aborted after max tool steps."

round_num = 1
while True:
    print(f"--- Round {round_num} ---")
    dm_reply = run_dm_turn(messages)
    print(f"DM: {dm_reply}\n")

    player_action = input("Party: ")
    print()

    if player_action.strip().lower() in ["quit", "exit"]:
        print("Adventure ended!")
        break

    # Save your move to memory
    messages.append({"role": "user", "content": player_action})
    round_num += 1
    