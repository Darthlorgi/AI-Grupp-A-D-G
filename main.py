﻿from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)

# 1. Set the Dungeon Master persona and rules
system_prompt = """
You are an imaginative and fair Dungeon Master running a text-based fantasy RPG.
- Describe the setting, atmosphere, and immediate situation vividly in 1-2 short paragraphs.
- Track the player's health, inventory, and choices logically.
- End every turn by asking "What do you do?" without deciding the player's actions for them.
- Keep pacing snappy and engaging.
"""

# 2. Store conversation history so the DM remembers the adventure
messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": "Start a new fantasy adventure for me."}
]

print("--- AI DUNGEON MASTER ---")
print("(Type 'quit' to exit)\n")

# 3. Main game loop
while True:
    print("DM: ", end="", flush=True)

    # Stream the DM's response word-by-word
    stream = client.chat.completions.create(
        model="llama3.2",
        messages=messages,
        stream=True,
    )

    dm_reply = ""
    for chunk in stream:
        if chunk.choices[0].delta.content:
            text = chunk.choices[0].delta.content
            print(text, end="", flush=True)
            dm_reply += text

    print("\n")

    # Save the DM's response to memory
    messages.append({"role": "assistant", "content": dm_reply})

    # Get your next move in the PyCharm Run console
    player_action = input("You: ")
    print()

    if player_action.strip().lower() in ["quit", "exit"]:
        print("Adventure ended!")
        break

    # Save your move to memory
    messages.append({"role": "user", "content": player_action})
    