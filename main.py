from openai import OpenAI

# Skapa en OpenAI-kompatibel klient som pratar med lokal Ollama
client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)

print("--- AI DUNGEON MASTER ---")

# 0. Settings: Välj antal spelare och samla in namn
while True:
    try:
        num_players = int(input("How many players are playing? (1-6): "))
        if 1 <= num_players <= 6:
            break
        print("Please enter a number between 1 and 6.")
    except ValueError:
        print("Please enter a valid number.")

# Samla in namn för varje spelare i en lista
player_names = []
for i in range(1, num_players + 1):
    name = input(f"Enter name for Player {i}: ").strip()
    # Ge ett standardnamn om spelaren bara trycker Enter
    if not name:
        name = f"Player {i}"
    player_names.append(name)

# Slå ihop listan till en läsbar sträng, t.ex. "Anna, Erik, Sara"
party_list = ", ".join(player_names)

print(f"\nStarting adventure for {party_list}!\n(Type 'quit' to exit)\n")

# 1. Definiera rollen och lägg in spelarnas namn i reglerna
system_prompt = f"""
You are an imaginative and fair Dungeon Master running a text-based fantasy RPG.
There are {num_players} player(s) in this party: {party_list}.
- Address the players by their names when relevant.
- Describe the setting, atmosphere, and immediate situation vividly in 1-2 short paragraphs.
- Track each player's health, inventory, and choices logically.
- End every turn by asking "What do you do?" without deciding the players' actions for them.
- Keep pacing snappy and engaging.
"""

# 2. Samtalshistorik (minne)
messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": f"Start a new fantasy adventure for our party: {party_list}."}
]

# 3. Huvudloop för spelet
while True:
    print("DM: ", end="", flush=True)

    # Begär ett strömmande svar från den lokala modellen
    stream = client.chat.completions.create(
        model="llama3.2:1b",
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

    # Spara DM:ns svar i historiken
    messages.append({"role": "assistant", "content": dm_reply})

    # Läs in spelarnas nästa drag
    player_action = input("Party: ")
    print()

    if player_action.strip().lower() in ["quit", "exit"]:
        print("Adventure ended!")
        break

    # Spara draget i historiken
    messages.append({"role": "user", "content": player_action})
    