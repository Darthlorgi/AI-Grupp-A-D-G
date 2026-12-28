﻿from openai import OpenAI

# Skapar en OpenAI-kompatibel klient som ansluter till lokal Ollama.
# api_key krävs av SDK:t men används inte av Ollama.
client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)

# 1. Systemprompt: definierar DM:s roll, format, minneskrav och tempo för en spelare.
system_prompt = """
You are an imaginative and fair Dungeon Master running a text-based fantasy RPG.
There are {num_players} player(s) in this party: {party_list}.
- Address the players by their names when relevant.
- Describe the setting, atmosphere, and immediate situation vividly in 1-2 short paragraphs.
- Track each player's health, inventory, and choices logically.
- End every turn by asking "What do you do?" without deciding the players' actions for them.
- Keep pacing snappy and engaging.
- Do NOT provide a list of choices or numbered options.
"""

# 2. Samtalshistorik: startar med systemregler och en första användarprompt för att trigga introt.
messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": f"Start a new fantasy adventure for our party: {party_list}."},
]

# Skriver ut rubrik och avslutningsinstruktion i konsolen.
print("--- AI DUNGEON MASTER ---")
print("(Type 'quit' to exit)\n")

# 3. Huvudloop: kör turerna tills spelaren skriver "quit" eller "exit".
while True:
    print("DM: ", end="", flush=True)

    # Begär ett strömmande svar från den lokala modellen llama3.2:1b.
    stream = client.chat.completions.create(
        model="llama3.2:1b",
        messages=messages,
        stream=True,
    )

    # Bygger upp DM:s svar bit för bit och skriver ut varje del direkt.
    dm_reply = ""
    for chunk in stream:
        if chunk.choices[0].delta.content:
            text = chunk.choices[0].delta.content
            print(text, end="", flush=True)
            dm_reply += text

    print("\n")

    # Sparar DM:s fullständiga svar i historiken.
    messages.append({"role": "assistant", "content": dm_reply})

    # Läser in spelarens nästa drag (t.ex. i PyCharms Run-konsol).
    player_action = input("You: ")
    print()

    # Avslutar spelet om spelaren skriver quit eller exit (skiftlägesokänsligt).
    if player_action.strip().lower() in ["quit", "exit"]:
        print("Adventure ended!")
        break

    # Sparar spelarens drag i historiken inför nästa tur.
    messages.append({"role": "user", "content": player_action})