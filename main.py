from openai import OpenAI

<<<<<<< HEAD
# Skapar en OpenAI-kompatibel klient som ansluter till lokal Ollama.
# api_key krävs av SDK:t men används inte av Ollama.
=======
# Skapar en klient som använder OpenAI-SDK:t mot en lokal Ollama-server.
# base_url pekar på Ollamans lokala API; api_key krävs av SDK:t men ignoreras av Ollama.
>>>>>>> Lorenzo
client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)

<<<<<<< HEAD
# 1. Systemprompt: definierar DM:s roll, format, minneskrav och tempo för en spelare.
system_prompt = """
=======
print("--- AI DUNGEON MASTER ---")

# 0. Spelarinställningar: validerar att antalet spelare är ett heltal mellan 1 och 6.
while True:
    try:
        num_players = int(input("How many players are playing? (1-6): "))
        if 1 <= num_players <= 6:
            break
        print("Please enter a number between 1 and 6.")
    except ValueError:
        print("Please enter a valid number.")

# Samlar in spelarnamn i en lista; tom inmatning får ett standardnamn.
player_names = []
for i in range(1, num_players + 1):
    name = input(f"Enter name for Player {i}: ").strip()
    if not name:
        name = f"Player {i}"
    player_names.append(name)

# Formaterar listan till en kommaseparerad sträng för prompten och utskriften.
party_list = ", ".join(player_names)

print(f"\nStarting adventure for {party_list}!\n(Type 'quit' to exit)\n")

# 1. Systemprompt: styr DM:s roll, stil, regler och hur spelarna ska tilltalas.
system_prompt = f"""
>>>>>>> Lorenzo
You are an imaginative and fair Dungeon Master running a text-based fantasy RPG.
There are {num_players} player(s) in this party: {party_list}.
- Address the players by their names when relevant.
- Describe the setting, atmosphere, and immediate situation vividly in 1-2 short paragraphs.
- Track each player's health, inventory, and choices logically.
- End every turn by asking "What do you do?" without deciding the players' actions for them.
- Keep pacing snappy and engaging.
- Do NOT provide a list of choices or numbered options.
"""

<<<<<<< HEAD
# 2. Samtalshistorik: startar med systemregler och en första användarprompt för att trigga introt.
=======
# 2. Samtalshistorik: lagrar roller (system/user/assistant) så modellen har kontext.
>>>>>>> Lorenzo
messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": f"Start a new fantasy adventure for our party: {party_list}."},
]

<<<<<<< HEAD
# Skriver ut rubrik och avslutningsinstruktion i konsolen.
print("--- AI DUNGEON MASTER ---")
print("(Type 'quit' to exit)\n")

=======
>>>>>>> Lorenzo
# 3. Huvudloop: kör turerna tills spelaren skriver "quit" eller "exit".
while True:
    print("DM: ", end="", flush=True)

<<<<<<< HEAD
    # Begär ett strömmande svar från den lokala modellen llama3.2:1b.
=======
    # Startar ett strömmande anrop till den lokala modellen llama3.2:1b.
>>>>>>> Lorenzo
    stream = client.chat.completions.create(
        model="llama3.2:1b",
        messages=messages,
        stream=True,
    )

<<<<<<< HEAD
    # Bygger upp DM:s svar bit för bit och skriver ut varje del direkt.
=======
    # Bygger upp hela svaret bit för bit samtidigt som det skrivs ut i terminalen.
>>>>>>> Lorenzo
    dm_reply = ""
    for chunk in stream:
        if chunk.choices[0].delta.content:
            text = chunk.choices[0].delta.content
            print(text, end="", flush=True)
            dm_reply += text

    print("\n")

<<<<<<< HEAD
    # Sparar DM:s fullständiga svar i historiken.
    messages.append({"role": "assistant", "content": dm_reply})

    # Läser in spelarens nästa drag (t.ex. i PyCharms Run-konsol).
    player_action = input("You: ")
=======
    # Lägger till DM:s fullständiga svar i historiken.
    messages.append({"role": "assistant", "content": dm_reply})

    # Hämtar nästa drag och avslutar loopen vid quit/exit.
    player_action = input("Party: ")
>>>>>>> Lorenzo
    print()

    # Avslutar spelet om spelaren skriver quit eller exit (skiftlägesokänsligt).
    if player_action.strip().lower() in ["quit", "exit"]:
        print("Adventure ended!")
        break

<<<<<<< HEAD
    # Sparar spelarens drag i historiken inför nästa tur.
=======
    # Sparar spelarens drag i historiken inför nästa anrop.
>>>>>>> Lorenzo
    messages.append({"role": "user", "content": player_action})