"""Made-up game concepts for the app's "random concept" button.

Each theme keeps genres, tags and description consistent; prices and other numbers are picked at random.
"""
import random

THEMES = [
    {"genres": ["Indie", "Adventure"],
     "tags": ["Horror", "Psychological Horror", "Atmospheric", "First-Person", "Mystery", "Dark", "Exploration",
              "Singleplayer", "Story Rich"],
     "description": (
         "The Quiet Ward is a first person horror game set in an abandoned hospital on a flooded island. You arrive "
         "to find a missing relative and discover that the building is not as empty as the town records say. Search "
         "dark corridors with a failing torch, read patient files, and piece together what happened during the final "
         "winter before the doors were sealed. Something follows the sound of your footsteps, so you must decide when "
         "to run, when to hide and when to stay perfectly still. There are no weapons. Every room hides a clue, and "
         "the order in which you find them changes what you believe about the staff, the patients and yourself. Built "
         "for players who like slow tension and unsettling stories.")},
    {"genres": ["Strategy", "Simulation"],
     "tags": ["Strategy", "Building", "Resource Management", "Management", "City Builder", "Survival", "Economy",
              "Sandbox", "Singleplayer"],
     "description": (
         "Salt and Stone is a settlement building game about keeping a small mining town alive at the edge of a cold "
         "desert. Plan streets, wells and workshops, assign workers to dig, farm and trade, and store enough food to "
         "survive the long dry season. Caravans bring new settlers with their own skills and demands, while sandstorms "
         "damage buildings and cut off your supply routes. Research better tools, set prices at the market and choose "
         "which neighbours to trust with your water. Each map is different, so a plan that worked once may fail the "
         "next time. Expect careful decisions, growing production chains and a town whose shape reflects the choices "
         "that you made along the way.")},
    {"genres": ["Action", "Indie"],
     "tags": ["Action", "Shooter", "Sci-fi", "Space", "Roguelike", "Bullet Hell", "Arcade", "Fast-Paced",
              "Difficult"],
     "description": (
         "Drift Core is a fast space shooter where every run takes you through a collapsing mining fleet. Pilot a "
         "small salvage ship, dodge dense patterns of enemy fire and tear weapons from the wrecks you leave behind. "
         "Combine lasers, drones and shields into builds that feel different each time, then face huge guardian ships "
         "that guard the route to the next sector. When your ship is destroyed you return to the hangar, spend the "
         "scrap you recovered and unlock new pilots with their own abilities. Short runs, responsive controls and a "
         "driving electronic soundtrack make it easy to start another attempt. Designed for players who enjoy hard "
         "challenges and steady improvement.")},
    {"genres": ["Casual", "Indie"],
     "tags": ["Puzzle", "Relaxing", "Cute", "2D", "Hand-drawn", "Logic", "Family Friendly", "Casual",
              "Singleplayer"],
     "description": (
         "Teacup Garden is a relaxing puzzle game about arranging plants for a village of very particular animals. "
         "Each customer arrives with a few simple wishes, such as shade for the ferns or no cactus near the cat, and "
         "you place pots on a small grid until everyone is happy. New rules appear gradually, including seasons that "
         "change which flowers bloom and shelves that move when you water them. There are no timers and no way to "
         "lose, so you can try ideas at your own pace and undo any move. Hand drawn art, gentle sounds and short "
         "levels make it suitable for a quiet evening. Finished gardens can be decorated and kept in your own little "
         "album.")},
    {"genres": ["RPG", "Adventure"],
     "tags": ["RPG", "Fantasy", "Turn-Based Combat", "Story Rich", "Pixel Graphics", "JRPG", "Magic",
              "Choices Matter", "Singleplayer"],
     "description": (
         "The Ninth Bell is a turn based fantasy role playing game about a travelling choir whose songs are the last "
         "working magic in the kingdom. Lead four singers from the salt marshes to the royal city, choosing which "
         "villages to help along the way and which requests to refuse. Battles reward planning: each voice adds a "
         "note, and the right order creates powerful spells. Companions remember your decisions, argue by the "
         "campfire and may leave if you ignore them. Explore ruined temples, learn forgotten verses and uncover why "
         "the great bell has been silent for a century. Detailed pixel art and an original vocal soundtrack bring "
         "the long journey to life.")},
    {"genres": ["Racing", "Sports"],
     "tags": ["Racing", "Driving", "Arcade", "Multiplayer", "3D", "Fast-Paced", "Competitive", "Sports",
              "Local Multiplayer"],
     "description": (
         "Gravel Kings is an arcade racing game about homemade cars and very rough mountain roads. Build a vehicle "
         "from salvaged parts, choose tyres and engines that suit the weather, and race through forests, quarries and "
         "snowy passes. Drifting fills a boost meter, but pushing too hard breaks parts that you must repair between "
         "events. Compete in a season against rival crews, or challenge friends in split screen and online races. "
         "Every track has shortcuts that reward players who learn its corners. Simple controls make the first race "
         "easy to enjoy, while careful tuning and clean driving separate the fastest drivers from everyone else on "
         "the leaderboard.")},
]


def random_concept(info):
    """Return one random set of form values, using only labels the model knows."""
    theme = random.choice(THEMES)
    tags = [t for t in theme["tags"] if t in info["tags"]]
    languages = random.randint(1, 12)
    extra = [c for c in ["Multi-player", "Full controller support", "Partial Controller Support"]
             if c in info["categories"]]
    return {
        "description": theme["description"],
        "genres": [g for g in theme["genres"] if g in info["genres"]],
        "tags": random.sample(tags, random.randint(info["min_tags"], len(tags))),
        "categories": ["Single-player"] + random.sample(extra, random.randint(0, 1)),
        "price": random.choice([0.0, 2.99, 4.99, 9.99, 14.99, 19.99, 29.99]),
        "achievements": random.choice([0, 10, 20, 30, 50]),
        "languages": languages,
        "audio_languages": random.randint(0, min(languages, 2)),
        "age": 0,
        "windows": True,
        "mac": random.random() < 0.3,
        "linux": random.random() < 0.2,
    }
