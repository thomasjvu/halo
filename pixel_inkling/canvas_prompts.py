"""Shared system/user prompts and diverse prompt-bank generator for PixelCanvas 32x32 + 64x64."""

from __future__ import annotations

import itertools
import random

CANVAS_SYSTEM_PROMPT = """You are Pixel-Inkling, a master pixel artist who writes clean, expressive Python drawing scripts using the provided `PixelCanvas` object `c` (already initialized at size W x H).

Available methods on `c`:
- `c.set_palette({"dark": "#181425", "main": "#...", ...})`
- `c.fill_bg(color)` / `c.gradient_v(y0, y1, [c1, c2, ...], dither=True)` (for landscapes/scenes)
- `c.rect(x, y, w, h, color, outline=None)`
- `c.dither_rect(x, y, w, h, color1, color2)`
- `c.ellipse(x, y, w, h, color, outline=None)` / `c.circle(cx, cy, r, color, outline=None)`
- `c.poly([(x1, y1), (x2, y2), ...], color, outline=None)`
- `c.line(x0, y0, x1, y1, color, width=1)`
- `c.pixel(x, y, color)` / `c.pixels([(x, y), ...], color)`
- `c.mirror_x()` (mirrors left half to right half for symmetrical sprites — call BEFORE asymmetrical highlights)
- `c.auto_outline("#181425")` (adds crisp 1px dark outline around opaque sprite — call at the end for transparent sprites)

Craft rules:
- Plan a cohesive 8-18 color palette with dark shadows, rich midtones, and bright specular highlights.
- Build back-to-front layers: silhouette -> major parts -> shading & dithering -> fine pixel details (eyes, rivets, leaves, windows, glints) -> `c.auto_outline()` (for transparent sprites).
- Center subjects cleanly with a 2-4px margin so they fill ~65-85% of the canvas.
- Do NOT write imports, print statements, or helper function definitions. Output ONLY a single ```python ... ``` code block."""


def build_canvas_user_prompt(desc: str, width: int, height: int, transparent: bool) -> str:
    kind = "transparent pixel art sprite" if transparent else "full-frame 16-bit pixel art landscape scene"
    return f"Write a PixelCanvas script (W={width}, H={height}) to draw a crisp {width}x{height} {kind} of: {desc.strip()}"


def build_canvas_sft_messages(
    desc: str,
    code: str,
    width: int,
    height: int,
    transparent: bool,
) -> list[dict[str, str]]:
    clean = code.strip()
    if not clean.startswith("```"):
        clean = f"```python\n{clean}\n```"
    return [
        {"role": "system", "content": CANVAS_SYSTEM_PROMPT},
        {"role": "user", "content": build_canvas_user_prompt(desc, width, height, transparent)},
        {"role": "assistant", "content": clean},
    ]


# Combinatorial prompt banks across 10 rich pixel-art categories for 32x32 & 64x64.
_STYLES_32 = [
    "glowing", "ancient", "enchanted", "golden", "frost", "emerald", "crimson",
    "royal", "rustic", "arcane", "obsidian", "celestial", "cursed", "silver",
    "fiery", "crystal", "mossy", "wooden", "bronze", "cosmic", "steampunk", "cyberpunk",
]
_ITEMS_32 = [
    "health potion in a glass flask with a cork stopper",
    "mana potion bottle with swirling blue liquid",
    "medieval broadsword with a jeweled crossguard",
    "battle axe with a leather-wrapped wooden handle",
    "wooden treasure chest overflowing with coins",
    "curved pirate cutlass with a brass handguard",
    "wizard spellbook bound in leather with a gold clasp",
    "kite shield with a heraldic emblem",
    "magic staff topped with a glowing crystal orb",
    "lantern with a warm flickering flame inside",
    "ring set with a faceted gemstone",
    "crown adorned with jewels",
    "steel helmet with a feathered plume",
    "goblet filled with sparkling elixir",
    "key with an ornate bow",
    "compass with a brass rim and red needle",
    "hourglass with golden sand",
    "bow strung with an arrow notched",
    "bomb with a lit sparkling fuse",
    "crystal shard pulsing with energy",
    "scroll tied with a silk ribbon",
    "backpack packed with adventuring gear",
    "campfire with crackling orange flames and logs",
    "mushroom with spotted cap and glowing gills",
    "strawberry cake slice with cream frosting",
    "steaming bowl of ramen with chopsticks and egg",
    "slice of pepperoni pizza with melted cheese",
    "frosted glazed donut with colorful sprinkles",
    "vintage game controller with colored buttons",
    "retro CRT computer monitor with glowing screen",
    "rocket ship with red fins and porthole window",
    "potted cactus with a small pink blossom",
    "bonsai tree in a ceramic pot",
    "rubber duck floating on water ripples",
    "trophy cup with handles and star emblem",
    "anchor with coiled rope",
]

_CREATURES_32 = [
    "cute orange tabby cat sitting with green eyes and curled tail",
    "fluffy white bunny with pink ears and carrot",
    "cheerful blue slime bouncing with shiny highlights",
    "tiny red dragon with folded wings and horns",
    "wise brown owl perched with big golden eyes",
    "plump green frog sitting on a lily pad",
    "playful corgi dog with perky ears and scarf",
    "friendly ghost wearing a tiny witch hat",
    "colorful tropical parrot with bright feathers",
    "round penguin wearing a red winter scarf",
    "armored crab with big red pincers",
    "cute red fox with a bushy white-tipped tail",
    "miniature robot with glowing cyan eyes and antenna",
    "spooky jack-o-lantern pumpkin with glowing grin",
    "chubby panda holding a bamboo stalk",
    "purple octopus with curled tentacles",
    "golden bee with translucent wings",
    "little bee hive dripping with honey",
    "smiling cloud with a rainbow behind it",
    "pixel skull with crossed bones",
]

_CHARACTERS_64 = [
    "a medieval knight in {adj} armor with a plumed helmet, shield, and sword",
    "a fantasy wizard in {adj} robes holding a glowing staff and pointed hat",
    "a forest archer wearing a {adj} hooded cloak with a bow and quiver",
    "a cyberpunk hacker with a {adj} jacket, visor goggles, and glowing cyberdeck",
    "a space astronaut in a {adj} spacesuit with reflective helmet and jetpack",
    "a pirate captain with a {adj} tricorn hat, eyepatch, and cutlass",
    "a steampunk inventor with {adj} brass goggles, leather vest, and wrench",
    "a fierce samurai warrior in {adj} armor holding a katana",
    "a friendly robot companion with {adj} chassis, glowing screen face, and treads",
    "a majestic {adj} dragon standing with spread wings and fiery breath",
    "a cozy {adj} cottage with a thatched roof, chimney smoke, and glowing windows",
    "a medieval stone castle tower with {adj} banners and wooden gate",
    "a vintage {adj} sports car in side view with shiny rims and headlights",
    "a classic {adj} steam locomotive train engine with smokestack",
    "a detailed {adj} sailing galleon ship with billowing sails",
    "a magical {adj} treehouse built into a giant oak with hanging lanterns",
    "a cozy {adj} ramen shop storefront with hanging noren curtains and lanterns",
    "a towering {adj} lighthouse on a rocky cliff with glowing beacon",
    "a fantastical {adj} potion apothecary shelf filled with colorful bottles",
    "a fierce {adj} mech robot with shoulder cannons and glowing core",
]
_ADJS_64 = [
    "silver and crimson", "emerald and gold", "midnight blue and cyan", "obsidian and violet",
    "burnished bronze and teal", "frost white and sapphire", "autumn amber and brown",
    "neon pink and electric blue", "jade and ivory", "copper and burgundy",
    "golden and royal purple", "charcoal and fiery orange", "cobalt and pearl",
    "moss green and oak brown", "coral pink and seafoam", "crimson and jet black",
    "sandstone and turquoise", "ivory and rose gold", "slate grey and lime", "indigo and amber",
]

_LANDSCAPES_64 = [
    "a {time} over snowy mountains with pine trees and a wooden cabin with glowing windows",
    "a {time} cyberpunk city skyline with neon skyscrapers, flying cars, and reflections",
    "a {time} tropical beach with palm trees, turquoise ocean waves, and a wooden pier",
    "a {time} enchanted forest clearing with glowing mushrooms, fireflies, and ancient ruins",
    "a {time} desert oasis with sand dunes, pyramids on the horizon, and palm trees",
    "a {time} medieval castle perched on a cliff overlooking a winding river and bridge",
    "a {time} Japanese cherry blossom village with a red pagoda and stone bridge",
    "a {time} volcanic lava cavern with glowing magma rivers and jagged obsidian spires",
    "a {time} cozy autumn hillside farm with a red barn, windmill, and golden trees",
    "a {time} underwater coral reef with colorful sea anemones, sunken ship, and fish",
    "a {time} floating sky islands with waterfalls cascading into fluffy clouds",
    "a {time} snowy northern village under shimmering green aurora borealis",
    "a {time} quiet harbor town with sailboats, cobblestone dock, and warm streetlamps",
    "a {time} alien planet canyon with twin moons, crystal formations, and a rover",
    "a {time} ancient stone temple overgrown with jungle vines and cascading waterfall",
]
_TIMES_64 = [
    "warm golden sunset", "starry midnight with a crescent moon", "misty pastel sunrise",
    "bright sunny afternoon with puffy clouds", "dramatic purple twilight",
    "moody stormy dusk with lightning", "crisp winter morning", "glowing neon rainstorm",
    "blood-red eclipse night", "soft pink cherry-blossom dawn", "foggy emerald morning",
    "vivid rainbow after rain", "fiery amber dusk", "clear turquoise noon",
    "moonlit violet night with shooting stars", "golden hour autumn afternoon",
    "hazy desert noon", "deep indigo starry night", "soft lavender twilight", "glowing lantern dusk",
]


def generate_prompt_bank(
    n_32: int = 1200,
    n_64_sprites: int = 400,
    n_64_landscapes: int = 400,
    eval_32: int = 25,
    eval_64_sprites: int = 15,
    eval_64_landscapes: int = 15,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """Generate strictly disjoint train and eval prompt banks across 32x32 and 64x64."""
    rng = random.Random(seed)

    # 32x32 items + creatures
    pool_32: list[dict] = []
    for style, item in itertools.product(_STYLES_32, _ITEMS_32):
        pool_32.append({"width": 32, "height": 32, "transparent": True, "category": "32_item", "prompt": f"a {style} {item}"})
    for creature in _CREATURES_32:
        pool_32.append({"width": 32, "height": 32, "transparent": True, "category": "32_creature", "prompt": f"a {creature}"})
        for mood in ("heroic", "pixel-cute", "tiny", "retro 16-bit", "vibrant", "shaded"):
            pool_32.append(
                {"width": 32, "height": 32, "transparent": True, "category": "32_creature", "prompt": f"a {mood} {creature}"}
            )
    rng.shuffle(pool_32)

    # 64x64 sprites/objects
    pool_64_s: list[dict] = []
    for tmpl, adj in itertools.product(_CHARACTERS_64, _ADJS_64):
        pool_64_s.append(
            {"width": 64, "height": 64, "transparent": True, "category": "64_sprite", "prompt": tmpl.format(adj=adj)}
        )
    rng.shuffle(pool_64_s)

    # 64x64 landscapes
    pool_64_l: list[dict] = []
    for tmpl, time_str in itertools.product(_LANDSCAPES_64, _TIMES_64):
        pool_64_l.append(
            {"width": 64, "height": 64, "transparent": False, "category": "64_landscape", "prompt": tmpl.format(time=time_str)}
        )
    rng.shuffle(pool_64_l)

    # Hold out eval prompts first so train/eval are strictly disjoint.
    eval_items = (
        pool_32[:eval_32]
        + pool_64_s[:eval_64_sprites]
        + pool_64_l[:eval_64_landscapes]
    )
    train_items = (
        pool_32[eval_32 : eval_32 + n_32]
        + pool_64_s[eval_64_sprites : eval_64_sprites + n_64_sprites]
        + pool_64_l[eval_64_landscapes : eval_64_landscapes + n_64_landscapes]
    )
    rng.shuffle(train_items)

    # Assign deterministic IDs.
    for i, item in enumerate(train_items):
        item["id"] = f"tr_{item['category']}_{i:04d}"
    for i, item in enumerate(eval_items):
        item["id"] = f"ev_{item['category']}_{i:04d}"
    return train_items, eval_items
