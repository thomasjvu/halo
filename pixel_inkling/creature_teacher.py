"""Creature training data: an image model draws, trace_art turns each picture into PixelCanvas code.

python -m pixel_inkling.creature_teacher --out ../creature_data --count 700
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures as cf
import io
import json
import random
import re
import threading
import time
from pathlib import Path

from PIL import Image

from pixel_inkling.canvas import execute_canvas_script
from pixel_inkling.canvas_prompts import build_canvas_sft_messages
from pixel_inkling.trace_art import trace

IMAGE_MODEL = "gpt-image-2.5-flare"
BANKS = Path(__file__).parent / "eval_banks"
# The image model allows 20 requests a minute.
REQUEST_INTERVAL_SECONDS = 3.5

ANIMALS = (
    "fox wolf bear tiger lion panther lynx cheetah leopard jaguar hyena jackal coyote raccoon otter beaver "
    "squirrel hedgehog porcupine skunk weasel ferret mole bat rabbit hare deer elk antelope gazelle goat ram "
    "sheep cow ox yak boar pig horse pony donkey zebra giraffe camel llama alpaca elephant moose sloth koala "
    "panda lemur monkey baboon chimpanzee meerkat mongoose armadillo anteater platypus wombat opossum "
    "frog toad salamander newt gecko iguana chameleon turtle tortoise crocodile alligator cobra python viper "
    "owl eagle hawk falcon raven crow parrot peacock flamingo swan goose duck rooster hen penguin puffin "
    "pelican heron stork woodpecker sparrow robin shark whale dolphin seal narwhal octopus squid jellyfish "
    "crab lobster seahorse stingray anglerfish koi goldfish snail beetle moth butterfly dragonfly bee spider "
    "mantis ladybug firefly cat kitten dog puppy corgi husky dalmatian bulldog hamster mouse rat chinchilla"
).split()
MONSTERS = (
    "dragon wyvern drake phoenix griffin hydra basilisk chimera manticore minotaur golem treant slime imp "
    "goblin orc troll ogre cyclops lich skeleton zombie wraith ghost banshee vampire werewolf mummy demon "
    "gargoyle kitsune yeti kraken leviathan serpent unicorn pegasus centaur harpy mermaid djinn elemental "
    "mimic myconid scarab behemoth colossus sphinx cerberus wendigo kirin tengu oni valkyrie reaper sorcerer"
).split()

COLORS = "crimson azure emerald golden violet amber silver ivory teal scarlet cobalt rose".split()
ANIMAL_DETAILS = (
    "with big bright eyes|wearing a red scarf|sitting proudly|mid leap|curled up and sleepy|wearing a tiny hat|"
    "with a leaf on its head|looking over its shoulder|standing alert|with fluffy fur|holding a flower|with a satchel"
).split("|")
MONSTER_DETAILS = (
    "with glowing eyes|breathing blue flame|with crystal horns|wrapped in vines|with tattered wings|holding a rune staff|"
    "wearing ancient armor|surrounded by floating embers|with a jeweled collar|coiled and ready to strike"
).split("|")
RANKS = "warlord guardian sovereign tyrant overlord champion matriarch patriarch colossus avatar".split()

STYLE = (
    "16-bit pixel art game sprite of {prompt}. SNES JRPG monster style, chunky pixels, bold dark outline, flat cel "
    "shading with at most 12 colors, bright readable colors with a rim light (no solid black masses), clear "
    "silhouette, expressive face, full body, centered, no ground, no text, transparent background."
)

request_slot = threading.Lock()


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def eval_subjects() -> set[str]:
    words: set[str] = set()
    for bank in BANKS.glob("fresh_*.jsonl"):
        for line in bank.read_text(encoding="utf-8").splitlines():
            if line.strip():
                words |= _words(json.loads(line)["subject"])
    return words


def prompts(count: int, seed: int = 7) -> list[tuple[str, int]]:
    """(prompt, canvas width) pairs that never mention a test subject."""
    rng = random.Random(seed)
    banned = eval_subjects()
    animals = [a for a in ANIMALS if a not in banned]
    monsters = [m for m in MONSTERS if m not in banned]
    found: dict[str, int] = {}
    for i in range(count * 20):
        if len(found) >= count:
            break
        kind = i % 3
        color = rng.choice(COLORS)
        if kind == 0:
            subject = animals[(i // 3) % len(animals)]
            text, width = f"a {color} {subject} {rng.choice(ANIMAL_DETAILS)}", 64
        elif kind == 1:
            subject = monsters[(i // 3) % len(monsters)]
            text, width = f"a {color} {subject} {rng.choice(MONSTER_DETAILS)}", 64
        else:
            subject = (animals + monsters)[rng.randrange(len(animals) + len(monsters))]
            text, width = f"a colossal {color} {subject} {rng.choice(RANKS)} {rng.choice(MONSTER_DETAILS)}", 128
        if not _words(text) & banned:
            found.setdefault(text, width)
    return list(found.items())


def build_row(client, out: Path, number: int, prompt: str, width: int) -> dict:
    picture = out / "refs" / f"creature_{number:04d}.png"
    if not picture.exists():
        with request_slot:
            time.sleep(REQUEST_INTERVAL_SECONDS)
        response = client.images.generate(
            model=IMAGE_MODEL,
            prompt=STYLE.format(prompt=prompt),
            size="1024x1024",
            background="transparent",
            quality="medium",
        )
        image = Image.open(io.BytesIO(base64.b64decode(response.data[0].b64_json)))
        image.convert("RGBA").resize((512, 512), Image.LANCZOS).save(picture)
    code = trace(Image.open(picture), size=64, scale=width // 64)
    result = execute_canvas_script(code, width=width, height=width)
    if not result.ok:
        raise ValueError(result.error)
    result.image.save(out / "renders" / picture.name)
    return {
        "id": f"creature_{number:04d}",
        "task": "static",
        "prompt": prompt,
        "width": width,
        "height": width,
        "transparent": True,
        "category": "boss" if width == 128 else "creature",
        "teacher_model": IMAGE_MODEL,
        "messages": build_canvas_sft_messages(prompt, code, width, width, True),
    }


def main() -> None:
    from openai import OpenAI  # noqa: PLC0415

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=700)
    parser.add_argument("--concurrency", type=int, default=8)
    args = parser.parse_args()
    (args.out / "refs").mkdir(parents=True, exist_ok=True)
    (args.out / "renders").mkdir(exist_ok=True)
    client = OpenAI(timeout=300, max_retries=6)

    rows, failed = [], 0
    with cf.ThreadPoolExecutor(args.concurrency) as pool:
        jobs = [pool.submit(build_row, client, args.out, i, p, w) for i, (p, w) in enumerate(prompts(args.count))]
        for done, job in enumerate(cf.as_completed(jobs), 1):
            try:
                rows.append(job.result())
            except Exception as error:  # one bad picture must not stop the run
                failed += 1
                print(f"skipped: {str(error)[:200]}", flush=True)
                if failed > 40:
                    raise
            if done % 25 == 0:
                print(f"{done}/{len(jobs)} done, {failed} skipped", flush=True)
    rows.sort(key=lambda row: row["id"])
    target = args.out / "train_creatures.jsonl"
    target.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(f"wrote {len(rows)} rows to {target}", flush=True)


if __name__ == "__main__":
    main()
