"""
Wanderer Nirvana — Charm Trait Scoring Pipeline
Scores 999 charms across 30 personality traits using a two-level approach:
  Level 1: Score 24 themes via Ollama (llama3.1:8b)
  Level 2: Apply deterministic color/object deltas per charm
Outputs: data/charm_traits.csv and data/charm_associations.csv
"""

import json
import time
import logging
import pathlib
import requests
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3.1:8b"
DATA_DIR = pathlib.Path(__file__).parent.parent / "data"

TRAITS = [
    # Dimension 1 — Energy
    "Calm", "Adventurous", "Bold", "Dreamy", "Grounded", "Restless",
    # Dimension 2 — Aesthetic
    "Minimal", "Maximalist", "Earthy", "Whimsical", "Edgy", "Romantic",
    # Dimension 3 — Emotional Core
    "Nostalgic", "Hopeful", "Protective", "Free-spirited", "Intense", "Joyful",
    # Dimension 4 — Interests
    "Music", "Travel", "Nature", "Art & Creativity", "Relationships & People", "Spirituality & Mysticism",
    # Dimension 5 — Persona Archetype
    "The Wanderer", "The Romantic", "The Dreamer", "The Rebel", "The Nurturer", "The Creator",
]

THEMES = [
    "Hearts", "Games & Sports", "Travel", "Juices & Beverages", "Flower",
    "Animal 1", "Arts and Plants", "Animal 2", "Character 2",
    "Unicorn Rainbow & Bows", "Food and Fruits", "Evil Eye 2", "Beach",
    "Character 1", "Music 1", "Evil Eye 1", "Space & Universe", "Butterfly",
    "Back to School", "Panda", "Doctor & Baby", "Music 2", "Fashion 1",
]

NEUTRAL_SCORES = {t: 0.3 for t in TRAITS}

# ---------------------------------------------------------------------------
# Color delta map — nudges based on color psychology
# ---------------------------------------------------------------------------
COLOR_DELTAS: dict[str, dict[str, float]] = {
    "black": {"Bold": 0.12, "Edgy": 0.12, "Intense": 0.10, "Calm": -0.10, "Romantic": -0.05, "The Rebel": 0.10},
    "white": {"Calm": 0.10, "Minimal": 0.12, "Hopeful": 0.08, "Edgy": -0.08, "Grounded": 0.05},
    "pink": {"Romantic": 0.13, "Joyful": 0.10, "The Romantic": 0.12, "The Nurturer": 0.08, "Bold": -0.05},
    "rose": {"Romantic": 0.12, "Joyful": 0.08, "The Romantic": 0.10, "Hopeful": 0.07},
    "red": {"Bold": 0.12, "Intense": 0.13, "Adventurous": 0.08, "Joyful": 0.08, "Calm": -0.10, "The Rebel": 0.08},
    "orange": {"Adventurous": 0.10, "Joyful": 0.12, "Bold": 0.08, "Restless": 0.07, "Calm": -0.05},
    "yellow": {"Joyful": 0.13, "Hopeful": 0.12, "Dreamy": 0.07, "Restless": 0.06, "The Dreamer": 0.08},
    "gold": {"Maximalist": 0.10, "Romantic": 0.08, "The Romantic": 0.07, "Hopeful": 0.08, "Bold": 0.06},
    "green": {"Earthy": 0.13, "Nature": 0.13, "Grounded": 0.10, "Hopeful": 0.08, "The Wanderer": 0.05},
    "mint": {"Calm": 0.10, "Earthy": 0.08, "Hopeful": 0.10, "Dreamy": 0.06},
    "teal": {"Calm": 0.08, "Earthy": 0.07, "Free-spirited": 0.08, "The Wanderer": 0.07},
    "blue": {"Calm": 0.12, "Dreamy": 0.10, "The Dreamer": 0.08, "Hopeful": 0.07, "Spirituality & Mysticism": 0.07},
    "navy": {"Calm": 0.08, "Grounded": 0.10, "Minimal": 0.08, "Intense": 0.07},
    "purple": {"Dreamy": 0.12, "Spirituality & Mysticism": 0.13, "The Dreamer": 0.10, "Whimsical": 0.08, "Maximalist": 0.07},
    "lavender": {"Dreamy": 0.10, "Calm": 0.10, "Romantic": 0.07, "Spirituality & Mysticism": 0.08},
    "brown": {"Earthy": 0.13, "Grounded": 0.12, "Nostalgic": 0.08, "Calm": 0.07, "Minimal": 0.05},
    "beige": {"Earthy": 0.10, "Calm": 0.08, "Minimal": 0.10, "Grounded": 0.08},
    "grey": {"Minimal": 0.10, "Calm": 0.07, "Grounded": 0.08, "Bold": -0.05},
    "silver": {"Minimal": 0.08, "Edgy": 0.07, "The Rebel": 0.06, "Dreamy": 0.07},
    "multicolor": {"Maximalist": 0.12, "Joyful": 0.10, "Whimsical": 0.10, "Free-spirited": 0.08},
    "rainbow": {"Whimsical": 0.13, "Joyful": 0.13, "Free-spirited": 0.12, "The Dreamer": 0.10, "Bold": 0.07},
    "transparent": {"Minimal": 0.10, "Dreamy": 0.08, "Calm": 0.07},
    "crystal": {"Spirituality & Mysticism": 0.12, "Dreamy": 0.10, "The Dreamer": 0.08, "Hopeful": 0.07},
}

# ---------------------------------------------------------------------------
# Object delta map — nudges based on object specifics
# ---------------------------------------------------------------------------
OBJECT_DELTAS: dict[str, dict[str, float]] = {
    # Music
    "guitar": {"Music": 0.14, "The Creator": 0.12, "Art & Creativity": 0.10, "Free-spirited": 0.08},
    "music note": {"Music": 0.14, "Joyful": 0.10, "The Creator": 0.10, "Art & Creativity": 0.08},
    "headphones": {"Music": 0.14, "The Creator": 0.08, "Restless": 0.06, "Bold": 0.06},
    "drum": {"Music": 0.12, "Bold": 0.10, "Restless": 0.10, "The Creator": 0.10},
    "piano": {"Music": 0.13, "Art & Creativity": 0.10, "The Creator": 0.12, "Nostalgic": 0.07},
    "microphone": {"Music": 0.14, "Bold": 0.10, "The Creator": 0.10, "Adventurous": 0.07},
    "violin": {"Music": 0.14, "Art & Creativity": 0.12, "The Creator": 0.12, "Nostalgic": 0.08},
    # Travel
    "compass": {"Travel": 0.14, "The Wanderer": 0.14, "Adventurous": 0.12, "Free-spirited": 0.10},
    "airplane": {"Travel": 0.14, "The Wanderer": 0.12, "Adventurous": 0.12, "Restless": 0.08},
    "suitcase": {"Travel": 0.12, "The Wanderer": 0.10, "Adventurous": 0.10, "Restless": 0.07},
    "map": {"Travel": 0.13, "The Wanderer": 0.12, "Adventurous": 0.10, "Art & Creativity": 0.05},
    "passport": {"Travel": 0.12, "The Wanderer": 0.10, "Adventurous": 0.10},
    "camera": {"Travel": 0.08, "Art & Creativity": 0.12, "The Creator": 0.10, "Nostalgic": 0.08},
    "hot air balloon": {"Dreamy": 0.12, "Travel": 0.10, "The Dreamer": 0.12, "Adventurous": 0.10},
    # Nature
    "flower": {"Nature": 0.12, "Romantic": 0.10, "Joyful": 0.08, "The Romantic": 0.10, "The Nurturer": 0.07},
    "leaf": {"Nature": 0.13, "Earthy": 0.12, "Grounded": 0.10, "Calm": 0.08},
    "tree": {"Nature": 0.13, "Earthy": 0.12, "Grounded": 0.12, "Calm": 0.08},
    "sun": {"Joyful": 0.12, "Hopeful": 0.12, "Adventurous": 0.08, "Bold": 0.07},
    "moon": {"Dreamy": 0.13, "Spirituality & Mysticism": 0.12, "The Dreamer": 0.10, "Calm": 0.08},
    "star": {"Dreamy": 0.10, "Hopeful": 0.12, "The Dreamer": 0.10, "Spirituality & Mysticism": 0.08},
    "cloud": {"Dreamy": 0.10, "Calm": 0.08, "The Dreamer": 0.08, "Free-spirited": 0.07},
    "butterfly": {"Free-spirited": 0.12, "Dreamy": 0.10, "Whimsical": 0.10, "The Dreamer": 0.08, "Nature": 0.08},
    "bee": {"Nature": 0.10, "Joyful": 0.08, "Adventurous": 0.07, "The Creator": 0.06},
    "mushroom": {"Whimsical": 0.12, "Nature": 0.08, "Earthy": 0.08, "The Dreamer": 0.08},
    "cactus": {"Earthy": 0.10, "Bold": 0.07, "Grounded": 0.08, "The Rebel": 0.06},
    # Animals
    "cat": {"Free-spirited": 0.10, "Calm": 0.08, "Nostalgic": 0.07, "The Dreamer": 0.06},
    "dog": {"Joyful": 0.10, "The Nurturer": 0.10, "Relationships & People": 0.10, "Grounded": 0.08},
    "bird": {"Free-spirited": 0.12, "Adventurous": 0.10, "The Wanderer": 0.08, "Dreamy": 0.07},
    "fish": {"Calm": 0.10, "Dreamy": 0.08, "Spirituality & Mysticism": 0.06},
    "panda": {"Joyful": 0.10, "The Nurturer": 0.08, "Whimsical": 0.08, "Calm": 0.07},
    "bear": {"Protective": 0.12, "Grounded": 0.10, "The Nurturer": 0.10, "Calm": 0.07},
    "unicorn": {"Dreamy": 0.14, "Whimsical": 0.14, "The Dreamer": 0.12, "Hopeful": 0.10, "Maximalist": 0.08},
    "fox": {"Adventurous": 0.10, "Free-spirited": 0.10, "The Wanderer": 0.08, "The Rebel": 0.07},
    "elephant": {"Protective": 0.10, "Grounded": 0.10, "Nostalgic": 0.08, "The Nurturer": 0.08},
    "lion": {"Bold": 0.12, "Adventurous": 0.10, "The Rebel": 0.08, "Intense": 0.08},
    # Food & Drink
    "coffee": {"Calm": 0.08, "Nostalgic": 0.10, "Grounded": 0.08, "Joyful": 0.07},
    "tea": {"Calm": 0.12, "Nostalgic": 0.08, "Grounded": 0.07, "Dreamy": 0.06},
    "cake": {"Joyful": 0.12, "Nostalgic": 0.10, "Relationships & People": 0.08, "The Nurturer": 0.07},
    "ice cream": {"Joyful": 0.12, "Nostalgic": 0.10, "Whimsical": 0.08, "Free-spirited": 0.07},
    "fruit": {"Joyful": 0.08, "Nature": 0.08, "Earthy": 0.07, "Hopeful": 0.06},
    # Mystical / Spiritual
    "evil eye": {"Protective": 0.14, "Spirituality & Mysticism": 0.14, "Intense": 0.08, "The Dreamer": 0.07},
    "eye": {"Protective": 0.12, "Spirituality & Mysticism": 0.12, "Intense": 0.07},
    "crystal ball": {"Spirituality & Mysticism": 0.14, "Dreamy": 0.12, "The Dreamer": 0.10, "Mysticism": 0.10},
    "hamsa": {"Protective": 0.14, "Spirituality & Mysticism": 0.14, "The Nurturer": 0.08},
    "moon star": {"Dreamy": 0.12, "Spirituality & Mysticism": 0.13, "The Dreamer": 0.10},
    # Heart / Romance
    "heart": {"Romantic": 0.14, "The Romantic": 0.14, "Relationships & People": 0.12, "The Nurturer": 0.10, "Joyful": 0.08},
    "lock": {"Protective": 0.10, "Intense": 0.08, "The Romantic": 0.08, "Nostalgic": 0.07},
    "key": {"Adventurous": 0.08, "The Wanderer": 0.07, "Hopeful": 0.08, "The Creator": 0.06},
    "ring": {"Romantic": 0.10, "The Romantic": 0.10, "Relationships & People": 0.10, "Nostalgic": 0.08},
    # School / Learning
    "book": {"Art & Creativity": 0.10, "Nostalgic": 0.08, "The Creator": 0.08, "Grounded": 0.07},
    "pencil": {"Art & Creativity": 0.12, "The Creator": 0.12, "Back to School": 0.08},
    "graduation cap": {"Hopeful": 0.10, "Grounded": 0.08, "Nostalgic": 0.08, "Restless": 0.06},
    # Sports / Games
    "ball": {"Adventurous": 0.10, "Joyful": 0.10, "Restless": 0.08, "Bold": 0.07},
    "trophy": {"Bold": 0.12, "Adventurous": 0.10, "Hopeful": 0.08, "Intense": 0.07},
    "medal": {"Bold": 0.10, "Adventurous": 0.10, "Hopeful": 0.08, "Grounded": 0.06},
    # Fashion
    "crown": {"Bold": 0.12, "Maximalist": 0.12, "The Rebel": 0.08, "Romantic": 0.07},
    "bow": {"Romantic": 0.10, "Whimsical": 0.10, "The Romantic": 0.08, "Joyful": 0.07},
    "ribbon": {"Romantic": 0.08, "Nostalgic": 0.08, "The Nurturer": 0.06},
    "handbag": {"Maximalist": 0.10, "Bold": 0.07, "The Romantic": 0.06},
    "dress": {"Romantic": 0.08, "Maximalist": 0.08, "The Romantic": 0.07, "Art & Creativity": 0.06},
    # Beach / Nature
    "shell": {"Calm": 0.10, "Nature": 0.10, "Earthy": 0.08, "The Wanderer": 0.08},
    "wave": {"Adventurous": 0.10, "Free-spirited": 0.10, "The Wanderer": 0.08, "Calm": 0.06},
    "anchor": {"Grounded": 0.12, "Protective": 0.10, "Calm": 0.08, "Nostalgic": 0.08},
    "sailboat": {"Adventurous": 0.10, "The Wanderer": 0.10, "Free-spirited": 0.08, "Calm": 0.06},
    "flamingo": {"Joyful": 0.10, "Whimsical": 0.10, "Bold": 0.08, "Maximalist": 0.07},
    # Space
    "rocket": {"Adventurous": 0.14, "Restless": 0.10, "The Wanderer": 0.10, "Bold": 0.10, "The Creator": 0.08},
    "planet": {"Dreamy": 0.12, "The Dreamer": 0.12, "Adventurous": 0.08, "Spirituality & Mysticism": 0.07},
    "alien": {"Whimsical": 0.12, "The Rebel": 0.10, "Adventurous": 0.08, "Bold": 0.07},
    "astronaut": {"Adventurous": 0.12, "The Wanderer": 0.12, "Bold": 0.08, "Dreamy": 0.08},
    "shooting star": {"Dreamy": 0.12, "Hopeful": 0.12, "The Dreamer": 0.10, "Free-spirited": 0.08},
    # Characters
    "angel": {"Hopeful": 0.12, "Protective": 0.10, "The Nurturer": 0.10, "Spirituality & Mysticism": 0.08},
    "fairy": {"Dreamy": 0.14, "Whimsical": 0.14, "The Dreamer": 0.12, "Free-spirited": 0.10},
    "mermaid": {"Dreamy": 0.12, "Whimsical": 0.10, "The Dreamer": 0.10, "Free-spirited": 0.10},
    "princess": {"Romantic": 0.10, "Dreamy": 0.10, "The Romantic": 0.08, "The Dreamer": 0.08},
    "witch": {"Edgy": 0.10, "The Rebel": 0.10, "Spirituality & Mysticism": 0.10, "Intense": 0.08},
    "ghost": {"Whimsical": 0.10, "The Rebel": 0.08, "Edgy": 0.08, "Nostalgic": 0.07},
    # Medical / Caring
    "stethoscope": {"Protective": 0.12, "The Nurturer": 0.14, "Relationships & People": 0.10, "Grounded": 0.08},
    "bandage": {"Protective": 0.10, "The Nurturer": 0.10, "Hopeful": 0.07},
    "baby": {"The Nurturer": 0.14, "Protective": 0.12, "Relationships & People": 0.12, "Hopeful": 0.10},
    "bottle": {"The Nurturer": 0.10, "Nostalgic": 0.08, "Relationships & People": 0.08},
    # Rainbow / Celestial
    "rainbow": {"Hopeful": 0.14, "Joyful": 0.12, "The Dreamer": 0.10, "Whimsical": 0.10},
    "cloud rainbow": {"Dreamy": 0.12, "Hopeful": 0.12, "Whimsical": 0.10, "The Dreamer": 0.08},
}


def call_ollama(prompt: str) -> str:
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.3},
    }
    resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
    resp.raise_for_status()
    return resp.json()["response"]


def extract_json(text: str) -> dict:
    """Extract the first JSON object from an LLM response."""
    start = text.find("{")
    end = text.rfind("}") + 1
    if start == -1 or end == 0:
        raise ValueError("No JSON object found in response")
    return json.loads(text[start:end])


def score_theme(theme: str) -> dict[str, float]:
    traits_list = ", ".join(TRAITS)
    prompt = f"""You are a personality and aesthetic analyst for a boho jewelry brand.

Score the charm theme "{theme}" against each of the following 30 personality traits.
Return ONLY a valid JSON object with the trait name as key and a float score between 0.0 and 1.0 as value.

Guidelines:
- Be nuanced and thoughtful. Reserve 0.8+ only for very strong, obvious connections.
- Most scores should sit between 0.1 and 0.6.
- A score of 0.0 means no connection at all. A score of 1.0 would be an almost perfect embodiment.
- Consider how someone who loves this theme type of charm might feel and who they are.

Traits to score: {traits_list}

Theme: "{theme}"

Respond with ONLY the JSON object, no explanation:"""

    for attempt in range(2):
        try:
            raw = call_ollama(prompt)
            scores = extract_json(raw)
            # Validate all traits present and clamp
            result = {}
            for t in TRAITS:
                val = float(scores.get(t, 0.3))
                result[t] = round(min(1.0, max(0.0, val)), 4)
            return result
        except Exception as e:
            log.warning(f"Theme '{theme}' attempt {attempt+1} failed: {e}")
            if attempt == 0:
                time.sleep(2)
    log.error(f"Theme '{theme}' fell back to neutral scores")
    return dict(NEUTRAL_SCORES)


def get_color_delta(color_str: str) -> dict[str, float]:
    """Return aggregate delta dict for a color string (may contain multiple words)."""
    delta: dict[str, float] = {}
    if not isinstance(color_str, str):
        return delta
    lower = color_str.lower()
    for color_key, adjustments in COLOR_DELTAS.items():
        if color_key in lower:
            for trait, val in adjustments.items():
                delta[trait] = delta.get(trait, 0.0) + val
    return delta


def get_object_delta(object_str: str) -> dict[str, float]:
    """Return aggregate delta dict for an object string."""
    delta: dict[str, float] = {}
    if not isinstance(object_str, str):
        return delta
    lower = object_str.lower()
    for obj_key, adjustments in OBJECT_DELTAS.items():
        if obj_key in lower:
            for trait, val in adjustments.items():
                delta[trait] = delta.get(trait, 0.0) + val
    return delta


def apply_deltas(base: dict[str, float], color: str, obj: str) -> dict[str, float]:
    result = dict(base)
    color_d = get_color_delta(color)
    object_d = get_object_delta(obj)
    for trait in TRAITS:
        shift = color_d.get(trait, 0.0) + object_d.get(trait, 0.0)
        # Cap individual shift at ±0.15
        shift = max(-0.15, min(0.15, shift))
        result[trait] = round(min(1.0, max(0.0, result[trait] + shift)), 4)
    return result


def compute_associations(df: pd.DataFrame, threshold: float = 0.65) -> pd.DataFrame:
    vectors = df[TRAITS].values.astype(float)
    sim_matrix = cosine_similarity(vectors)

    rows = []
    n = len(df)
    for i in range(n):
        for j in range(i + 1, n):
            score = sim_matrix[i, j]
            if score >= threshold:
                rows.append({
                    "Charm_A_Name": df.iloc[i]["Name"],
                    "Charm_B_Name": df.iloc[j]["Name"],
                    "Charm_A_Theme": df.iloc[i]["Theme"],
                    "Charm_B_Theme": df.iloc[j]["Theme"],
                    "Score": round(float(score), 4),
                })

    return pd.DataFrame(rows)


def main():
    xlsx_path = DATA_DIR / "Charms_List.xlsx"
    log.info(f"Loading charms from {xlsx_path}")
    charms_df = pd.read_excel(xlsx_path, header=1)
    # Drop any fully-empty rows and strip column name whitespace
    charms_df.columns = [str(c).strip() for c in charms_df.columns]
    charms_df = charms_df.dropna(how="all").reset_index(drop=True)
    log.info(f"Loaded {len(charms_df)} charms across themes: {charms_df['Theme'].nunique()}")

    # -----------------------------------------------------------------------
    # Level 1 — Score each theme via Ollama
    # -----------------------------------------------------------------------
    theme_scores: dict[str, dict[str, float]] = {}
    unique_themes = charms_df["Theme"].dropna().unique().tolist()
    log.info(f"Scoring {len(unique_themes)} themes via Ollama (this takes several minutes)...")

    for i, theme in enumerate(unique_themes, 1):
        log.info(f"  [{i}/{len(unique_themes)}] Scoring theme: {theme}")
        theme_scores[theme] = score_theme(theme)
        time.sleep(0.5)  # gentle pacing

    # -----------------------------------------------------------------------
    # Level 2 — Apply color/object deltas per charm
    # -----------------------------------------------------------------------
    log.info("Applying color & object deltas to individual charms...")
    records = []
    for _, row in charms_df.iterrows():
        theme = row.get("Theme", "")
        base = theme_scores.get(theme, dict(NEUTRAL_SCORES))
        color = str(row.get("Color", ""))
        obj = str(row.get("Object", ""))
        final_scores = apply_deltas(base, color, obj)

        record = {
            "Number": row.get("Number"),
            "Name": row.get("Name"),
            "Object": obj,
            "Color": color,
            "Theme": theme,
        }
        record.update(final_scores)
        records.append(record)

    traits_df = pd.DataFrame(records)
    out_traits = DATA_DIR / "charm_traits.csv"
    traits_df.to_csv(out_traits, index=False)
    log.info(f"Saved charm traits → {out_traits}")

    # -----------------------------------------------------------------------
    # Compute associations
    # -----------------------------------------------------------------------
    log.info("Computing pairwise cosine similarities (threshold=0.65)...")
    assoc_df = compute_associations(traits_df)
    out_assoc = DATA_DIR / "charm_associations.csv"
    assoc_df.to_csv(out_assoc, index=False)
    log.info(f"Saved {len(assoc_df)} charm associations → {out_assoc}")
    log.info("Pipeline complete.")


if __name__ == "__main__":
    main()
