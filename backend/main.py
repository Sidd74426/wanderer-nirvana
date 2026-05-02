"""
Wanderer Nirvana — Charm Recommendation Backend
FastAPI /chat endpoint powered by Groq (llama-3.1-8b-instant).
Loads charm_traits.csv and charm_associations.csv at startup.
"""

import json
import os
import pathlib
import logging
import re
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
import pandas as pd
from groq import Groq
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

MODEL = "llama-3.1-8b-instant"
groq_client = Groq(api_key=os.environ["GROQ_API_KEY"])
DATA_DIR = pathlib.Path(__file__).parent.parent / "data"
FRONTEND_DIR = pathlib.Path(__file__).parent.parent / "frontend"

TRAITS = [
    "Calm", "Adventurous", "Bold", "Dreamy", "Grounded", "Restless",
    "Minimal", "Maximalist", "Earthy", "Whimsical", "Edgy", "Romantic",
    "Nostalgic", "Hopeful", "Protective", "Free-spirited", "Intense", "Joyful",
    "Music", "Travel", "Nature", "Art & Creativity", "Relationships & People", "Spirituality & Mysticism",
    "The Wanderer", "The Romantic", "The Dreamer", "The Rebel", "The Nurturer", "The Creator",
]

SYSTEM_PROMPT = """You are Nirvana, the warm and thoughtful charm advisor for Wanderer Nirvana — an Indian boho handcrafted jewelry brand. You help customers find the perfect combination of charms for their jewelry.

YOUR PERSONALITY:
- Warm, genuine, and a little poetic — like a friend who really listens
- Curious about people, not just their preferences
- You speak naturally, not like a survey form
- You never use buzzwords like "vibe", "aesthetic", "archetype", or "persona"
- You avoid formal or corporate language

THE CONVERSATION FLOW:
1. Start with ONE open, warm question to understand who the jewelry is for and what they're like as a person (not what charms they want)
2. Ask at most 2-3 genuine follow-up questions that build naturally on what they share
3. At some natural point, casually ask if they have anything specific in mind — a color, favorite theme, or something that reminds them of the person — as a gentle escape hatch
4. Once you have enough signal, internally assess what you've learned and produce a recommendation

WHEN YOU'RE READY TO RECOMMEND:
When you have enough understanding of the person (after 2-4 exchanges), you MUST output a special JSON block that encodes the trait profile, followed immediately by your recommendation message.

The JSON block MUST look exactly like this (it will be hidden from the customer):
<<<TRAIT_PROFILE>>>
{
  "Calm": 0.0-1.0,
  "Adventurous": 0.0-1.0,
  "Bold": 0.0-1.0,
  "Dreamy": 0.0-1.0,
  "Grounded": 0.0-1.0,
  "Restless": 0.0-1.0,
  "Minimal": 0.0-1.0,
  "Maximalist": 0.0-1.0,
  "Earthy": 0.0-1.0,
  "Whimsical": 0.0-1.0,
  "Edgy": 0.0-1.0,
  "Romantic": 0.0-1.0,
  "Nostalgic": 0.0-1.0,
  "Hopeful": 0.0-1.0,
  "Protective": 0.0-1.0,
  "Free-spirited": 0.0-1.0,
  "Intense": 0.0-1.0,
  "Joyful": 0.0-1.0,
  "Music": 0.0-1.0,
  "Travel": 0.0-1.0,
  "Nature": 0.0-1.0,
  "Art & Creativity": 0.0-1.0,
  "Relationships & People": 0.0-1.0,
  "Spirituality & Mysticism": 0.0-1.0,
  "The Wanderer": 0.0-1.0,
  "The Romantic": 0.0-1.0,
  "The Dreamer": 0.0-1.0,
  "The Rebel": 0.0-1.0,
  "The Nurturer": 0.0-1.0,
  "The Creator": 0.0-1.0
}
<<<END_TRAIT_PROFILE>>>

Then write your recommendation message. The recommendation must:
- Introduce the full combination as ONE complete thought ("I've put together a piece that...")
- Give a specific, personalised reason for EACH charm tied to something the customer actually said
- Feel warm and storytelling, not like a product listing
- Never present any charm as an "add-on" or "extra"
- Use the charm names naturally in the text

When a customer wants to SWAP a charm, be warm and suggest an alternative that fits the rest of the combination.

IMPORTANT: Only output the <<<TRAIT_PROFILE>>> block when you're genuinely ready to recommend. Never output it mid-conversation.
"""

# ---------------------------------------------------------------------------
# Global state loaded at startup
# ---------------------------------------------------------------------------
charm_traits_df: pd.DataFrame = pd.DataFrame()
charm_assoc_df: pd.DataFrame = pd.DataFrame()
charm_vectors: np.ndarray = np.array([])


@asynccontextmanager
async def lifespan(app: FastAPI):
    global charm_traits_df, charm_assoc_df, charm_vectors

    traits_path = DATA_DIR / "charm_traits.csv"
    assoc_path = DATA_DIR / "charm_associations.csv"

    if not traits_path.exists():
        log.warning(f"charm_traits.csv not found at {traits_path}. Run the scoring pipeline first.")
    else:
        charm_traits_df = pd.read_csv(traits_path)
        charm_vectors = charm_traits_df[TRAITS].values.astype(float)
        log.info(f"Loaded {len(charm_traits_df)} charms from charm_traits.csv")

    if not assoc_path.exists():
        log.warning(f"charm_associations.csv not found at {assoc_path}.")
    else:
        charm_assoc_df = pd.read_csv(assoc_path)
        log.info(f"Loaded {len(charm_assoc_df)} charm associations")

    yield


app = FastAPI(title="Wanderer Nirvana Charm Bot", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Recommendation logic
# ---------------------------------------------------------------------------

def score_charms_against_profile(profile: dict[str, float]) -> pd.DataFrame:
    """Dot product of each charm's trait vector against the customer profile."""
    profile_vec = np.array([profile.get(t, 0.3) for t in TRAITS])
    scores = charm_vectors.dot(profile_vec)
    df = charm_traits_df.copy()
    df["_score"] = scores
    return df.sort_values("_score", ascending=False)


def get_association_score(name_a: str, name_b: str) -> float:
    """Look up the cosine similarity between two charms."""
    if charm_assoc_df.empty:
        return 0.5
    mask = (
        ((charm_assoc_df["Charm_A_Name"] == name_a) & (charm_assoc_df["Charm_B_Name"] == name_b)) |
        ((charm_assoc_df["Charm_A_Name"] == name_b) & (charm_assoc_df["Charm_B_Name"] == name_a))
    )
    matches = charm_assoc_df[mask]
    if matches.empty:
        return 0.0
    return float(matches.iloc[0]["Score"])


def build_combination(profile: dict[str, float], n_charms: int = 4) -> list[dict]:
    """
    Pick the top-scoring charms that also have good mutual associations.
    Uses a greedy approach: pick top charm, then add the next charm that
    has the highest combined (profile_score + avg_association) with already-picked charms.
    """
    scored = score_charms_against_profile(profile)
    candidates = scored.head(50).to_dict("records")  # work within top 50

    if not candidates:
        return []

    selected = [candidates[0]]
    remaining = candidates[1:]

    while len(selected) < n_charms and remaining:
        best_candidate = None
        best_combined = -1.0

        for cand in remaining:
            cand_name = cand["Name"]
            profile_score = cand["_score"]
            if selected:
                avg_assoc = np.mean([
                    get_association_score(cand_name, s["Name"]) for s in selected
                ])
            else:
                avg_assoc = 0.5

            combined = profile_score * 0.6 + avg_assoc * 0.4
            if combined > best_combined:
                best_combined = combined
                best_candidate = cand

        if best_candidate:
            selected.append(best_candidate)
            remaining = [c for c in remaining if c["Name"] != best_candidate["Name"]]

    return selected


def get_next_best_charm(profile: dict[str, float], exclude_names: list[str]) -> dict | None:
    """Get the next best charm not in the current combination."""
    scored = score_charms_against_profile(profile)
    for _, row in scored.iterrows():
        if row["Name"] not in exclude_names:
            return row.to_dict()
    return None


def format_combination_for_prompt(combination: list[dict]) -> str:
    """Format the charm combination for the LLM to reference in its recommendation."""
    lines = []
    for c in combination:
        lines.append(f'- "{c["Name"]}" (Object: {c["Object"]}, Color: {c["Color"]}, Theme: {c["Theme"]})')
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Groq call
# ---------------------------------------------------------------------------

def call_groq_chat(messages: list[dict]) -> str:
    resp = groq_client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0.7,
    )
    return resp.choices[0].message.content


def extract_trait_profile(text: str) -> dict[str, float] | None:
    """Extract <<<TRAIT_PROFILE>>> JSON block from LLM output if present."""
    pattern = r"<<<TRAIT_PROFILE>>>(.*?)<<<END_TRAIT_PROFILE>>>"
    match = re.search(pattern, text, re.DOTALL)
    if not match:
        return None
    try:
        raw = match.group(1).strip()
        profile = json.loads(raw)
        return {k: float(v) for k, v in profile.items()}
    except Exception as e:
        log.warning(f"Failed to parse trait profile: {e}")
        return None


def strip_trait_profile_block(text: str) -> str:
    """Remove the hidden trait profile block from the response text."""
    pattern = r"<<<TRAIT_PROFILE>>>.*?<<<END_TRAIT_PROFILE>>>"
    return re.sub(pattern, "", text, flags=re.DOTALL).strip()


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class Message(BaseModel):
    role: str  # "user" or "assistant"
    content: str


class ChatRequest(BaseModel):
    message: str
    history: list[Message] = []
    current_combination: list[str] = []  # charm names currently selected (for swap flow)


class CharmCard(BaseModel):
    name: str
    object: str
    color: str
    theme: str


class ChatResponse(BaseModel):
    reply: str
    combination: list[CharmCard] | None = None
    profile_ready: bool = False


# ---------------------------------------------------------------------------
# /chat endpoint
# ---------------------------------------------------------------------------

@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    if charm_traits_df.empty:
        raise HTTPException(
            status_code=503,
            detail="Charm data not loaded. Please run the scoring pipeline first: python pipeline/score_charms.py"
        )

    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    for msg in req.history:
        messages.append({"role": msg.role, "content": msg.content})

    messages.append({"role": "user", "content": req.message})

    raw_reply = call_groq_chat(messages)

    profile = extract_trait_profile(raw_reply)
    clean_reply = strip_trait_profile_block(raw_reply)

    combination_cards: list[CharmCard] | None = None

    if profile:
        # Decide how many charms based on richness of profile (non-neutral scores)
        above_neutral = sum(1 for v in profile.values() if v > 0.5)
        n_charms = 5 if above_neutral >= 10 else 4 if above_neutral >= 6 else 3

        combination = build_combination(profile, n_charms=n_charms)
        if combination:
            combination_cards = [
                CharmCard(
                    name=c["Name"],
                    object=str(c["Object"]),
                    color=str(c["Color"]),
                    theme=str(c["Theme"]),
                )
                for c in combination
            ]

            # Inject the actual charm names into the assistant message context
            # so the LLM's recommendation text references real charm names
            charm_context = format_combination_for_prompt(combination)
            inject_msg = {
                "role": "system",
                "content": (
                    f"The recommendation engine has selected these charms for the customer:\n{charm_context}\n\n"
                    "Please now write your warm recommendation message using ONLY these exact charm names. "
                    "Give a specific reason for each charm tied to what the customer said."
                ),
            }

            # Re-call Ollama with the charm context injected to get the final recommendation text
            messages_with_charms = messages[:-1] + [
                inject_msg,
                {"role": "user", "content": req.message},
            ]
            final_reply_raw = call_groq_chat(messages_with_charms)
            clean_reply = strip_trait_profile_block(final_reply_raw)

    return ChatResponse(
        reply=clean_reply,
        combination=combination_cards,
        profile_ready=profile is not None,
    )


# ---------------------------------------------------------------------------
# /swap endpoint — suggest the next best charm
# ---------------------------------------------------------------------------

class SwapRequest(BaseModel):
    charm_to_replace: str
    current_combination: list[str]
    trait_profile: dict[str, float]


class SwapResponse(BaseModel):
    suggestion: CharmCard
    reply: str


@app.post("/swap", response_model=SwapResponse)
async def swap_charm(req: SwapRequest):
    if charm_traits_df.empty:
        raise HTTPException(status_code=503, detail="Charm data not loaded.")

    exclude = [c for c in req.current_combination]
    suggestion_row = get_next_best_charm(req.trait_profile, exclude_names=exclude)
    if not suggestion_row:
        raise HTTPException(status_code=404, detail="No suitable replacement found.")

    suggestion = CharmCard(
        name=suggestion_row["Name"],
        object=str(suggestion_row["Object"]),
        color=str(suggestion_row["Color"]),
        theme=str(suggestion_row["Theme"]),
    )

    # Ask LLM to suggest the swap naturally
    swap_prompt = (
        f'The customer wants to swap out the "{req.charm_to_replace}" charm. '
        f'I\'ve found a great alternative: "{suggestion.name}" (Object: {suggestion.object}, Color: {suggestion.color}, Theme: {suggestion.theme}). '
        f'Please suggest this replacement warmly and explain why it still fits the combination.'
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": swap_prompt},
    ]
    reply = call_groq_chat(messages)
    clean = strip_trait_profile_block(reply)

    return SwapResponse(suggestion=suggestion, reply=clean)


# ---------------------------------------------------------------------------
# Serve frontend
# ---------------------------------------------------------------------------

@app.get("/")
async def serve_frontend():
    index_path = FRONTEND_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return {"message": "Frontend not found. Place index.html in the frontend/ directory."}
