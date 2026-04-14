"""
src/chunker/chart_chunker.py

Converts a NatalChart into richly-structured AstroChunks
with proper metadata for filtered retrieval.
"""

from dataclasses import dataclass, field
from typing import Literal
from src.parser.chart_parser import NatalChart, PlanetData, HouseData


ChunkType = Literal["planet", "house", "yoga", "dasha", "navamsa", "prose", "transit"]

PLANET_DISPLAY = {
    "sun": "Sun (Surya)", "moon": "Moon (Chandra)",
    "mercury": "Mercury (Budha)", "venus": "Venus (Shukra)",
    "mars": "Mars (Mangal)", "jupiter": "Jupiter (Guru)",
    "saturn": "Saturn (Shani)", "mean_node": "Rahu (North Node)",
    "ketu": "Ketu (South Node)",
}

HOUSE_SIGNIFICATIONS = {
    1:  "Self, body, personality, vitality, general life path",
    2:  "Wealth, family, speech, early education, food",
    3:  "Courage, siblings, short travels, communication, skills",
    4:  "Mother, home, comforts, vehicles, land, inner happiness",
    5:  "Intelligence, children, romance, creativity, past life merit",
    6:  "Enemies, debts, disease, litigation, service, daily work",
    7:  "Spouse, partnerships, business, public dealings, foreign travel",
    8:  "Longevity, transformation, secrets, occult, inheritance, delays",
    9:  "Fortune, father, dharma, higher learning, long travels, guru",
    10: "Career, authority, status, government, public reputation",
    11: "Gains, elder siblings, social circle, hopes, income",
    12: "Losses, liberation, foreign lands, expenses, bed pleasures, isolation",
}


@dataclass
class AstroChunk:
    text: str
    chunk_type: ChunkType
    source: str
    tags: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def to_chroma_dict(self, chunk_id: str) -> dict:
        """Format for ChromaDB insertion."""
        return {
            "id": chunk_id,
            "document": self.text,
            "metadata": {
                "chunk_type": self.chunk_type,
                "source": self.source,
                "tags": ",".join(self.tags),
                **{k: str(v) for k, v in self.metadata.items()
                   if isinstance(v, (str, int, float, bool))},
            }
        }


# ── Chart Chunker ────────────────────────────────────────────────────────────

class NatalChartChunker:
    """
    Converts a NatalChart into all chunk types.

    Usage:
        chunker = NatalChartChunker()
        chunks = chunker.chunk_all(chart)
    """

    def chunk_all(self, chart: NatalChart) -> list[AstroChunk]:
        chunks = []
        chunks.extend(self.planet_chunks(chart))
        chunks.extend(self.house_chunks(chart))
        chunks.extend(self.yoga_chunks(chart))
        if chart.dasha_info:
            chunks.append(self.dasha_chunk(chart))
        return chunks

    # ── Planet Chunks ────────────────────────────────────────────────────────

    def planet_chunks(self, chart: NatalChart) -> list[AstroChunk]:
        chunks = []
        for pname, planet in chart.planets.items():
            text = self._build_planet_text(planet, chart)
            chunks.append(AstroChunk(
                text=text,
                chunk_type="planet",
                source=f"chart:{chart.name}",
                tags=[
                    planet.sign_abbr,
                    planet.dignity.split(" ")[0].lower(),
                    f"house_{planet.house}",
                    planet.nakshatra.lower().replace(" ", "_"),
                    pname,
                ],
                metadata={
                    "chart_name": chart.name,
                    "planet": pname,
                    "sign": planet.sign,
                    "house": planet.house,
                    "dignity": planet.dignity,
                    "nakshatra": planet.nakshatra,
                    "lagna": chart.lagna_sign,
                }
            ))
        return chunks

    def _build_planet_text(self, p: PlanetData, chart: NatalChart) -> str:
        conj   = ", ".join(p.conjunctions) if p.conjunctions else "None"
        retro  = " [Retrograde ℞]" if p.is_retrograde else ""
        house_sig = HOUSE_SIGNIFICATIONS.get(p.house, "")
        display_name = PLANET_DISPLAY.get(p.name, p.name.capitalize())

        return f"""[PLANET CHUNK | Chart: {chart.name}]
Planet: {display_name}{retro}
Sign: {p.sign} ({p.sign_abbr}) | House: {p.house}th | Degree: {p.degree}°
Absolute Longitude: {p.absolute_degree}°
Nakshatra: {p.nakshatra}, Pada {p.pada}
Dignity: {p.dignity}
House Significations (where placed): {house_sig}
Conjunctions (≤8° orb): {conj}
Aspects Received: {", ".join(p.aspects_received) if p.aspects_received else "None"}
Lagna (Ascendant): {chart.lagna_sign}

INTERPRETATION SEED:
{display_name} in {p.sign} in the {p.house}th house — {self._interpretation_seed(p, chart)}
""".strip()

    @staticmethod
    def _interpretation_seed(p: PlanetData, chart: NatalChart) -> str:
        """Generate a short seed interpretation for the chunk."""
        dignity_note = {
            "Exalted": f"strongly placed, maximizes {p.name}'s significations",
            "Debilitated": f"under stress, {p.name}'s significations may be obstructed or delayed",
            "Own": f"in own sign, comfortable and expressive",
            "Neutral": f"giving average results based on house lord and aspects",
        }
        d_key = p.dignity.split(" ")[0]
        base = dignity_note.get(d_key, "results depend on dasha and transits")
        return f"{base}. House {p.house} governs: {HOUSE_SIGNIFICATIONS.get(p.house, 'various matters')}."

    # ── House Chunks ─────────────────────────────────────────────────────────

    def house_chunks(self, chart: NatalChart) -> list[AstroChunk]:
        chunks = []
        for hnum, house in chart.houses.items():
            text = self._build_house_text(house, chart)
            chunks.append(AstroChunk(
                text=text,
                chunk_type="house",
                source=f"chart:{chart.name}",
                tags=[
                    f"house_{hnum}",
                    house.sign_abbr.lower(),
                    f"lord_{house.lord}",
                ],
                metadata={
                    "chart_name": chart.name,
                    "house": hnum,
                    "sign": house.sign,
                    "lord": house.lord,
                    "lord_house": house.lord_house,
                    "lagna": chart.lagna_sign,
                }
            ))
        return chunks

    def _build_house_text(self, h: HouseData, chart: NatalChart) -> str:
        planets_in = ", ".join(h.planets_in) if h.planets_in else "Empty"
        aspects_on = ", ".join(h.aspects_on) if h.aspects_on else "None noted"
        return f"""[HOUSE CHUNK | Chart: {chart.name}]
House: {h.number}th | Sign on Cusp: {h.sign} ({h.sign_abbr})
House Lord: {h.lord.capitalize()} | Lord placed in: {h.lord_house}th house
Planets in House: {planets_in}
Aspects on House: {aspects_on}
House Significations: {HOUSE_SIGNIFICATIONS.get(h.number, "")}
Lagna: {chart.lagna_sign}

INTERPRETATION SEED:
{h.number}th house lord {h.lord.capitalize()} in {h.lord_house}th — 
{h.lord.capitalize()} activates both house {h.number} and house {h.lord_house} matters simultaneously.
""".strip()

    # ── Yoga Chunks ──────────────────────────────────────────────────────────

    def yoga_chunks(self, chart: NatalChart) -> list[AstroChunk]:
        chunks = []
        for yoga in chart.yogas:
            text = self._build_yoga_text(yoga, chart)
            yoga_name_tag = yoga["name"].lower().replace(" ", "_")
            chunks.append(AstroChunk(
                text=text,
                chunk_type="yoga",
                source=f"chart:{chart.name}",
                tags=["yoga", yoga_name_tag, yoga["strength"].lower()],
                metadata={
                    "chart_name": chart.name,
                    "yoga_name": yoga["name"],
                    "strength": yoga["strength"],
                    "lagna": chart.lagna_sign,
                }
            ))
        return chunks

    @staticmethod
    def _build_yoga_text(yoga: dict, chart: NatalChart) -> str:
        return f"""[YOGA CHUNK | Chart: {chart.name}]
Yoga: {yoga['name']}
Present: {yoga['present']}
Configuration: {yoga['configuration']}
Classical Effect: {yoga['classical_effect']}
Strength in this chart: {yoga['strength']}
Lagna: {chart.lagna_sign}

INTERPRETATION SEED:
{yoga['name']} is formed by {yoga['configuration']}. 
Classical texts indicate: {yoga['classical_effect']}.
This yoga is {yoga['strength'].lower()} in this chart.
""".strip()

    # ── Dasha Chunk ──────────────────────────────────────────────────────────

    def dasha_chunk(self, chart: NatalChart) -> AstroChunk:
        d = chart.dasha_info
        md_lord = d.get("mahadasha", "Unknown")
        ad_lord = d.get("antardasha", "Unknown")

        md_planet = chart.planets.get(md_lord.lower())
        ad_planet = chart.planets.get(ad_lord.lower())

        md_desc = f"{md_planet.sign}, {md_planet.house}th house, {md_planet.dignity}" if md_planet else "N/A"
        ad_desc = f"{ad_planet.sign}, {ad_planet.house}th house, {ad_planet.dignity}" if ad_planet else "N/A"

        text = f"""[DASHA CHUNK | Chart: {chart.name}]
Mahadasha: {md_lord} | Start: {d.get('md_start')} | End: {d.get('md_end')}
Antardasha: {ad_lord} | Start: {d.get('ad_start')} | End: {d.get('ad_end')}
Pratyantar: {d.get('pratyantar', 'N/A')}

Mahadasha Lord natal position: {md_desc}
Antardasha Lord natal position: {ad_desc}

Houses activated by MD lord: {d.get('md_houses_activated', 'N/A')}
Houses activated by AD lord: {d.get('ad_houses_activated', 'N/A')}

INTERPRETATION SEED:
During {md_lord} Mahadasha / {ad_lord} Antardasha, matters of houses 
{d.get('md_houses_activated', '')} and {d.get('ad_houses_activated', '')} 
come into focus. The quality of results depends on natal dignity of both lords 
and their mutual relationship in the chart.
""".strip()

        return AstroChunk(
            text=text,
            chunk_type="dasha",
            source=f"chart:{chart.name}",
            tags=[
                "dasha",
                f"md_{md_lord.lower()}",
                f"ad_{ad_lord.lower()}",
            ],
            metadata={
                "chart_name": chart.name,
                "mahadasha": md_lord,
                "antardasha": ad_lord,
                "md_start": d.get("md_start"),
                "md_end": d.get("md_end"),
                "lagna": chart.lagna_sign,
            }
        )


# ── Prose Chunker ────────────────────────────────────────────────────────────

class ProseChunker:
    """
    Chunks textbook / article content with sliding window.
    """

    def __init__(self, chunk_size: int = 400, overlap: int = 80):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str, source: str, page: int = 0) -> list[AstroChunk]:
        words  = text.split()
        chunks = []
        step   = self.chunk_size - self.overlap

        for i in range(0, len(words), step):
            window = words[i:i + self.chunk_size]
            if len(window) < 30:
                break  # skip tiny tail chunks
            chunk_text = " ".join(window)
            tags = self._infer_tags(chunk_text)
            chunks.append(AstroChunk(
                text=chunk_text,
                chunk_type="prose",
                source=source,
                tags=tags,
                metadata={
                    "source": source,
                    "page": page,
                    "word_offset": i,
                }
            ))
        return chunks

    @staticmethod
    def _infer_tags(text: str) -> list[str]:
        """Lightweight keyword-based tag inference."""
        text_lower = text.lower()
        tags = []
        keyword_map = {
            "yoga": ["yoga", "raj yoga", "dhana yoga"],
            "dasha": ["dasha", "mahadasha", "antardasha", "vimshottari"],
            "navamsa": ["navamsa", "d9", "d-9"],
            "transit": ["transit", "gochara"],
            "marriage": ["marriage", "spouse", "7th house", "venus"],
            "career": ["career", "profession", "10th house", "saturn"],
            "health": ["health", "disease", "6th house", "8th house"],
            "spirituality": ["moksha", "12th house", "ketu", "liberation"],
        }
        for tag, keywords in keyword_map.items():
            if any(kw in text_lower for kw in keywords):
                tags.append(tag)
        return tags
