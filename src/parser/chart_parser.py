"""
src/parser/chart_parser.py

Parses a birth date/time/place using kerykeion and outputs
a structured chart dict ready for chunking.
"""

from dataclasses import dataclass, field, asdict
from typing import Optional
from kerykeion import AstrologicalSubject, KerykeionChartSVG

import json
from pathlib import Path
from loguru import logger


# ── Data Models ──────────────────────────────────────────────────────────────

PLANET_NAMES = [
    "sun", "moon", "mercury", "venus", "mars",
    "jupiter", "saturn", "uranus", "neptune", "pluto",
    "mean_node",  # Rahu
]

SIGN_LORDS = {
    "Ari": "mars", "Tau": "venus", "Gem": "mercury", "Can": "moon",
    "Leo": "sun",  "Vir": "mercury","Lib": "venus", "Sco": "mars",
    "Sag": "jupiter","Cap": "saturn","Aqu": "saturn","Pis": "jupiter"
}

SIGN_ELEMENTS = {
    "Ari": "fire", "Leo": "fire", "Sag": "fire",
    "Tau": "earth","Vir": "earth","Cap": "earth",
    "Gem": "air",  "Lib": "air",  "Aqu": "air",
    "Can": "water","Sco": "water","Pis": "water"
}

EXALTATION = {
    "sun": "Ari", "moon": "Tau", "mercury": "Vir", "venus": "Pis",
    "mars": "Cap", "jupiter": "Can", "saturn": "Lib",
    "mean_node": "Gem"
}

DEBILITATION = {
    "sun": "Lib", "moon": "Sco", "mercury": "Pis", "venus": "Vir",
    "mars": "Can", "jupiter": "Cap", "saturn": "Ari",
    "mean_node": "Sag"
}

NAKSHATRAS = [
    ("Ashwini", 0), ("Bharani", 13.333), ("Krittika", 26.666),
    ("Rohini", 40), ("Mrigashira", 53.333), ("Ardra", 66.666),
    ("Punarvasu", 80), ("Pushya", 93.333), ("Ashlesha", 106.666),
    ("Magha", 120), ("Purva Phalguni", 133.333), ("Uttara Phalguni", 146.666),
    ("Hasta", 160), ("Chitra", 173.333), ("Swati", 186.666),
    ("Vishakha", 200), ("Anuradha", 213.333), ("Jyeshtha", 226.666),
    ("Mula", 240), ("Purva Ashadha", 253.333), ("Uttara Ashadha", 266.666),
    ("Shravana", 280), ("Dhanishtha", 293.333), ("Shatabhisha", 306.666),
    ("Purva Bhadrapada", 320), ("Uttara Bhadrapada", 333.333), ("Revati", 346.666),
]


@dataclass
class PlanetData:
    name: str
    sign: str
    sign_abbr: str
    house: int
    degree: float
    absolute_degree: float
    nakshatra: str
    pada: int
    dignity: str
    is_retrograde: bool
    rules_houses: list[int] = field(default_factory=list)
    conjunctions: list[str] = field(default_factory=list)
    aspects_received: list[str] = field(default_factory=list)


@dataclass
class HouseData:
    number: int
    sign: str
    sign_abbr: str
    lord: str
    lord_house: int
    planets_in: list[str] = field(default_factory=list)
    aspects_on: list[str] = field(default_factory=list)


@dataclass
class NatalChart:
    name: str
    birth_date: str
    birth_time: str
    birth_place: str
    latitude: float
    longitude: float
    lagna_sign: str
    lagna_abbr: str
    lagna_degree: float
    planets: dict[str, PlanetData]
    houses: dict[int, HouseData]
    yogas: list[dict] = field(default_factory=list)
    dasha_info: dict = field(default_factory=dict)




# ── Core Parser ──────────────────────────────────────────────────────────────

class VedicChartParser:
    """
    Wraps kerykeion to produce a Vedic-focused structured chart.

    Usage:
        parser = VedicChartParser()
        chart = parser.parse(
            name="Harshit",
            year=1995, month=6, day=15,
            hour=10, minute=30,
            city="Mumbai", nation="IN"
        )
        parser.save(chart, "data/charts/harshit.json")
    """

    @staticmethod
    def _normalize_house(house_value) -> int:
        if house_value is None:
            return 0

        if isinstance(house_value, int):
            return house_value

        if isinstance(house_value, str):
            mapping = {
                "First_House": 1,
                "Second_House": 2,
                "Third_House": 3,
                "Fourth_House": 4,
                "Fifth_House": 5,
                "Sixth_House": 6,
                "Seventh_House": 7,
                "Eighth_House": 8,
                "Ninth_House": 9,
                "Tenth_House": 10,
                "Eleventh_House": 11,
                "Twelfth_House": 12,
            }
            return mapping.get(house_value, 0)
        return 0

    def parse(
        self,
        name: str,
        year: int, month: int, day: int,
        hour: int, minute: int,
        city: str, nation: str = "IN",
        zodiac_type: str = "Sidereal",  # Always Sidereal for Vedic
        sidereal_mode: str = "LAHIRI",  # Lahiri ayanamsa
    ) -> NatalChart:

        subject = AstrologicalSubject(
            name=name,
            year=year, month=month, day=day,
            hour=hour, minute=minute,
            city=city, nation=nation,
            zodiac_type=zodiac_type,
            sidereal_mode=sidereal_mode,
        )

        logger.info(f"Parsed chart for {name} | Lagna: {subject.first_house.sign}")

        planets = self._extract_planets(subject)
        houses  = self._extract_houses(subject, planets)
        yogas   = self._detect_yogas(planets, houses)

        return NatalChart(
            name=name,
            birth_date=f"{year}-{month:02d}-{day:02d}",
            birth_time=f"{hour:02d}:{minute:02d}",
            birth_place=f"{city}, {nation}",
            latitude=subject.lat,
            longitude=subject.lng,
            lagna_sign=subject.first_house.sign,
            lagna_abbr=subject.first_house.sign[:3],
            lagna_degree=round(subject.first_house.position, 4),
            planets=planets,
            houses=houses,
            yogas=yogas,
        )

    # ── Private Helpers ──────────────────────────────────────────────────────

    def _extract_planets(self, subject: AstrologicalSubject) -> dict[str, PlanetData]:
        planets = {}

        planet_objects = {
            "sun": getattr(subject, "sun", None),
            "moon": getattr(subject, "moon", None),
            "mercury": getattr(subject, "mercury", None),
            "venus": getattr(subject, "venus", None),
            "mars": getattr(subject, "mars", None),
            "jupiter": getattr(subject, "jupiter", None),
            "saturn": getattr(subject, "saturn", None),
            "mean_node": getattr(subject, "mean_node", None),
        }

        for pname, pobj in planet_objects.items():
            if pobj is None:
                logger.debug(f"Skipping {pname}: object is None")
                continue

            sign = getattr(pobj, "sign", None)
            abs_deg = getattr(pobj, "abs_pos", None)
            position = getattr(pobj, "position", None)

            if not sign or abs_deg is None or position is None:
                logger.debug(f"Skipping {pname}: incomplete data")
                continue

            sign_abbr = sign[:3]
            nakshatra, pada = self._get_nakshatra(abs_deg)
            dignity = self._get_dignity(pname, sign_abbr)

            planets[pname] = PlanetData(
                name=pname,
                sign=sign,
                sign_abbr=sign_abbr,
                house=self._normalize_house(
                        getattr(pobj, "house", None) or getattr(pobj, "house_pos", 0)
                    ),
                degree=round(position, 4),
                absolute_degree=round(abs_deg, 4),
                nakshatra=nakshatra,
                pada=pada,
                dignity=dignity,
                is_retrograde=getattr(pobj, "retrograde", False),
            )

        rahu = planets.get("mean_node")
        if rahu:
            ketu_abs = (rahu.absolute_degree + 180) % 360
            ketu_sign_abbr = self._abs_to_sign(ketu_abs)
            nak, pada = self._get_nakshatra(ketu_abs)

            planets["ketu"] = PlanetData(
                name="ketu",
                sign=self._abbr_to_full_sign(ketu_sign_abbr),
                sign_abbr=ketu_sign_abbr,
                house=self._opposite_house(rahu.house),
                degree=round(ketu_abs % 30, 4),
                absolute_degree=round(ketu_abs, 4),
                nakshatra=nak,
                pada=pada,
                dignity="N/A",
                is_retrograde=True,
            )

        self._compute_conjunctions(planets)
        return planets

    def _extract_houses(
        self, subject: AstrologicalSubject,
        planets: dict[str, PlanetData]
    ) -> dict[int, HouseData]:
        house_objects = [
            subject.first_house, subject.second_house, subject.third_house,
            subject.fourth_house, subject.fifth_house, subject.sixth_house,
            subject.seventh_house, subject.eighth_house, subject.ninth_house,
            subject.tenth_house, subject.eleventh_house, subject.twelfth_house,
        ]

        houses = {}
        for i, h in enumerate(house_objects, 1):
            sign_abbr = h.sign[:3]
            lord = SIGN_LORDS.get(sign_abbr, "unknown")
            lord_house = planets[lord].house if lord in planets else 0

            planets_in = [
                p.name for p in planets.values() if p.house == i
            ]

            houses[i] = HouseData(
                number=i,
                sign=h.sign,
                sign_abbr=sign_abbr,
                lord=lord,
                lord_house=lord_house,
                planets_in=planets_in,
            )

        return houses

    def _detect_yogas(
        self, planets: dict, houses: dict
    ) -> list[dict]:
        """Detect major classical yogas."""
        yogas = []

        # Gaja Kesari Yoga: Jupiter in kendra from Moon
        moon_house  = planets["moon"].house
        jup_house   = planets["jupiter"].house
        kendras_from_moon = [
            moon_house,
            ((moon_house + 2) % 12) + 1,
            ((moon_house + 5) % 12) + 1,
            ((moon_house + 8) % 12) + 1,
        ]
        if jup_house in kendras_from_moon:
            yogas.append({
                "name": "Gaja Kesari Yoga",
                "present": True,
                "configuration": f"Jupiter in house {jup_house}, Moon in house {moon_house}",
                "classical_effect": "Intelligence, fame, prosperity, respected by kings",
                "strength": self._yoga_strength(planets["jupiter"]),
            })

        # Budha-Aditya Yoga: Sun + Mercury conjunction
        if "mercury" in planets["sun"].conjunctions:
            yogas.append({
                "name": "Budha-Aditya Yoga",
                "present": True,
                "configuration": f"Sun + Mercury in house {planets['sun'].house} ({planets['sun'].sign})",
                "classical_effect": "Intelligence, administrative skills, government favor",
                "strength": self._yoga_strength(planets["mercury"]),
            })

        # Pancha Mahapurusha Yogas
        mahapurusha = {
            "mars": ("Ruchaka", "Cap", "Ari", "Sco"),
            "mercury": ("Bhadra", "Gem", "Vir", None),
            "jupiter": ("Hamsa", "Can", "Sag", "Pis"),
            "venus": ("Malavya", "Pis", "Tau", "Lib"),
            "saturn": ("Shasha", "Lib", "Cap", "Aqu"),
        }
        kendras = [1, 4, 7, 10]
        for planet, (yoga_name, exalt_sign, own1, own2) in mahapurusha.items():
            p = planets.get(planet)
            if p and p.house in kendras:
                if p.sign_abbr in [exalt_sign, own1, own2]:
                    yogas.append({
                        "name": f"{yoga_name} Yoga (Pancha Mahapurusha)",
                        "present": True,
                        "configuration": f"{planet.capitalize()} in kendra ({p.house}th) in {p.sign}",
                        "classical_effect": self._mahapurusha_effect(yoga_name),
                        "strength": "Strong",
                    })

        # Viparita Raja Yoga: 6th/8th/12th lords in each other's houses
        dusthana = {6, 8, 12}
        dusthana_lords = {
            num: houses[num].lord for num in dusthana
        }
        for house_num, lord in dusthana_lords.items():
            if lord in planets:
                lord_placement = planets[lord].house
                if lord_placement in dusthana and lord_placement != house_num:
                    yogas.append({
                        "name": "Viparita Raja Yoga",
                        "present": True,
                        "configuration": f"{lord.capitalize()} (lord of {house_num}) placed in {lord_placement}th",
                        "classical_effect": "Unexpected rise, gains through others' losses, resilience",
                        "strength": "Moderate",
                    })
                    break

        return yogas

    # ── Utility Methods ──────────────────────────────────────────────────────

    @staticmethod
    def _get_nakshatra(abs_degree: float) -> tuple[str, int]:
        """Return (nakshatra_name, pada) for an absolute degree."""
        for i, (name, start) in enumerate(NAKSHATRAS):
            end = NAKSHATRAS[i + 1][1] if i + 1 < len(NAKSHATRAS) else 360.0
            if start <= abs_degree < end:
                offset = abs_degree - start
                pada = int(offset / (13.333 / 4)) + 1
                return name, min(pada, 4)
        return "Revati", 4

    @staticmethod
    def _get_dignity(planet: str, sign_abbr: str) -> str:
        if EXALTATION.get(planet) == sign_abbr:
            return "Exalted (Uccha)"
        if DEBILITATION.get(planet) == sign_abbr:
            return "Debilitated (Neecha)"
        own_signs = {
            "sun": ["Leo"], "moon": ["Can"], "mercury": ["Gem", "Vir"],
            "venus": ["Tau", "Lib"], "mars": ["Ari", "Sco"],
            "jupiter": ["Sag", "Pis"], "saturn": ["Cap", "Aqu"],
        }
        if sign_abbr in own_signs.get(planet, []):
            return "Own Sign (Swakshetra)"
        return "Neutral"

    @staticmethod
    def _abs_to_sign(abs_deg: float) -> str:
        signs = ["Ari","Tau","Gem","Can","Leo","Vir","Lib","Sco","Sag","Cap","Aqu","Pis"]
        return signs[int(abs_deg / 30) % 12]

    @staticmethod
    def _abbr_to_full_sign(abbr: str) -> str:
        mapping = {
            "Ari":"Aries","Tau":"Taurus","Gem":"Gemini","Can":"Cancer",
            "Leo":"Leo","Vir":"Virgo","Lib":"Libra","Sco":"Scorpio",
            "Sag":"Sagittarius","Cap":"Capricorn","Aqu":"Aquarius","Pis":"Pisces"
        }
        return mapping.get(abbr, abbr)

    @staticmethod
    def _opposite_house(house: int) -> int:
        return ((house - 1 + 6) % 12) + 1

    @staticmethod
    def _compute_conjunctions(planets: dict[str, PlanetData]):
        names = list(planets.keys())
        for i, p1 in enumerate(names):
            for p2 in names[i+1:]:
                orb = abs(planets[p1].absolute_degree - planets[p2].absolute_degree)
                if orb > 180:
                    orb = 360 - orb
                if orb <= 8:
                    planets[p1].conjunctions.append(p2)
                    planets[p2].conjunctions.append(p1)

    @staticmethod
    def _yoga_strength(planet: PlanetData) -> str:
        if "Exalted" in planet.dignity or "Own" in planet.dignity:
            return "Strong"
        if "Debilitated" in planet.dignity:
            return "Weak (neecha bhanga possible)"
        return "Moderate"

    @staticmethod
    def _mahapurusha_effect(yoga_name: str) -> str:
        effects = {
            "Ruchaka":  "Commanding, military success, physical strength, leadership",
            "Bhadra":   "Intelligence, communication, business acumen, scholar",
            "Hamsa":    "Wisdom, spirituality, good fortune, benevolence",
            "Malavya":  "Beauty, luxury, artistic talent, happy married life",
            "Shasha":   "Authority, discipline, longevity, masses support",
        }
        return effects.get(yoga_name, "Exceptional qualities in the planet's domain")

    def save(self, chart: NatalChart, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(chart), f, indent=2)
        logger.success(f"Chart saved to {path}")

    def load(self, path: str) -> NatalChart:
        with open(path) as f:
            data = json.load(f)
        planets = {k: PlanetData(**v) for k, v in data["planets"].items()}
        houses  = {int(k): HouseData(**v) for k, v in data["houses"].items()}
        data["planets"] = planets
        data["houses"]  = houses
        return NatalChart(**data)
