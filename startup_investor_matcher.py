from __future__ import annotations

import argparse
import logging
import re
import sys
from itertools import product
from pathlib import Path
import random

import numpy as np
import pandas as pd

LOG = logging.getLogger("matcher")

# =============================================================================
# CONFIGURATION  (everything you may want to tune lives here)
# =============================================================================
MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_SEED = 42
INR_PER_USD = 83.0            # fixed rate used only to convert Rs / lakh / crore
UNKNOWN = "Unknown"

# Final score = sum(weight * component score). Weights MUST add up to 1.
DEFAULT_WEIGHTS = {
    "semantic": 0.40,     # description <-> thesis meaning (Sentence Transformers)
    "sector": 0.20,
    "stage": 0.15,
    "check_size": 0.15,
    "geography": 0.10,
}

# Structured-scoring rules
GENERALIST_SECTOR_SCORE = 0.6   # sector-agnostic investor: partial, not full, credit
ADJACENT_STAGE_SCORE = 0.4      # one stage away (e.g. Seed vs Series A)
CO_INVEST_MULTIPLE = 3.0        # a round may be up to 3x an investor's max cheque
CHECK_DECAY = 2.0               # score lost per 10x distance outside the range

# Quality labels (heuristic labels only, NOT a measured accuracy)
STRONG_THRESHOLD = 0.70
MODERATE_THRESHOLD = 0.50
MIN_INFO_COVERAGE = 0.70        # below this, a match is flagged "Needs verification"

STAGE_ORDER = ["Pre-Seed", "Seed", "Series A", "Series B"]
STARTUP_COLUMNS = ["startup_name", "sector", "stage", "location", "ask_amount", "description"]
INVESTOR_COLUMNS = ["investor_name", "sector_focus", "stage", "check_size", "geography", "thesis"]
MISSING_TOKENS = {"", "nan", "none", "null", "n/a", "na", "tbd", "tba",
                  "undisclosed", "unknown", "-", "?"}


def _key(text) -> str:
    """Lower-case and strip everything except letters/digits ('Pre-Seed' -> 'preseed')."""
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


# ---- canonical value maps (keys are produced by _key) -----------------------
SECTOR_ALIASES = {
    "fintech": "Fintech", "financialservices": "Fintech", "finance": "Fintech",
    "healthtech": "Healthtech", "healthcare": "Healthtech", "health": "Healthtech",
    "edtech": "Edtech", "education": "Edtech",
    "saas": "SaaS", "software": "SaaS", "b2bsaas": "SaaS",
    "agritech": "Agritech", "agtech": "Agritech", "agriculture": "Agritech",
    "climate": "Climate", "climatetech": "Climate", "cleantech": "Climate",
    "ecommerce": "Ecommerce", "ecom": "Ecommerce", "retail": "Ecommerce",
    "deeptech": "DeepTech", "deeptechnology": "DeepTech",
    "generalist": "Generalist", "sectoragnostic": "Generalist",
    "allsectors": "Generalist", "agnostic": "Generalist", "any": "Generalist",
}
STAGE_ALIASES = {
    "preseed": "Pre-Seed", "seed": "Seed",
    "seriesa": "Series A", "around": "Series A", "a": "Series A",
    "seriesb": "Series B", "bround": "Series B", "b": "Series B",
}
CITY_ALIASES = {
    "bengaluru": "Bengaluru", "bangalore": "Bengaluru", "blr": "Bengaluru",
    "mumbai": "Mumbai", "bombay": "Mumbai",
    "delhi": "Delhi", "newdelhi": "Delhi", "ncr": "Delhi",
    "hyderabad": "Hyderabad", "singapore": "Singapore", "jakarta": "Jakarta",
    "sanfrancisco": "San Francisco", "sf": "San Francisco", "sanfranciscoca": "San Francisco",
    "newyork": "New York", "nyc": "New York",
    "london": "London", "berlin": "Berlin", "dubai": "Dubai",
}
CITY_REGION = {
    "Bengaluru": "India", "Mumbai": "India", "Delhi": "India", "Hyderabad": "India",
    "Singapore": "SEA", "Jakarta": "SEA", "San Francisco": "US", "New York": "US",
    "London": "Europe", "Berlin": "Europe", "Dubai": "MENA",
}
REGION_ALIASES = {
    "india": "India",
    "sea": "SEA", "southeastasia": "SEA",
    "us": "US", "usa": "US", "unitedstates": "US", "northamerica": "US",
    "europe": "Europe", "eu": "Europe",
    "mena": "MENA", "middleeast": "MENA",
    "global": "Global", "worldwide": "Global",
}

# =============================================================================
# 1. SYNTHETIC DATA GENERATION
# =============================================================================
# Every record is fictional. 5 descriptions per sector -> 40 distinct startups.
DESCRIPTIONS = {
    "Fintech": [
        "UPI-based working capital lending app for small merchants",
        "Credit scoring using alternative data for gig workers",
        "Cross-border payments platform for freelancers",
        "Digital wallet and savings app for unbanked rural households",
        "Automated invoice financing for small exporters"],
    "Healthtech": [
        "AI triage chatbot that guides patients in rural clinics",
        "Remote patient monitoring wearables for diabetics",
        "Telemedicine marketplace connecting patients with specialists",
        "Low-cost point-of-care diagnostics for primary health centres",
        "Hospital scheduling and records software for small clinics"],
    "Edtech": [
        "Adaptive learning platform for K-12 mathematics",
        "Vocational skilling marketplace with job placement",
        "AI tutor for competitive exam preparation",
        "Language learning app using speech recognition",
        "Teacher productivity tools for grading and lesson planning"],
    "SaaS": [
        "Workflow automation software for mid-size HR teams",
        "Customer support copilot for e-commerce brands",
        "Developer observability platform for microservices",
        "Subscription billing and revenue analytics for B2B companies",
        "Security compliance automation for software startups"],
    "Agritech": [
        "Satellite-based crop advisory for smallholder farmers",
        "B2B marketplace linking farmers directly to retailers",
        "Cold-chain logistics for perishable produce",
        "Soil sensors and irrigation analytics for farms",
        "Credit and input financing for farmer cooperatives"],
    "Climate": [
        "Rooftop solar financing for small businesses",
        "Carbon accounting software for manufacturers",
        "Battery swapping network for electric delivery fleets",
        "Waste-to-energy systems for industrial parks",
        "Energy efficiency monitoring for commercial buildings"],
    "Ecommerce": [
        "Direct-to-consumer skincare brand with subscription model",
        "Social commerce platform for tier-2 city shoppers",
        "Quick-commerce enablement for neighbourhood grocery stores",
        "Buy-now-pay-later checkout for online fashion retailers",
        "Cross-border marketplace for handmade products"],
    "DeepTech": [
        "Computer vision system for factory quality inspection",
        "Edge AI chips for low-power IoT sensors",
        "Drone-based infrastructure inspection service",
        "Robotic arms for small-scale warehouse automation",
        "Photonic sensors for industrial process monitoring"],
}
MESSY_SECTOR = {
    "Fintech": ["Fintech", "fintech", "FINTECH", " Fintech ", "Fin-tech", "Financial Services"],
    "Healthtech": ["Healthtech", "healthtech", "HealthTech", "Health-tech", "Healthcare", " Health "],
    "Edtech": ["Edtech", "EdTech", "edtech", "Ed-tech", "Education"],
    "SaaS": ["SaaS", "saas", "SAAS", "Software", "B2B SaaS"],
    "Agritech": ["Agritech", "AgriTech", "agritech", "Agri-tech", "Agtech"],
    "Climate": ["Climate", "climate", "ClimateTech", "Cleantech", "CLIMATE"],
    "Ecommerce": ["Ecommerce", "E-commerce", "ecommerce", "E commerce", "Retail"],
    "DeepTech": ["DeepTech", "Deep Tech", "deeptech", "Deep-tech", "DEEPTECH"],
}
MESSY_STAGE = {
    "Pre-Seed": ["Pre-Seed", "pre seed", "PRE-SEED", "preseed", "Pre Seed"],
    "Seed": ["Seed", "seed", "SEED ", " Seed"],
    "Series A": ["Series A", "series a", "Series-A", "A round", "SERIES A"],
    "Series B": ["Series B", "series b", "B round", "Series-B"],
}
MESSY_CITY = {
    "Bengaluru": ["Bengaluru", "Bangalore", "BLR", "bangalore "],
    "Mumbai": ["Mumbai", "Bombay", "mumbai"],
    "Delhi": ["Delhi", "New Delhi", "NCR"],
    "San Francisco": ["San Francisco", "SF", "san francisco, CA"],
    "New York": ["New York", "NYC", "new york"],
}
STAGE_ASKS = {  # typical ask in USD per stage
    "Pre-Seed": [150_000, 250_000, 400_000],
    "Seed": [800_000, 1_200_000, 2_000_000],
    "Series A": [4_000_000, 6_000_000, 10_000_000],
    "Series B": [15_000_000, 20_000_000, 25_000_000],
}
NAME_PREFIX = ["Nova", "Zeta", "Pixel", "Kisan", "Medi", "Fin", "Edu", "Green",
               "Quanta", "Swift", "Bharat", "Lumo", "Orbit", "Veda"]
NAME_SUFFIX = ["ly", "hub", "labs", "ify", "AI", "stack", "pay", "grid"]
CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Singapore", "Jakarta",
          "San Francisco", "New York", "London", "Berlin", "Dubai"]
CITY_WEIGHTS = [5, 3, 2, 2, 2, 1, 2, 1, 1, 1, 1]

# 24 hand-written, distinct investor profiles (name, sectors, stages, (min, max) USD, regions, thesis)
INVESTOR_PROFILES = [
    ("Lotus Angels Collective", ["Fintech", "SaaS"], ["Pre-Seed"], (50_000, 250_000), ["India"],
     "Angel syndicate backing first-time founders building payments, lending and software tools for Indian small businesses."),
    ("Mekong Ventures", ["Fintech", "Ecommerce"], ["Seed"], (500_000, 2_000_000), ["SEA"],
     "Invests in digital payments and commerce enablers serving underbanked consumers in Indonesia, Vietnam and the Philippines."),
    ("Harvest Bridge Capital", ["Agritech", "Climate"], ["Seed", "Series A"], (1_000_000, 4_000_000), ["India", "SEA"],
     "Backs supply chain, advisory and financing technology that raises smallholder farmer incomes and cuts post-harvest loss."),
    ("Sehat Health Fund", ["Healthtech"], ["Pre-Seed", "Seed"], (100_000, 750_000), ["India"],
     "Early-stage fund for affordable diagnostics, telemedicine and clinical workflow tools that improve primary care access."),
    ("Granite Peak Partners", ["SaaS"], ["Series A"], (5_000_000, 15_000_000), ["US"],
     "Leads Series A rounds in B2B software with strong net revenue retention, especially developer and security tools."),
    ("Rhine Climate Capital", ["Climate", "DeepTech"], ["Seed", "Series A"], (2_000_000, 8_000_000), ["Europe"],
     "Invests in decarbonisation hardware and software, from industrial energy efficiency to carbon measurement."),
    ("Scholar Seed Fund", ["Edtech"], ["Pre-Seed", "Seed"], (150_000, 1_000_000), ["India", "SEA"],
     "Supports learning platforms and skilling products that measurably improve student outcomes and employability."),
    ("Atlas Generalist Fund", ["Generalist"], ["Seed"], (250_000, 1_500_000), ["Global"],
     "Sector-agnostic seed investor looking for exceptional founders with fast early traction and capital-efficient growth."),
    ("Bay Area Builders", ["DeepTech", "SaaS"], ["Pre-Seed", "Seed"], (500_000, 3_000_000), ["US"],
     "Backs technical founders working on machine learning infrastructure, robotics and computer vision applications."),
    ("Kisan Capital", ["Agritech"], ["Pre-Seed", "Seed"], (100_000, 600_000), ["India"],
     "Rural-focused fund investing in farm input marketplaces, crop advisory and agri-fintech tools for farmers."),
    ("Emerald Growth Partners", ["Ecommerce"], ["Series A", "Series B"], (5_000_000, 20_000_000), ["India", "SEA"],
     "Growth investor in consumer brands and retail technology with proven unit economics and repeat purchase behaviour."),
    ("Gulf Frontier Ventures", ["Fintech", "Healthtech"], ["Seed", "Series A"], (1_000_000, 5_000_000), ["MENA"],
     "Backs regulated fintech and digital health companies expanding across the Gulf region."),
    ("Thames Impact Fund", ["Healthtech", "Edtech"], ["Seed"], (300_000, 1_500_000), ["Europe"],
     "Impact-first investor in health and education technology with clear measurable social outcomes."),
    ("Orbit Deep Tech Labs", ["DeepTech"], ["Pre-Seed", "Seed"], (300_000, 2_000_000), ["Global"],
     "University spin-out specialist backing sensors, edge computing, photonics and drone technology."),
    ("Digital Rupee Ventures", ["Fintech"], ["Seed", "Series A"], (1_000_000, 6_000_000), ["India"],
     "Invests in credit, UPI infrastructure and wealth products for India's next 200 million digital users."),
    ("Cobalt Climate Seed", ["Climate"], ["Pre-Seed", "Seed"], (200_000, 1_000_000), ["India", "SEA"],
     "Early backer of clean energy financing, EV infrastructure and carbon tracking for emerging markets."),
    ("Liberty SaaS Fund", ["SaaS"], ["Seed"], (750_000, 3_000_000), ["US", "Europe"],
     "Backs vertical and horizontal SaaS startups with product-led growth and early recurring revenue."),
    ("Nusantara Digital Fund", ["SaaS", "Ecommerce"], ["Pre-Seed", "Seed"], (100_000, 800_000), ["SEA"],
     "Supports Southeast Asian founders building commerce tools, logistics software and merchant services."),
    ("Pulse Health Growth", ["Healthtech"], ["Series A", "Series B"], (6_000_000, 25_000_000), ["US", "Europe"],
     "Late-stage healthtech investor focused on remote monitoring, digital therapeutics and care delivery platforms."),
    ("Founders Wing Angels", ["Generalist"], ["Pre-Seed"], (25_000, 150_000), ["India"],
     "Angel network writing small first cheques into India-based ideas from any sector."),
    ("Summit Industrial AI", ["DeepTech", "SaaS"], ["Series A"], (4_000_000, 12_000_000), ["Global"],
     "Industrial AI investor backing inspection, predictive maintenance and automation software for factories."),
    ("Vidya Ventures", ["Edtech", "SaaS"], ["Seed", "Series A"], (1_000_000, 4_000_000), ["India"],
     "Backs K-12 and exam-preparation platforms and learning software with strong student engagement."),
    ("Blue Delta Commerce", ["Ecommerce", "Fintech"], ["Seed"], (500_000, 2_500_000), ["India", "MENA"],
     "Invests in social commerce, direct-to-consumer brands and buy-now-pay-later enablers for tier-2 and tier-3 shoppers."),
    ("Terra Nova Climate Growth", ["Climate", "Agritech"], ["Series A", "Series B"], (8_000_000, 30_000_000), ["Global"],
     "Growth capital for climate solutions and sustainable food systems with proven commercial deployments."),
]


def _messy_amount(rng: random.Random, usd: float) -> str:
    """Write one USD amount in a randomly chosen (messy) real-world format."""
    r = rng.random()
    if r < 0.25:
        return f"${usd / 1_000:.0f}k"
    if r < 0.45:
        return f"{usd / 1_000_000:g}M"
    if r < 0.60:
        return f"${usd:,.0f}"
    if r < 0.75:
        return f"Rs {usd * INR_PER_USD / 1e7:.2f} cr"
    if r < 0.88:
        return f"{usd * INR_PER_USD / 1e5:.0f} lakh INR"
    return f"{usd / 1_000:.0f}K USD"


def _messy_range(rng: random.Random, lo: float, hi: float) -> str:
    """Write a (min, max) cheque range in a randomly chosen messy format."""
    def short(v):
        return f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}k"
    style = rng.choice(["dash", "to", "endash", "dollar", "inherit"])
    if style == "inherit" and lo >= 1e6 and hi >= 1e6:
        text = f"{lo / 1e6:g}-{hi / 1e6:g}M"
    elif style == "to":
        text = f"{short(lo)} to {short(hi)}"
    elif style == "endash":
        text = f"{short(lo)}\u2013{short(hi)}"
    elif style == "dollar":
        text = f"${short(lo)}-${short(hi)}"
    else:
        text = f"{short(lo)}-{short(hi)}"
    return text.upper() if rng.random() < 0.2 else text


def generate_startups(n: int, seed: int) -> pd.DataFrame:
    """Create n synthetic startups (+3 near-duplicate rows) with deliberate mess."""
    rng = random.Random(seed)
    sectors = list(DESCRIPTIONS)
    sector_pool = [sectors[i % len(sectors)] for i in range(n)]
    rng.shuffle(sector_pool)
    used_desc = {s: list(DESCRIPTIONS[s]) for s in sectors}
    for lst in used_desc.values():
        rng.shuffle(lst)
    names = rng.sample([p + s for p, s in product(NAME_PREFIX, NAME_SUFFIX)], n)

    rows = []
    for name, sector in zip(names, sector_pool):
        stage = rng.choices(STAGE_ORDER, weights=[25, 40, 25, 10])[0]
        city = rng.choices(CITIES, weights=CITY_WEIGHTS)[0]
        pool = used_desc[sector]
        desc = pool.pop() if pool else rng.choice(DESCRIPTIONS[sector])
        rows.append({
            "startup_name": name,
            "sector": rng.choice(MESSY_SECTOR[sector]),
            "stage": rng.choice(MESSY_STAGE[stage]),
            "location": rng.choice(MESSY_CITY.get(city, [city, city.lower()])),
            "ask_amount": _messy_amount(rng, rng.choice(STAGE_ASKS[stage])),
            "description": desc,
            "data_source": "SYNTHETIC",
        })
    df = pd.DataFrame(rows)

    # Deliberately missing / invalid values (distinct rows so each problem is visible)
    idx = rng.sample(range(n), 9)
    df.loc[idx[0:3], "ask_amount"] = [None, "TBD", "n/a"]
    df.loc[idx[3:5], "description"] = [None, "   "]
    df.loc[idx[5:7], "location"] = [None, ""]
    df.loc[idx[7], "sector"] = None
    df.loc[idx[8], "stage"] = "unknown"

    # Duplicates: same startup typed differently (upper-case, extra spaces)
    clean_rows = [i for i in range(n) if i not in idx]
    dups = df.loc[rng.sample(clean_rows, 3)].copy()
    dups["startup_name"] = dups["startup_name"].str.upper().apply(lambda x: f"  {x} ")
    return pd.concat([df, dups], ignore_index=True)


def generate_investors(seed: int) -> pd.DataFrame:
    """Create synthetic investors from the 24 hand-written profiles, with messy formatting."""
    rng = random.Random(seed + 1)
    rows = []
    for name, sectors, stages, (lo, hi), regions, thesis in INVESTOR_PROFILES:
        sep = rng.choice([";", ",", " / "])
        sector_txt = sep.join(sectors)
        if sectors == ["Generalist"]:
            sector_txt = rng.choice(["Generalist", "Sector agnostic", "all sectors"])
        sector_txt = rng.choice([sector_txt, sector_txt.lower(), sector_txt.upper()])
        stage_txt = sep.join(rng.choice(MESSY_STAGE[s]) for s in stages)
        region_txt = rng.choice([";", ",", " / "]).join(
            rng.choice([r, r.lower(), r.upper()]) for r in regions)
        rows.append({
            "investor_name": name,
            "sector_focus": sector_txt,
            "stage": stage_txt,
            "check_size": _messy_range(rng, lo, hi),
            "geography": region_txt,
            "thesis": thesis,
            "data_source": "SYNTHETIC",
        })
    df = pd.DataFrame(rows)

    # Deliberate gaps and one duplicate
    idx = rng.sample(range(len(df)), 4)
    df.loc[idx[0], "check_size"] = "undisclosed"
    df.loc[idx[1], "check_size"] = None
    df.loc[idx[2], "geography"] = ""
    df.loc[idx[3], "thesis"] = None
    dup = df.loc[[rng.choice([i for i in range(len(df)) if i not in idx])]].copy()
    dup["investor_name"] = dup["investor_name"].str.upper()
    return pd.concat([df, dup], ignore_index=True)


# =============================================================================
# 2. DATA CLEANING (Pandas)
# =============================================================================
def count_blank(series: pd.Series) -> int:
    """Number of truly empty cells (NaN or whitespace only)."""
    s = series.astype("object").where(series.notna(), "").astype(str).str.strip()
    return int((s == "").sum())


def count_placeholders(series: pd.Series) -> int:
    """Cells holding text like 'TBD', 'n/a', 'unknown' (not blank, but no real value)."""
    s = series.astype("object").where(series.notna(), "").astype(str).str.strip().str.lower()
    return int((s.isin(MISSING_TOKENS) & (s != "")).sum())


def clean_text(series: pd.Series) -> pd.Series:
    """Trim spaces, collapse repeated spaces, convert blanks/placeholders to NaN."""
    s = series.astype("object").where(series.notna(), "").astype(str).str.strip()
    s = s.str.replace(r"\s+", " ", regex=True)
    return s.mask(s.str.lower().isin(MISSING_TOKENS), np.nan)


def map_value(value, aliases: dict, fallback: str):
    """Map one raw value to its canonical label; NaN -> UNKNOWN, unmapped -> fallback."""
    if pd.isna(value):
        return UNKNOWN
    return aliases.get(_key(value), fallback)


def split_list(value) -> list:
    """Split a messy multi-value cell ('Fintech; SaaS' / 'India, SEA' / 'a / b')."""
    if pd.isna(value):
        return []
    return [p.strip() for p in re.split(r"[;,/|]", str(value)) if p.strip()]


def to_canonical_list(value, aliases: dict, fallback: str) -> str:
    """'fintech, SaaS' -> 'Fintech; SaaS' (duplicates removed, order kept)."""
    items = [map_value(p, aliases, fallback) for p in split_list(value)]
    items = list(dict.fromkeys(items))
    return "; ".join(items) if items else UNKNOWN


def parse_amount(text, default_unit: float = 1.0, default_inr: bool = False) -> float:
    """
    Convert a messy money string to USD.
    Understands: $250k, 1.2M, $1,200,000, 250K USD, Rs 2 cr, 40 lakh INR.
    Returns NaN for blanks, placeholders ('TBD') or text without a number.
    """
    if pd.isna(text):
        return np.nan
    s = str(text).lower().replace(",", "").replace("$", "").replace("\u20b9", " rs ").strip()
    if s in MISSING_TOKENS:
        return np.nan
    m = re.search(r"(\d+(?:\.\d+)?)\s*(thousand|million|crores|crore|lakhs|lakh|lac|mn|mm|cr|k|m)?\b", s)
    if not m:
        return np.nan
    units = {"k": 1e3, "thousand": 1e3, "m": 1e6, "mn": 1e6, "mm": 1e6, "million": 1e6,
             "lakh": 1e5, "lakhs": 1e5, "lac": 1e5, "cr": 1e7, "crore": 1e7, "crores": 1e7}
    unit = units.get(m.group(2), default_unit) if m.group(2) else default_unit
    value = float(m.group(1)) * unit
    is_inr = default_inr or bool(re.search(r"\b(rs|inr)\b|lakh|lac|\bcr(ore)?s?\b", s))
    if is_inr:
        value /= INR_PER_USD
    return value if value > 0 else np.nan


def parse_range(text) -> tuple:
    """'100k-500k' / '$1M to $3M' / '1-4M' -> (min_usd, max_usd); (NaN, NaN) if unusable."""
    if pd.isna(text) or str(text).strip().lower() in MISSING_TOKENS:
        return (np.nan, np.nan)
    parts = re.split(r"\s*(?:-|\u2013|\u2014|\bto\b)\s*", str(text).lower().strip())
    parts = [p for p in parts if p]
    if len(parts) != 2:
        return (np.nan, np.nan)
    hi = parse_amount(parts[1])
    # '1-4M': the low end inherits the unit/currency written on the high end
    unit_match = re.search(r"(thousand|million|crores|crore|lakhs|lakh|lac|mn|mm|cr|k|m)\b", parts[1])
    lo_text = parts[0] if re.search(r"[a-z]", parts[0]) or not unit_match else parts[0] + unit_match.group(1)
    lo = parse_amount(lo_text, default_inr=bool(re.search(r"\b(rs|inr)\b", parts[1])))
    if pd.isna(lo) or pd.isna(hi):
        return (np.nan, np.nan)
    return (min(lo, hi), max(lo, hi))


def require_columns(df: pd.DataFrame, required: list, label: str) -> None:
    """Fail early with a clear message if the CSV does not have the expected columns."""
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{label}: missing required column(s) {missing}. Found: {list(df.columns)}")


def _report(rows: list, dataset: str, check: str, column: str, before, after, note: str) -> None:
    rows.append({"dataset": dataset, "check": check, "column": column,
                 "before": before, "after": after, "note": note})


def _drop_duplicates(df: pd.DataFrame, name_col: str, id_label: str) -> pd.DataFrame:
    """Drop rows whose normalised name repeats; keep the most complete (then non-upper-case) one."""
    df = df.copy()
    df["_key"] = df[name_col].map(_key)
    df["_complete"] = df.drop(columns=["_key"]).notna().sum(axis=1)
    df["_upper"] = df[name_col].str.isupper().fillna(False)
    df["_order"] = range(len(df))
    df = (df.sort_values(["_key", "_complete", "_upper", "_order"], ascending=[True, False, True, True])
            .drop_duplicates("_key", keep="first")
            .sort_values("_order"))
    return df.drop(columns=["_key", "_complete", "_upper", "_order"])


def clean_startups(raw: pd.DataFrame, report: list) -> pd.DataFrame:
    """Clean the startup table and append before/after facts to `report`."""
    require_columns(raw, STARTUP_COLUMNS, "startups.csv")
    ds = "startups"
    df = raw.copy()
    cleaned_name = clean_text(df["startup_name"])

    # Missing / placeholder tracking BEFORE cleaning
    before_missing = {c: count_blank(raw[c]) for c in STARTUP_COLUMNS}
    placeholders = {c: count_placeholders(raw[c]) for c in STARTUP_COLUMNS}

    # Names: drop rows without a name, tidy case, drop duplicates
    df["startup_name"] = cleaned_name
    n_no_name = int(df["startup_name"].isna().sum())
    df = df.dropna(subset=["startup_name"])
    df["startup_name"] = df["startup_name"].apply(lambda x: x.title() if x.isupper() else x)
    n_before = len(df)
    df = _drop_duplicates(df, "startup_name", "startup")
    _report(report, ds, "rows_without_name_removed", "startup_name", n_no_name, 0, "rows cannot be identified")
    _report(report, ds, "duplicate_rows_removed", "startup_name", n_before, len(df),
            "same name after case/space normalisation")

    # Standardise categorical columns
    raw_sector, raw_stage, raw_loc = clean_text(df["sector"]), clean_text(df["stage"]), clean_text(df["location"])
    df["sector"] = raw_sector.apply(lambda v: map_value(v, SECTOR_ALIASES, "Other"))
    df["stage"] = raw_stage.apply(lambda v: map_value(v, STAGE_ALIASES, UNKNOWN))
    df["location"] = raw_loc.apply(
        lambda v: map_value(v, CITY_ALIASES, str(v).title() if pd.notna(v) else UNKNOWN))
    df["region"] = df["location"].map(CITY_REGION).fillna(UNKNOWN)
    for col, raw_col in [("sector", raw_sector), ("stage", raw_stage), ("location", raw_loc)]:
        changed = int((raw_col.notna() & (raw_col != df[col])).sum())
        _report(report, ds, "distinct_labels_standardized", col, int(raw_col.nunique()),
                int(df[col].replace(UNKNOWN, np.nan).nunique()),
                f"distinct spellings -> canonical labels; {changed} cells rewritten")

    # Money: parse to numeric USD (kept as NaN when unknown - never invented)
    df["ask_amount_raw"] = df["ask_amount"]
    df["ask_usd"] = df["ask_amount"].apply(parse_amount)
    _report(report, ds, "amounts_parsed_to_usd", "ask_usd",
            int(clean_text(df["ask_amount"]).notna().sum()), int(df["ask_usd"].notna().sum()),
            f"before = non-empty raw texts, after = numeric USD values "
            f"($/k/M/Rs/lakh/crore handled, 1 USD = {INR_PER_USD:g} INR)")

    # Description: stays missing if missing (no fabricated text)
    df["description"] = clean_text(df["description"])

    # Unique IDs
    df = df.reset_index(drop=True)
    df.insert(0, "startup_id", [f"S{i:03d}" for i in range(1, len(df) + 1)])
    _report(report, ds, "ids_added", "startup_id", 0, len(df), "unique IDs S001...")

    after_missing = {
        "startup_name": int(df["startup_name"].isna().sum()),
        "sector": int((df["sector"] == UNKNOWN).sum()),
        "stage": int((df["stage"] == UNKNOWN).sum()),
        "location": int((df["location"] == UNKNOWN).sum()),
        "ask_amount": int(df["ask_usd"].isna().sum()),
        "description": int(df["description"].isna().sum()),
    }
    for col in STARTUP_COLUMNS:
        _report(report, ds, "missing_values", col, before_missing[col], after_missing[col],
                "after = blank + placeholders (e.g. TBD, n/a) + unparseable; values are NOT imputed")
        if placeholders[col]:
            _report(report, ds, "placeholders_converted_to_missing", col, placeholders[col], 0,
                    "text such as 'TBD', 'n/a', 'unknown' treated as missing")

    keep = ["startup_id", "startup_name", "sector", "stage", "location", "region",
            "ask_usd", "ask_amount_raw", "description"]
    if "data_source" in df.columns:
        keep.append("data_source")
    return df[keep]


def clean_investors(raw: pd.DataFrame, report: list) -> pd.DataFrame:
    """Clean the investor table and append before/after facts to `report`."""
    require_columns(raw, INVESTOR_COLUMNS, "investors.csv")
    ds = "investors"
    df = raw.copy()
    before_missing = {c: count_blank(raw[c]) for c in INVESTOR_COLUMNS}
    placeholders = {c: count_placeholders(raw[c]) for c in INVESTOR_COLUMNS}

    df["investor_name"] = clean_text(df["investor_name"])
    n_no_name = int(df["investor_name"].isna().sum())
    df = df.dropna(subset=["investor_name"])
    df["investor_name"] = df["investor_name"].apply(lambda x: x.title() if x.isupper() else x)
    n_before = len(df)
    df = _drop_duplicates(df, "investor_name", "investor")
    _report(report, ds, "rows_without_name_removed", "investor_name", n_no_name, 0, "rows cannot be identified")
    _report(report, ds, "duplicate_rows_removed", "investor_name", n_before, len(df),
            "same name after case/space normalisation")

    raw_sector, raw_stage, raw_geo = df["sector_focus"].copy(), df["stage"].copy(), df["geography"].copy()
    df["sector_focus"] = df["sector_focus"].apply(lambda v: to_canonical_list(v, SECTOR_ALIASES, "Other"))
    df["stage"] = df["stage"].apply(lambda v: to_canonical_list(v, STAGE_ALIASES, UNKNOWN))
    df["geography"] = df["geography"].apply(lambda v: to_canonical_list(v, REGION_ALIASES, "Other"))
    for col, raw_col in [("sector_focus", raw_sector), ("stage", raw_stage), ("geography", raw_geo)]:
        raw_clean = clean_text(raw_col)
        changed = int((raw_clean.notna() & (raw_clean != df[col])).sum())
        canon = {x for v in df[col] for x in split_list(v)} - {UNKNOWN}
        _report(report, ds, "distinct_labels_standardized", col, int(raw_clean.nunique()), len(canon),
                f"distinct raw cell texts -> distinct canonical labels; {changed} cells rewritten")

    ranges = df["check_size"].apply(parse_range)
    df["check_min_usd"] = ranges.apply(lambda t: t[0])
    df["check_max_usd"] = ranges.apply(lambda t: t[1])
    _report(report, ds, "amounts_parsed_to_usd", "check_size",
            int(clean_text(df["check_size"]).notna().sum()), int(df["check_min_usd"].notna().sum()),
            "before = non-empty raw ranges, after = ranges split into numeric min/max USD")

    df["thesis"] = clean_text(df["thesis"])
    df = df.reset_index(drop=True)
    df.insert(0, "investor_id", [f"I{i:03d}" for i in range(1, len(df) + 1)])
    _report(report, ds, "ids_added", "investor_id", 0, len(df), "unique IDs I001...")

    after_missing = {
        "investor_name": int(df["investor_name"].isna().sum()),
        "sector_focus": int((df["sector_focus"] == UNKNOWN).sum()),
        "stage": int((df["stage"] == UNKNOWN).sum()),
        "check_size": int(df["check_min_usd"].isna().sum()),
        "geography": int((df["geography"] == UNKNOWN).sum()),
        "thesis": int(df["thesis"].isna().sum()),
    }
    for col in INVESTOR_COLUMNS:
        _report(report, ds, "missing_values", col, before_missing[col], after_missing[col],
                "after = blank + placeholders (e.g. undisclosed) + unparseable; values are NOT imputed")
        if placeholders[col]:
            _report(report, ds, "placeholders_converted_to_missing", col, placeholders[col], 0,
                    "text such as 'undisclosed', 'unknown' treated as missing")

    keep = ["investor_id", "investor_name", "sector_focus", "stage", "check_min_usd",
            "check_max_usd", "geography", "thesis"]
    if "data_source" in df.columns:
        keep.append("data_source")
    return df[keep]


# =============================================================================
# 3. SEMANTIC SIMILARITY (Sentence Transformers + scikit-learn)
# =============================================================================
def compute_semantic_matrix(startup_texts: list, investor_texts: list, require_model: bool = False):
    """
    Cosine similarity between every startup description and every investor thesis.

    Only description and thesis text are used, so semantic similarity stays
    independent from the structured scores (sector/stage/size/geography).
    Rows/columns with missing text are NaN (never guessed).
    Returns (matrix[n_startups, n_investors], backend_name).
    """
    from sklearn.metrics.pairwise import cosine_similarity

    def valid(texts):
        return [i for i, t in enumerate(texts) if isinstance(t, str) and t.strip()]

    s_idx, i_idx = valid(startup_texts), valid(investor_texts)
    s_docs, i_docs = [startup_texts[i] for i in s_idx], [investor_texts[i] for i in i_idx]
    if not s_docs or not i_docs:
        raise ValueError("No usable descriptions/theses found - cannot compute semantic similarity.")

    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(MODEL_NAME)
        s_emb = model.encode(s_docs, normalize_embeddings=True, show_progress_bar=False)
        i_emb = model.encode(i_docs, normalize_embeddings=True, show_progress_bar=False)
        backend = f"sentence-transformers/{MODEL_NAME}"
    except Exception as exc:  # missing package, no internet for first download, etc.
        if require_model:
            raise RuntimeError(
                f"Could not load '{MODEL_NAME}' ({type(exc).__name__}: {exc}). "
                "Install with: pip install sentence-transformers  (first run needs internet "
                "to download ~90 MB of model files).") from exc
        LOG.warning("Sentence Transformers unavailable (%s). Falling back to TF-IDF so the "
                    "pipeline still runs. Results are labelled 'tfidf-fallback'. "
                    "Use --require_model to forbid this.", type(exc).__name__)
        from sklearn.feature_extraction.text import TfidfVectorizer
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit(s_docs + i_docs)
        s_emb, i_emb = vec.transform(s_docs), vec.transform(i_docs)
        backend = "tfidf-fallback"

    sims = np.clip(cosine_similarity(s_emb, i_emb), 0.0, 1.0)  # keep scores in [0, 1]
    full = np.full((len(startup_texts), len(investor_texts)), np.nan)
    full[np.ix_(s_idx, i_idx)] = sims
    return full, backend


# =============================================================================
# 4. STRUCTURED COMPATIBILITY SCORES  (each returns 0..1, or NaN if unknown)
# =============================================================================
def score_sector(startup_sector: str, investor_sectors: list) -> float:
    if startup_sector == UNKNOWN or not investor_sectors or investor_sectors == [UNKNOWN]:
        return np.nan
    if startup_sector in investor_sectors:
        return 1.0
    return GENERALIST_SECTOR_SCORE if "Generalist" in investor_sectors else 0.0


def score_stage(startup_stage: str, investor_stages: list) -> float:
    if startup_stage == UNKNOWN or not investor_stages or investor_stages == [UNKNOWN]:
        return np.nan
    known = [s for s in investor_stages if s in STAGE_ORDER]
    if startup_stage in known:
        return 1.0
    if startup_stage in STAGE_ORDER and any(
            abs(STAGE_ORDER.index(startup_stage) - STAGE_ORDER.index(s)) == 1 for s in known):
        return ADJACENT_STAGE_SCORE
    return 0.0


def score_check_size(ask: float, check_min: float, check_max: float) -> float:
    """
    1.0 if the ask lies between the investor's minimum cheque and
    CO_INVEST_MULTIPLE x maximum cheque (a round can have several investors).
    Outside that band the score falls with the (log10) distance.
    """
    if pd.isna(ask) or pd.isna(check_min) or pd.isna(check_max):
        return np.nan
    upper = check_max * CO_INVEST_MULTIPLE
    if check_min <= ask <= upper:
        return 1.0
    gap = abs(np.log10(ask / (check_min if ask < check_min else upper)))
    return float(max(0.0, 1.0 - CHECK_DECAY * gap))


def score_geography(startup_region: str, investor_regions: list) -> float:
    if startup_region == UNKNOWN or not investor_regions or investor_regions == [UNKNOWN]:
        return np.nan
    return 1.0 if ("Global" in investor_regions or startup_region in investor_regions) else 0.0


# =============================================================================
# 5. FINAL SCORE + EXPLANATION
# =============================================================================
def validate_weights(weights: dict) -> dict:
    """Weights must contain the 5 expected keys, be >= 0 and sum to 1."""
    if set(weights) != set(DEFAULT_WEIGHTS):
        raise ValueError(f"Weights must have exactly these keys: {sorted(DEFAULT_WEIGHTS)}")
    if any(w < 0 for w in weights.values()):
        raise ValueError("Weights cannot be negative.")
    total = sum(weights.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Weights must add up to 1.0 (currently {total:.4f}).")
    return weights


def parse_weights_arg(text: str | None) -> dict:
    """Parse 'semantic=0.5,sector=0.2,stage=0.1,check_size=0.1,geography=0.1'."""
    if not text:
        return dict(DEFAULT_WEIGHTS)
    try:
        pairs = [p.split("=") for p in text.split(",")]
        weights = {k.strip(): float(v) for k, v in pairs}
    except ValueError as exc:
        raise ValueError("Bad --weights format. Example: semantic=0.4,sector=0.2,stage=0.15,"
                         "check_size=0.15,geography=0.1") from exc
    return validate_weights(weights)


def fmt_usd(value: float) -> str:
    if pd.isna(value):
        return "n/a"
    return f"${value / 1e6:.1f}M" if value >= 1e6 else f"${value / 1e3:.0f}K"


def build_explanation(s: pd.Series, inv: pd.Series, sc: dict) -> str:
    """Plain-English reasons for one startup-investor pair."""
    parts = []
    if pd.isna(sc["semantic"]):
        parts.append("semantic similarity unavailable (missing description or thesis)")
    else:
        level = "high" if sc["semantic"] >= 0.5 else "moderate" if sc["semantic"] >= 0.3 else "low"
        parts.append(f"description-thesis semantic similarity {sc['semantic']:.2f} ({level})")

    if pd.isna(sc["sector"]):
        parts.append("sector fit unverified (sector unknown)")
    elif sc["sector"] == 1.0:
        parts.append(f"sector {s['sector']} is in the investor's focus ({inv['sector_focus']})")
    elif sc["sector"] == GENERALIST_SECTOR_SCORE:
        parts.append("investor is sector-agnostic (partial sector credit)")
    else:
        parts.append(f"sector {s['sector']} is outside the investor's focus ({inv['sector_focus']})")

    if pd.isna(sc["stage"]):
        parts.append("stage fit unverified (stage unknown)")
    elif sc["stage"] == 1.0:
        parts.append(f"stage {s['stage']} matches the investor's stages ({inv['stage']})")
    elif sc["stage"] > 0:
        parts.append(f"stage {s['stage']} is one step from the investor's stages ({inv['stage']})")
    else:
        parts.append(f"stage {s['stage']} is outside the investor's stages ({inv['stage']})")

    if pd.isna(sc["check_size"]):
        parts.append("check-size fit unverified (ask or investor range unknown)")
    elif sc["check_size"] == 1.0:
        rng_txt = f"{fmt_usd(inv['check_min_usd'])}-{fmt_usd(inv['check_max_usd'])}"
        if s["ask_usd"] <= inv["check_max_usd"]:
            parts.append(f"ask {fmt_usd(s['ask_usd'])} fits cheque range {rng_txt}")
        else:
            parts.append(f"ask {fmt_usd(s['ask_usd'])} exceeds one cheque ({rng_txt}) but is within "
                         f"{CO_INVEST_MULTIPLE:g}x, so co-investing is plausible")
    else:
        parts.append(f"ask {fmt_usd(s['ask_usd'])} is outside cheque range "
                     f"{fmt_usd(inv['check_min_usd'])}-{fmt_usd(inv['check_max_usd'])}")

    if pd.isna(sc["geography"]):
        parts.append("geography fit unverified (location unknown)")
    elif sc["geography"] == 1.0:
        parts.append(f"{s['region']} is covered by the investor ({inv['geography']})")
    else:
        parts.append(f"{s['region']} is not in the investor's geography ({inv['geography']})")
    return "; ".join(parts) + "."


def match_quality(final: float, coverage: float) -> str:
    """Heuristic label. 'Needs verification' = too much information is missing."""
    if coverage < MIN_INFO_COVERAGE:
        return "Needs verification"
    if final >= STRONG_THRESHOLD:
        return "Strong"
    return "Moderate" if final >= MODERATE_THRESHOLD else "Weak"


def score_all_pairs(startups: pd.DataFrame, investors: pd.DataFrame, weights: dict,
                    require_model: bool = False):
    """Score every startup against every investor. Returns (pairs_df, backend)."""
    sem, backend = compute_semantic_matrix(startups["description"].tolist(),
                                           investors["thesis"].tolist(), require_model)
    inv_lists = {
        i: (split_list(r["sector_focus"]), split_list(r["stage"]), split_list(r["geography"]))
        for i, r in investors.iterrows()
    }
    rows = []
    for si, s in startups.iterrows():
        for ii, inv in investors.iterrows():
            sectors, stages, geos = inv_lists[ii]
            sc = {
                "semantic": sem[si, ii],
                "sector": score_sector(s["sector"], sectors),
                "stage": score_stage(s["stage"], stages),
                "check_size": score_check_size(s["ask_usd"], inv["check_min_usd"], inv["check_max_usd"]),
                "geography": score_geography(s["region"], geos),
            }
            # Unknown (NaN) components earn NO credit - they never help a match.
            final = sum(weights[k] * (0.0 if pd.isna(v) else v) for k, v in sc.items())
            coverage = sum(weights[k] for k, v in sc.items() if not pd.isna(v))
            rows.append({
                "startup_id": s["startup_id"], "startup_name": s["startup_name"], "startup_sector": s["sector"],
                "investor_id": inv["investor_id"], "investor_name": inv["investor_name"],
                "semantic_score": sc["semantic"], "sector_score": sc["sector"],
                "stage_score": sc["stage"], "check_size_score": sc["check_size"],
                "geography_score": sc["geography"], "final_score": final,
                "info_coverage": coverage, "match_quality": match_quality(final, coverage),
                "explanation": build_explanation(s, inv, sc), "embedding_backend": backend,
            })
    return pd.DataFrame(rows), backend


def top_k_matches(pairs: pd.DataFrame, k: int) -> pd.DataFrame:
    """Best k investors per startup (ties broken by semantic score, then investor_id)."""
    pairs = pairs.assign(_sem=pairs["semantic_score"].fillna(-1))
    pairs = pairs.sort_values(["startup_id", "final_score", "_sem", "investor_id"],
                              ascending=[True, False, False, True])
    top = pairs.groupby("startup_id", sort=False).head(k).drop(columns="_sem").copy()
    top["rank"] = top.groupby("startup_id").cumcount() + 1
    cols = ["startup_id", "startup_name", "rank", "investor_id", "investor_name", "semantic_score",
            "sector_score", "stage_score", "check_size_score", "geography_score", "final_score",
            "info_coverage", "match_quality", "explanation", "embedding_backend"]
    top = top[cols].reset_index(drop=True)
    score_cols = [c for c in cols if c.endswith("_score") or c == "info_coverage"]
    top[score_cols] = top[score_cols].round(4)
    return top


# =============================================================================
# 6. VISUALISATIONS
# =============================================================================
def make_plots(top: pd.DataFrame, pairs: pd.DataFrame, startups: pd.DataFrame, plot_dir: Path) -> list:
    """Save 3 PNG charts. A plotting problem is logged but never stops the pipeline."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        LOG.warning("matplotlib not installed - skipping charts (pip install matplotlib).")
        return []
    plot_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    best = top[top["rank"] == 1].sort_values("final_score", ascending=False).head(15)

    try:  # 1) strongest startup -> investor pairs
        fig, ax = plt.subplots(figsize=(10, 6))
        labels = (best["startup_name"] + "  \u2192  " + best["investor_name"])[::-1]
        ax.barh(labels, best["final_score"][::-1], color="#3b6fb6")
        ax.set_xlim(0, 1)
        ax.set_xlabel("Final matching score (0-1)")
        ax.set_title("Top 15 startup-investor matches (rank-1 investor per startup)")
        for y, v in enumerate(best["final_score"][::-1]):
            ax.text(v + 0.01, y, f"{v:.2f}", va="center", fontsize=8)
        fig.tight_layout()
        fig.savefig(plot_dir / "top_matching_scores.png", dpi=150)
        plt.close(fig)
        saved.append("top_matching_scores.png")
    except Exception as exc:
        LOG.warning("Chart 1 failed: %s", exc)

    try:  # 2) sector-wise analysis
        sector_of = startups.set_index("startup_id")["sector"]
        t = top.assign(sector=top["startup_id"].map(sector_of))
        grp = t.groupby("sector")["final_score"].mean()
        grp1 = t[t["rank"] == 1].groupby("sector")["final_score"].mean()
        counts = startups["sector"].value_counts()
        order = grp.sort_values(ascending=False).index
        fig, ax = plt.subplots(figsize=(10, 5.5))
        x = np.arange(len(order))
        ax.bar(x - 0.2, grp1.reindex(order), 0.4, label="Rank-1 match", color="#3b6fb6")
        ax.bar(x + 0.2, grp.reindex(order), 0.4, label="Average of top matches", color="#e08a2c")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{s}\n(n={counts.get(s, 0)})" for s in order])
        ax.set_ylim(0, 1)
        ax.set_ylabel("Mean final score")
        ax.set_title("Matching score by startup sector")
        ax.legend()
        fig.tight_layout()
        fig.savefig(plot_dir / "sector_matching_analysis.png", dpi=150)
        plt.close(fig)
        saved.append("sector_matching_analysis.png")
    except Exception as exc:
        LOG.warning("Chart 2 failed: %s", exc)

    try:  # 3) score distribution
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.hist(pairs["final_score"], bins=25, alpha=0.6, color="#9aa7b8", label="All startup-investor pairs")
        ax.hist(top["final_score"], bins=25, alpha=0.8, color="#3b6fb6", label="Top-3 recommendations")
        ax.set_xlabel("Final matching score")
        ax.set_ylabel("Number of pairs")
        ax.set_title("Distribution of matching scores")
        ax.legend()
        fig.tight_layout()
        fig.savefig(plot_dir / "score_distribution.png", dpi=150)
        plt.close(fig)
        saved.append("score_distribution.png")
    except Exception as exc:
        LOG.warning("Chart 3 failed: %s", exc)
    return saved


# =============================================================================
# 7. PIPELINE + CLI
# =============================================================================
def read_raw_csv(path: Path) -> pd.DataFrame:
    """Read a CSV exactly as written (strings only) so cleaning sees the real mess."""
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    except FileNotFoundError:
        raise FileNotFoundError(f"Input file not found: {path}") from None
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise ValueError(f"Could not read {path.name}: {exc}") from exc
    if df.empty:
        raise ValueError(f"{path.name} contains no rows.")
    return df


def run_pipeline(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    weights = parse_weights_arg(args.weights)
    LOG.info("Weights: %s", weights)

    s_path, i_path = data_dir / "startups.csv", data_dir / "investors.csv"
    if args.regenerate or not s_path.exists():
        generate_startups(args.n_startups, args.seed).to_csv(s_path, index=False)
        LOG.info("Generated SYNTHETIC startups -> %s", s_path)
    if args.regenerate or not i_path.exists():
        generate_investors(args.seed).to_csv(i_path, index=False)
        LOG.info("Generated SYNTHETIC investors -> %s", i_path)

    raw_s, raw_i = read_raw_csv(s_path), read_raw_csv(i_path)
    LOG.info("Loaded raw data: %d startups, %d investors", len(raw_s), len(raw_i))

    report: list = []
    startups = clean_startups(raw_s, report)
    investors = clean_investors(raw_i, report)
    if startups.empty or investors.empty:
        raise ValueError("No records left after cleaning.")
    LOG.info("Cleaned data: %d startups, %d investors", len(startups), len(investors))
    if not (30 <= len(startups) <= 50 and 20 <= len(investors) <= 30):
        LOG.warning("Dataset size (%d startups / %d investors) is outside the assignment range "
                    "(30-50 / 20-30).", len(startups), len(investors))

    startups.to_csv(data_dir / "cleaned_startups.csv", index=False)
    investors.to_csv(data_dir / "cleaned_investors.csv", index=False)
    pd.DataFrame(report).to_csv(data_dir / "cleaning_report.csv", index=False)

    pairs, backend = score_all_pairs(startups, investors, weights, args.require_model)
    top = top_k_matches(pairs, args.top_k)
    out_name = f"top{args.top_k}_matches.csv"
    top.to_csv(data_dir / out_name, index=False)
    LOG.info("Embedding backend: %s", backend)

    saved = [] if args.no_plots else make_plots(top, pairs, startups, data_dir / "plots")

    print("\nSample of recommendations (rank 1):")
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.max_colwidth", 28):
        print(top[top["rank"] == 1][["startup_name", "investor_name", "semantic_score",
                                    "sector_score", "stage_score", "check_size_score",
                                    "geography_score", "final_score", "match_quality"]]
              .head(8).to_string(index=False))
    print(f"\nDone. Files written to: {data_dir.resolve()}")
    for f in ["startups.csv", "investors.csv", "cleaned_startups.csv", "cleaned_investors.csv",
              "cleaning_report.csv", out_name]:
        print(f"  - {f}")
    for f in saved:
        print(f"  - plots/{f}")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AI-based startup-investor matching (synthetic data).")
    p.add_argument("--data_dir", default="data", help="Folder for all input and output files (default: data)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed for data generation")
    p.add_argument("--n_startups", type=int, default=40, help="Unique synthetic startups to create (30-47)")
    p.add_argument("--top_k", type=int, default=3, help="Matches to keep per startup (default 3)")
    p.add_argument("--weights", help="e.g. semantic=0.4,sector=0.2,stage=0.15,check_size=0.15,geography=0.1")
    p.add_argument("--regenerate", action="store_true", help="Overwrite startups.csv/investors.csv with new synthetic data")
    p.add_argument("--require_model", action="store_true", help="Fail instead of using the TF-IDF fallback")
    p.add_argument("--no_plots", action="store_true", help="Skip chart creation")
    args = p.parse_args(argv)
    if not 30 <= args.n_startups <= 47:
        p.error("--n_startups must be between 30 and 47 (keeps raw data within 50 rows)")
    if args.top_k < 1:
        p.error("--top_k must be at least 1")
    return args


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    try:
        run_pipeline(args)
        return 0
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        LOG.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
