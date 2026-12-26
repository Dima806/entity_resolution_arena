"""The true underlying population: a fixed set of people, each a distinct real-world entity.

These are the ground truth. :mod:`src.generate.corrupt` writes each entity into the record set
several times under realistic corruptions, keeping ``entity_id`` as the hidden match label.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import Settings

# Small, self-contained name pools (no Faker dependency, fully offline and seeded).
FIRST_NAMES: list[str] = [
    "Robert",
    "William",
    "Richard",
    "Elizabeth",
    "Margaret",
    "Katherine",
    "Michael",
    "Christopher",
    "Jennifer",
    "Patricia",
    "Thomas",
    "Charles",
    "Joseph",
    "Daniel",
    "Matthew",
    "Anthony",
    "Deborah",
    "Nicholas",
    "Jonathan",
    "Benjamin",
    "Samuel",
    "Alexander",
    "Rebecca",
    "Stephanie",
    "Victoria",
    "Theodore",
    "Edward",
    "Frederick",
    "Gregory",
    "Lawrence",
    "Vincent",
    "Raymond",
    "Eugene",
    "Barbara",
    "Susan",
    "Dorothy",
    "Nancy",
    "Sandra",
    "Carol",
    "Sharon",
    "Cynthia",
    "Angela",
    "Kenneth",
    "Timothy",
    "Ronald",
    "Jeffrey",
    "Dennis",
    "Walter",
    "Patrick",
    "Peter",
    "Harold",
    "Abigail",
    "Caroline",
    "Josephine",
    "Madeline",
    "Genevieve",
    "Penelope",
    "Veronica",
    "Beatrice",
]

LAST_NAMES: list[str] = [
    "Smith",
    "Johnson",
    "Williams",
    "Brown",
    "Jones",
    "Garcia",
    "Miller",
    "Davis",
    "Rodriguez",
    "Martinez",
    "Hernandez",
    "Lopez",
    "Gonzalez",
    "Wilson",
    "Anderson",
    "Thomas",
    "Taylor",
    "Moore",
    "Jackson",
    "Martin",
    "Thompson",
    "White",
    "Harris",
    "Clark",
    "Lewis",
    "Robinson",
    "Walker",
    "Young",
    "Allen",
    "King",
    "Wright",
    "Scott",
    "Hill",
    "Green",
    "Adams",
    "Baker",
    "Nelson",
    "Carter",
    "Mitchell",
    "Campbell",
    "Roberts",
    "Phillips",
    "Evans",
    "Turner",
    "Parker",
    "Collins",
    "Edwards",
    "Stewart",
    "Morris",
    "Murphy",
    "Cook",
    "Bailey",
    "Cooper",
    "Richardson",
    "Cox",
    "Howard",
    "Ward",
    "Peterson",
    "Gray",
    "Ramirez",
    "Watson",
    "Brooks",
    "Sanders",
    "Bennett",
]

# Alternative surnames used for the maiden / married-name corruption.
ALT_LAST_NAMES: list[str] = [
    "Fairweather",
    "Ashworth",
    "Blackwood",
    "Hollis",
    "Marsden",
    "Pennington",
    "Rutherford",
    "Sinclair",
    "Whitfield",
    "Abernathy",
    "Caldwell",
    "Donnelly",
    "Ellsworth",
    "Fitzgerald",
]

CITIES: list[str] = [
    "Springfield",
    "Riverside",
    "Fairview",
    "Franklin",
    "Greenville",
    "Bristol",
    "Clinton",
    "Georgetown",
    "Salem",
    "Madison",
    "Arlington",
    "Ashland",
    "Burlington",
    "Manchester",
    "Oxford",
    "Dayton",
    "Hudson",
    "Milton",
    "Newport",
    "Kingston",
    "Lexington",
    "Clayton",
    "Auburn",
    "Dover",
    "Marion",
    "Oakdale",
    "Winchester",
    "Cedar Falls",
    "Glendale",
    "Lakewood",
    "Pinecrest",
    "Fairmont",
]

STREET_NAMES: list[str] = [
    "Maple",
    "Oak",
    "Pine",
    "Cedar",
    "Elm",
    "Washington",
    "Lincoln",
    "Jefferson",
    "Highland",
    "Sunset",
    "Lakeview",
    "Hillcrest",
    "Riverside",
    "Meadow",
    "Franklin",
    "Church",
    "Spring",
    "Chestnut",
    "Walnut",
    "Willow",
    "Birch",
    "Sycamore",
    "Monroe",
    "Jackson",
    "Madison",
    "Dogwood",
    "Bridge",
    "Mill",
    "Park",
    "Union",
    "Court",
    "Center",
    "Forest",
    "Ridge",
    "Valley",
    "Garden",
]

STREET_TYPES: list[str] = [
    "Street",
    "Avenue",
    "Road",
    "Lane",
    "Drive",
    "Boulevard",
    "Court",
    "Place",
]

EMAIL_DOMAINS: list[str] = [
    "gmail.com",
    "yahoo.com",
    "outlook.com",
    "hotmail.com",
    "icloud.com",
    "proton.me",
    "aol.com",
]

# Nickname map used by the nickname corruption (first name -> common informal form).
NICKNAMES: dict[str, str] = {
    "Robert": "Bob",
    "William": "Bill",
    "Richard": "Rick",
    "Elizabeth": "Liz",
    "Margaret": "Maggie",
    "Katherine": "Katie",
    "Michael": "Mike",
    "Christopher": "Chris",
    "Jennifer": "Jen",
    "Patricia": "Patty",
    "Thomas": "Tom",
    "Charles": "Charlie",
    "Joseph": "Joe",
    "Daniel": "Dan",
    "Matthew": "Matt",
    "Anthony": "Tony",
    "Deborah": "Debbie",
    "Nicholas": "Nick",
    "Jonathan": "Jon",
    "Benjamin": "Ben",
    "Samuel": "Sam",
    "Alexander": "Alex",
    "Rebecca": "Becky",
    "Stephanie": "Steph",
    "Victoria": "Vicky",
    "Theodore": "Ted",
    "Edward": "Ed",
    "Frederick": "Fred",
    "Gregory": "Greg",
    "Lawrence": "Larry",
    "Vincent": "Vince",
    "Raymond": "Ray",
    "Eugene": "Gene",
    "Barbara": "Barb",
    "Susan": "Sue",
    "Dorothy": "Dot",
    "Nancy": "Nan",
    "Sandra": "Sandy",
    "Timothy": "Tim",
    "Ronald": "Ron",
    "Jeffrey": "Jeff",
    "Dennis": "Denny",
    "Patrick": "Pat",
    "Peter": "Pete",
    "Kenneth": "Ken",
    "Abigail": "Abby",
    "Caroline": "Carrie",
    "Josephine": "Josie",
    "Madeline": "Maddie",
    "Penelope": "Penny",
}

# Record columns, in display order. ``entity_id`` is the hidden ground-truth match label.
RECORD_FIELDS: list[str] = [
    "first_name",
    "last_name",
    "email",
    "phone",
    "street",
    "city",
    "postcode",
    "dob",
]


def _unique_email(first: str, last: str, rng: np.random.Generator, used: set[str]) -> str:
    """Build a lowercase email that is unique across the population."""
    domain = rng.choice(EMAIL_DOMAINS)
    local = f"{first}.{last}".lower()
    candidate = f"{local}@{domain}"
    suffix = 1
    while candidate in used:
        suffix += 1
        candidate = f"{local}{suffix}@{domain}"
    used.add(candidate)
    return candidate


def generate_entities(settings: Settings) -> pd.DataFrame:
    """Generate the true population as one row per entity, keyed by ``entity_id``.

    Emails are unique per entity, so email equality implies the same entity: that is what gives
    exact match its near-perfect precision (and, once emails drift, its terrible recall).
    """
    rng = np.random.default_rng(settings.seed)
    n = settings.population.n_entities
    used_emails: set[str] = set()
    rows: list[dict[str, object]] = []
    for eid in range(n):
        first = str(rng.choice(FIRST_NAMES))
        last = str(rng.choice(LAST_NAMES))
        street = (
            f"{int(rng.integers(1, 9999))} {rng.choice(STREET_NAMES)} {rng.choice(STREET_TYPES)}"
        )
        city = str(rng.choice(CITIES))
        postcode = f"{int(rng.integers(1000, 99999)):05d}"
        phone_digits = f"{int(rng.integers(2000000000, 9999999999))}"
        phone = f"({phone_digits[:3]}) {phone_digits[3:6]}-{phone_digits[6:]}"
        year = int(rng.integers(1950, 2004))
        month = int(rng.integers(1, 13))
        day = int(rng.integers(1, 29))
        rows.append(
            {
                "entity_id": eid,
                "first_name": first,
                "last_name": last,
                "email": _unique_email(first, last, rng, used_emails),
                "phone": phone,
                "street": street,
                "city": city,
                "postcode": postcode,
                "dob": f"{year:04d}-{month:02d}-{day:02d}",
            }
        )
    return pd.DataFrame(rows, columns=pd.Index(["entity_id", *RECORD_FIELDS]))
