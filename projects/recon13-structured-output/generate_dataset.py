#!/usr/bin/env python3
"""Candidate #13 — Small-Model Structured-Output Reliability: dataset generator.

Builds a fully synthetic dataset by template + slot-fill, so every label is
exact by construction (no teacher-model guesses, no human labelling).

Three task families (fixed set of everyday structured tasks):
  A. classify   — message -> 1 of 77 labels (11 domains x 7 intents)
  B. entities   — short text -> named-entity JSON (person/org/date/amount/
                  location/product/order_id; absent fields are null)
  C. toolcall   — natural request + tool schema -> tool-call JSON

Input format (identical for train and eval, see build_prompt):
  free text + JSON schema. Output: ONLY the JSON object, no fences, no prose.

Disjointness (held-out is sealed by construction, not by luck):
  * Slot-value pools are split: train pool vs eval pool have zero overlap
    (names, products, cities, order-id ranges, dates).
  * Template variants are split: each (domain, intent) / tool has 6 phrasing
    templates; templates 0-4 are train-only, template 5 is eval-only.
    Entity templates: 8 train-only phrasings, 4 eval-only phrasings.
  * Generation seeds differ (train seed 20261207, eval seed 20261208) and
    the eval file is written once and hashed; the training run must never
    read data/eval.jsonl.

Sizes (DESIGN, frozen in MANIFEST-FROZEN.md):
  train 4,500 rows (A 1,800 / B 1,350 / C 1,350)
  eval     500 rows (A   200 / B   150 / C   150)

Stdlib only. Deterministic: re-running reproduces byte-identical files.
Usage: python3 generate_dataset.py [--out DIR] [--regenerate]
"""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "data"

TRAIN_SEED = 20261207
EVAL_SEED = 20261208

# --------------------------------------------------------------------------
# Shared slot pools — train / eval disjoint by construction
# --------------------------------------------------------------------------
PRODUCTS_TRAIN = ["wireless headphones", "mechanical keyboard", "standing desk",
                  "bluetooth speaker", "laptop stand", "webcam", "monitor arm",
                  "usb-c hub", "noise-cancelling earbuds", "tablet case",
                  "gaming mouse", "portable charger", "smart watch", "desk lamp",
                  "office chair", "external ssd", "wifi router", "printer",
                  "coffee maker", "air purifier"]
PRODUCTS_EVAL = ["electric kettle", "robot vacuum", "folding bike",
                 "espresso machine", "soundbar", "drawing tablet",
                 "mini fridge", "projector", "treadmill desk", "air fryer"]

NAMES_TRAIN = ["Maria Lopez", "James Carter", "Priya Patel", "David Kim",
               "Sofia Reyes", "Tom Becker", "Aisha Khan", "Lucas Meyer",
               "Emma Novak", "Noah Williams", "Lena Fischer", "Omar Haddad",
               "Grace Chen", "Felix Braun", "Nina Petrova", "Sam Okafor",
               "Julia Costa", "Ben Turner", "Anya Sharma", "Chris Doyle"]
NAMES_EVAL = ["Rosa Medina", "Victor Hale", "Mei Tanaka", "Anders Lund",
              "Zoe Alvarez", "Kofi Mensah", "Hana Sato", "Pavel Novak",
              "Iris Duarte", "Marco Silva"]

ORGS_TRAIN = ["Northwind Retail", "BluePeak Logistics", "Summit Bank",
              "Harbor Health", "BrightPath Travel", "Atlas Foods",
              "Copperline Telecom", "Juniper Legal"]
ORGS_EVAL = ["Redwood Outfitters", "Silverline Air", "Beacon Insurance",
             "Maple & Main Realty"]

CITIES_TRAIN = ["Miami", "Austin", "Denver", "Seattle", "Boston", "Atlanta",
                "Chicago", "Portland", "Dallas", "Phoenix"]
CITIES_EVAL = ["Nashville", "Raleigh", "Tucson", "Boise", "Fresno", "Tulsa"]

DATES_TRAIN = ["2026-11-03", "2026-11-14", "2026-11-21", "2026-11-28",
               "2026-12-01", "2026-12-05", "2026-12-09", "2026-12-12"]
DATES_EVAL = ["2026-12-15", "2026-12-18", "2026-12-22", "2027-01-04",
              "2027-01-09", "2027-01-13"]

AMOUNTS_TRAIN = ["49.99", "129.00", "24.50", "349.99", "89.95", "15.00",
                 "210.00", "59.99"]
AMOUNTS_EVAL = ["74.25", "199.50", "32.75", "449.00", "119.95", "68.40"]

SERVICES = ["oil change", "dental cleaning", "haircut", "tax consultation",
            "plumbing repair", "car inspection"]
CATEGORIES = ["electronics", "home", "sports", "kitchen", "office", "travel"]

# --------------------------------------------------------------------------
# Task A — classification: 11 domains x 7 intents = 77 labels
# --------------------------------------------------------------------------
DOMAINS = {
    "billing": ["invoice", "charge on my card", "monthly bill", "payment",
                "billing statement"],
    "shipping": ["delivery", "shipment", "package", "tracking number",
                 "parcel"],
    "account": ["account", "login", "password", "profile", "username"],
    "technical": ["app", "website", "error message", "software", "device"],
    "refund": ["refund", "money back", "repayment", "reimbursement"],
    "subscription": ["subscription", "membership", "plan", "renewal"],
    "product": ["product", "item", "order", "purchase", "goods"],
    "appointment": ["appointment", "booking", "reservation", "meeting time"],
    "feedback": ["service", "experience", "quality", "support team"],
    "security": ["security", "suspicious activity", "fraud alert",
                 "unauthorised access"],
    "warranty": ["warranty", "guarantee", "repair coverage", "replacement"],
}
INTENTS = {
    # intent -> 6 phrasing templates; {d} = domain noun phrase, {s} = slot
    "question": [
        "Can you tell me about the {d} for {s}?",
        "I have a question about my {d} — {s}. What should I know?",
        "What is the status of the {d} related to {s}?",
        "Could you explain how the {d} works for {s}?",
        "I need information about the {d} on {s}.",
        "Quick question: what does the {d} cover for {s}?",
    ],
    "complaint": [
        "I am unhappy with the {d} for {s} and want this fixed.",
        "The {d} for {s} is completely wrong and I am frustrated.",
        "This {d} issue with {s} has gone on too long.",
        "I want to complain about the {d} concerning {s}.",
        "Very disappointed by the {d} for {s}.",
        "The {d} for {s} failed again and nobody helped.",
    ],
    "request": [
        "Please help me with the {d} for {s}.",
        "I would like to request assistance with the {d} for {s}.",
        "Could you please handle the {d} related to {s}?",
        "I need help sorting out the {d} for {s}.",
        "Please take care of the {d} for {s} as soon as possible.",
        "Can someone please look into the {d} for {s}?",
    ],
    "cancellation": [
        "I want to cancel the {d} for {s}.",
        "Please cancel my {d} related to {s} right away.",
        "I need to stop the {d} for {s} — please cancel it.",
        "Cancel the {d} for {s}, effective immediately.",
        "I have decided to cancel the {d} on {s}.",
        "Please end the {d} for {s} and confirm the cancellation.",
    ],
    "update": [
        "I need to update the {d} for {s}.",
        "Please change the details of my {d} for {s}.",
        "There is a change to the {d} for {s} I need to make.",
        "Can you update the {d} associated with {s}?",
        "I would like to modify the {d} for {s}.",
        "Please correct the {d} information for {s}.",
    ],
    "praise": [
        "I just want to say the {d} for {s} was excellent, thank you.",
        "Great job on the {d} for {s} — really impressed.",
        "The {d} for {s} exceeded my expectations, well done.",
        "I am very happy with the {d} for {s}.",
        "Wonderful experience with the {d} for {s}, thank you.",
        "The {d} for {s} was handled perfectly, much appreciated.",
    ],
    "escalation": [
        "This {d} problem for {s} needs a manager now.",
        "I have waited long enough on the {d} for {s} — escalate this.",
        "Please escalate the {d} issue with {s} to a supervisor.",
        "Nobody has resolved the {d} for {s}; I need this escalated.",
        "This {d} case for {s} must go to senior support immediately.",
        "Escalate the {d} for {s} — standard support has not helped.",
    ],
}

CLASSIFY_SCHEMA = {
    "type": "object",
    "properties": {"label": {"type": "string",
                             "description": "one of 77 domain_intent labels"}},
    "required": ["label"],
}

def classify_slot(rng, products, dates):
    return rng.choice(products + dates + [
        "order " + str(rng.randint(10000, 99999)),
        "last week", "yesterday", "my recent purchase",
    ])

def gen_classify(rng, n, train_side):
    """train_side=True -> templates 0-4 + train pools; False -> template 5 + eval pools."""
    products = PRODUCTS_TRAIN if train_side else PRODUCTS_EVAL
    dates = DATES_TRAIN if train_side else DATES_EVAL
    labels = [(d, i) for d in DOMAINS for i in INTENTS]
    rows = []
    per_label, extra = divmod(n, len(labels))
    counts = {lab: per_label + (1 if k < extra else 0)
              for k, lab in enumerate(labels)}
    for (domain, intent), count in counts.items():
        for _ in range(count):
            noun = rng.choice(DOMAINS[domain])
            slot = classify_slot(rng, products, dates)
            templates = INTENTS[intent]
            tmpl = rng.choice(templates[:5]) if train_side else templates[5]
            text = tmpl.format(d=noun, s=slot)
            rows.append({
                "id": None,
                "task": "classify",
                "input_text": text,
                "schema": CLASSIFY_SCHEMA,
                "output": {"label": f"{domain}_{intent}"},
            })
    rng.shuffle(rows)
    return rows

# --------------------------------------------------------------------------
# Task B — entity extraction
# --------------------------------------------------------------------------
ENTITIES_SCHEMA = {
    "type": "object",
    "properties": {
        "person": {"type": ["string", "null"]},
        "organization": {"type": ["string", "null"]},
        "date": {"type": ["string", "null"]},
        "amount": {"type": ["string", "null"]},
        "location": {"type": ["string", "null"]},
        "product": {"type": ["string", "null"]},
        "order_id": {"type": ["string", "null"]},
    },
    "required": ["person", "organization", "date", "amount", "location",
                 "product", "order_id"],
}
ENTITY_FIELDS = ["person", "organization", "date", "amount", "location",
                 "product", "order_id"]

# Each template mentions a fixed subset of fields; gold = mentioned values,
# unmentioned fields are null. Templates 0-7 train, 8-11 eval.
ENTITY_TEMPLATES = [
    ("{person} ordered the {product} for ${amount} on {date}.",
     ["person", "product", "amount", "date"]),
    ("Order {order_id}: {product} shipped to {location} on {date}.",
     ["order_id", "product", "location", "date"]),
    ("{person} from {organization} requested a refund of ${amount} for order {order_id}.",
     ["person", "organization", "amount", "order_id"]),
    ("Delivery to {location} for {person}: the {product} arrives {date}.",
     ["location", "person", "product", "date"]),
    ("{organization} billed {person} ${amount} for the {product}.",
     ["organization", "person", "amount", "product"]),
    ("On {date}, {person} bought the {product} from {organization}.",
     ["date", "person", "product", "organization"]),
    ("Order {order_id} for {person} totals ${amount}; deliver to {location}.",
     ["order_id", "person", "amount", "location"]),
    ("{person} in {location} contacted {organization} about order {order_id}.",
     ["person", "location", "organization", "order_id"]),
    ("The {product} costing ${amount} was delivered to {location} on {date}.",
     ["product", "amount", "location", "date"]),
    ("{organization} confirmed order {order_id} for {person} on {date}.",
     ["organization", "order_id", "person", "date"]),
    ("{person} paid ${amount} to {organization} for the {product} in {location}.",
     ["person", "amount", "organization", "product", "location"]),
    ("Order {order_id} placed {date} by {person} from {organization} totals ${amount}.",
     ["order_id", "date", "person", "organization", "amount"]),
]

def gen_entities(rng, n, train_side):
    names = NAMES_TRAIN if train_side else NAMES_EVAL
    orgs = ORGS_TRAIN if train_side else ORGS_EVAL
    dates = DATES_TRAIN if train_side else DATES_EVAL
    amounts = AMOUNTS_TRAIN if train_side else AMOUNTS_EVAL
    cities = CITIES_TRAIN if train_side else CITIES_EVAL
    products = PRODUCTS_TRAIN if train_side else PRODUCTS_EVAL
    prefix = "ORD-T" if train_side else "ORD-E"
    templates = ENTITY_TEMPLATES[:8] if train_side else ENTITY_TEMPLATES[8:]
    rows = []
    for _ in range(n):
        tmpl, fields = rng.choice(templates)
        vals = {
            "person": rng.choice(names),
            "organization": rng.choice(orgs),
            "date": rng.choice(dates),
            "amount": rng.choice(amounts),
            "location": rng.choice(cities),
            "product": rng.choice(products),
            "order_id": f"{prefix}-{rng.randint(10000, 99999)}",
        }
        text = tmpl.format(**vals)
        gold = {f: (vals[f] if f in fields else None) for f in ENTITY_FIELDS}
        rows.append({
            "id": None, "task": "entities", "input_text": text,
            "schema": ENTITIES_SCHEMA, "output": gold,
        })
    return rows

# --------------------------------------------------------------------------
# Task C — tool-call fill
# --------------------------------------------------------------------------
TOOLS = {
    "create_calendar_event": {
        "description": "Create a calendar event",
        "parameters": {"title": "string", "date": "string (YYYY-MM-DD)",
                       "time": "string (HH:MM)", "location": "string"},
        "templates": [
            "Schedule {title} on {date} at {time} in {location}.",
            "Put {title} on my calendar for {date} at {time}, {location}.",
            "Book {title} for {date} {time} at {location}.",
            "Add a calendar event: {title}, {date} at {time} in {location}.",
            "I need {title} on {date} at {time} in {location}.",
            "Create an event for {title} — {date}, {time}, {location}.",
        ],
    },
    "send_email": {
        "description": "Send an email",
        "parameters": {"to": "string (email)", "subject": "string"},
        "templates": [
            "Email {to} about {subject}.",
            "Send an email to {to} with the subject {subject}.",
            "Write to {to}: subject {subject}.",
            "Please email {to} regarding {subject}.",
            "Draft an email to {to} about {subject}.",
            "Contact {to} by email — subject: {subject}.",
        ],
    },
    "search_products": {
        "description": "Search the product catalogue",
        "parameters": {"query": "string", "max_price": "string",
                       "category": "string"},
        "templates": [
            "Find {query} under ${max_price} in {category}.",
            "Search for {query} in {category}, max price ${max_price}.",
            "Show me {query} in the {category} section for under ${max_price}.",
            "I am looking for {query} ({category}) up to ${max_price}.",
            "Look up {query} — category {category}, budget ${max_price}.",
            "Find me {query} in {category} for no more than ${max_price}.",
        ],
    },
    "book_flight": {
        "description": "Book a flight",
        "parameters": {"origin": "string", "destination": "string",
                       "date": "string (YYYY-MM-DD)", "passengers": "string"},
        "templates": [
            "Book a flight from {origin} to {destination} on {date} for {passengers} passengers.",
            "I need a flight {origin} to {destination}, {date}, {passengers} people.",
            "Fly from {origin} to {destination} on {date} — {passengers} passengers.",
            "Reserve flights {origin}–{destination} for {date}, party of {passengers}.",
            "Get me a flight from {origin} to {destination} on {date} for {passengers}.",
            "Book {passengers} seats {origin} to {destination} on {date}.",
        ],
    },
    "cancel_order": {
        "description": "Cancel an order",
        "parameters": {"order_id": "string", "reason": "string"},
        "templates": [
            "Cancel order {order_id} because {reason}.",
            "I need to cancel {order_id} — {reason}.",
            "Please cancel my order {order_id}; {reason}.",
            "Cancel {order_id}, reason: {reason}.",
            "I want order {order_id} cancelled: {reason}.",
            "Stop order {order_id} — {reason}.",
        ],
    },
    "update_address": {
        "description": "Update a mailing address",
        "parameters": {"street": "string", "city": "string", "zip": "string"},
        "templates": [
            "Update my address to {street}, {city} {zip}.",
            "My new address is {street}, {city}, {zip}.",
            "Change my mailing address to {street} in {city} {zip}.",
            "Please set my address to {street}, {city} {zip}.",
            "Move my mail to {street}, {city} {zip}.",
            "New address: {street}, {city}, {zip} — please update it.",
        ],
    },
    "schedule_appointment": {
        "description": "Schedule a service appointment",
        "parameters": {"service": "string", "date": "string (YYYY-MM-DD)",
                       "time": "string (HH:MM)"},
        "templates": [
            "Schedule a {service} appointment on {date} at {time}.",
            "Book a {service} for {date} at {time}.",
            "I need a {service} appointment {date} {time}.",
            "Arrange a {service} on {date} at {time}.",
            "Set up a {service} appointment for {date}, {time}.",
            "Please book me a {service} on {date} at {time}.",
        ],
    },
    "request_refund": {
        "description": "Request a refund",
        "parameters": {"order_id": "string", "amount": "string",
                       "reason": "string"},
        "templates": [
            "Refund ${amount} for order {order_id} because {reason}.",
            "I want a refund of ${amount} on {order_id} — {reason}.",
            "Please refund ${amount} for {order_id}; {reason}.",
            "Request a ${amount} refund for order {order_id}: {reason}.",
            "Refund request: order {order_id}, ${amount}, {reason}.",
            "Give me back ${amount} for {order_id} — {reason}.",
        ],
    },
}

TOOLCALL_SCHEMA = {
    "type": "object",
    "properties": {
        "tool": {"type": "string"},
        "arguments": {"type": "object"},
    },
    "required": ["tool", "arguments"],
}
REASONS = ["it arrived damaged", "it was the wrong item", "I changed my mind",
           "it arrived late", "it does not work", "I ordered by mistake"]
EMAILS_TRAIN = ["support@northwind.example", "help@bluepeak.example",
                "billing@summit.example", "care@harbor.example"]
EMAILS_EVAL = ["team@redwood.example", "desk@silverline.example",
               "info@beacon.example", "hello@maple.example"]
SUBJECTS = ["invoice question", "delivery delay", "refund status",
            "account access", "order confirmation", "warranty claim"]
STREETS = ["12 Oak Avenue", "48 Pine Street", "301 Cedar Road",
           "77 Maple Drive", "9 Birch Lane", "220 Elm Court"]
ZIPS = ["33101", "78704", "80203", "98101", "02108", "30303"]
TIMES = ["09:00", "10:30", "14:00", "16:30", "11:15", "13:45"]
TITLES = ["team meeting", "dentist appointment", "project review",
          "client call", "workshop", "interview"]

def gen_toolcall(rng, n, train_side):
    dates = DATES_TRAIN if train_side else DATES_EVAL
    amounts = AMOUNTS_TRAIN if train_side else AMOUNTS_EVAL
    cities = CITIES_TRAIN if train_side else CITIES_EVAL
    products = PRODUCTS_TRAIN if train_side else PRODUCTS_EVAL
    emails = EMAILS_TRAIN if train_side else EMAILS_EVAL
    prefix = "ORD-T" if train_side else "ORD-E"
    tools = list(TOOLS)
    rows = []
    per_tool, extra = divmod(n, len(tools))
    counts = {t: per_tool + (1 if k < extra else 0)
              for k, t in enumerate(tools)}
    for tool, count in counts.items():
        spec = TOOLS[tool]
        for _ in range(count):
            vals = {
                "title": rng.choice(TITLES),
                "date": rng.choice(dates),
                "time": rng.choice(TIMES),
                "location": rng.choice(cities),
                "to": rng.choice(emails),
                "subject": rng.choice(SUBJECTS),
                "query": rng.choice(products),
                "max_price": rng.choice(amounts),
                "category": rng.choice(CATEGORIES),
                "origin": rng.choice(cities),
                "destination": rng.choice([c for c in cities
                                           if c != vals_origin(rng, cities)]),
                "passengers": str(rng.randint(1, 4)),
                "order_id": f"{prefix}-{rng.randint(10000, 99999)}",
                "reason": rng.choice(REASONS),
                "street": rng.choice(STREETS),
                "city": rng.choice(cities),
                "zip": rng.choice(ZIPS),
                "service": rng.choice(SERVICES),
                "amount": rng.choice(amounts),
            }
            # origin/destination must differ; fix if equal
            if vals["origin"] == vals["destination"]:
                vals["destination"] = rng.choice(
                    [c for c in cities if c != vals["origin"]])
            templates = spec["templates"]
            tmpl = rng.choice(templates[:5]) if train_side else templates[5]
            text = tmpl.format(**{k: vals[k] for k in spec["parameters"]})
            args = {k: vals[k] for k in spec["parameters"]}
            # schema shown to the model: only this tool's schema
            schema = {"type": "object",
                      "properties": {"tool": {"const": tool},
                                     "arguments": {"type": "object",
                                                   "properties": spec["parameters"],
                                                   "required": list(spec["parameters"])}},
                      "required": ["tool", "arguments"]}
            rows.append({
                "id": None, "task": "toolcall", "input_text": text,
                "schema": schema, "output": {"tool": tool, "arguments": args},
            })
    rng.shuffle(rows)
    return rows

def vals_origin(rng, cities):
    return rng.choice(cities)

# --------------------------------------------------------------------------
# Prompt format — shared by train, eval, and the harness (single source)
# --------------------------------------------------------------------------
PROMPT_TEMPLATE = (
    "You output only a JSON object. No code fences, no prose, no explanation.\n"
    "Task: {task}\n"
    "Input: {text}\n"
    "Schema: {schema}\n"
    "Output:"
)

def build_prompt(row):
    return PROMPT_TEMPLATE.format(
        task=row["task"],
        text=row["input_text"],
        schema=json.dumps(row["schema"], sort_keys=True),
    )

# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def build(out_dir):
    rng_train = random.Random(TRAIN_SEED)
    rng_eval = random.Random(EVAL_SEED)
    train = (gen_classify(rng_train, 1800, True)
             + gen_entities(rng_train, 1350, True)
             + gen_toolcall(rng_train, 1350, True))
    ev = (gen_classify(rng_eval, 200, False)
          + gen_entities(rng_eval, 150, False)
          + gen_toolcall(rng_eval, 150, False))
    rng_train.shuffle(train)
    rng_eval.shuffle(ev)
    for i, r in enumerate(train):
        r["id"] = f"train-{i:04d}"
    for i, r in enumerate(ev):
        r["id"] = f"eval-{i:04d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.jsonl"
    eval_path = out_dir / "eval.jsonl"
    for path, rows in ((train_path, train), (eval_path, ev)):
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r, sort_keys=True) + "\n")
    return train_path, eval_path, train, ev

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--regenerate", action="store_true",
                    help="overwrite existing files (refused without this flag)")
    args = ap.parse_args()
    out_dir = Path(args.out)
    if (out_dir / "eval.jsonl").exists() and not args.regenerate:
        print("eval.jsonl already exists — refusing to overwrite without "
              "--regenerate (the held-out set is sealed).", file=sys.stderr)
        return 2
    train_path, eval_path, train, ev = build(out_dir)
    from collections import Counter
    print(f"train: {len(train)} rows  {Counter(r['task'] for r in train)}")
    print(f"eval:  {len(ev)} rows  {Counter(r['task'] for r in ev)}")
    print(f"train sha256: {sha256(train_path)}")
    print(f"eval  sha256: {sha256(eval_path)}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
