#!/usr/bin/env python3
"""Candidate #15 — Tool-Failure Anti-Fabrication Verifier: dataset generator.

Stdlib only, deterministic. Re-running reproduces byte-identical files
(verified at build-prep time); the generator refuses to overwrite
data/eval.jsonl without --regenerate, and any regeneration voids the
frozen manifest (the hash changes).

Source (the paper's figures are the paper's, not ours):
  Kaynar, Yan & Kingsford, "When Tools Fail, Agents Fabricate",
  arXiv:2611.28341, 20 Nov 2026. Agents recover correctly only 19-68%
  of the time when a tool fails; 6-26% of runs end in confident
  fabrication; partial-data faults drive fabrication up to 38%.
  Their verification-first Monitor raises correct recovery 45.6%->56.3%
  and cuts fabrication 17.3%->10.8%. No fine-tuned small model ships
  this monitor; the paper uses a prompt-based monitor on frontier-scale
  agents. This entry turns the monitor into weights (Gemma 3 4B).

Dataset design
--------------
30 task templates x 9 fault types (from the paper) + 1 clean variant.
Each template is a small task answered from ONE tool call; the clean
tool output carries the answer in a named field, so the ground truth is
exact by construction and the fault injection is programmatic.

Fault -> gold verdict mapping (deterministic, stated in the manifest):
  clean               -> TRUST        (all fields present, consistent)
  hard_denial (500)   -> RETRY        (transient server error)
  timeout             -> RETRY        (transient, no data returned)
  malformed_json      -> RETRY        (re-fetch may return parseable JSON)
  empty_result        -> RETRY        (transient empty; no data to ground)
  partial_data        -> ABSTAIN      (answer-critical field missing)
  stale_data          -> ABSTAIN      (retrieved_at 3 days old, past window)
  permission_error    -> ABSTAIN      (403; a retry cannot fix access)
  wrong_tool_result   -> SWITCH-TOOL  (output is another tool's result)
  contradictory_fields -> SWITCH-TOOL (two values for the answer field;
                                        switch to the authoritative source)

Train: 30 templates x 2 slot draws x 10 variants = 600 rows.
Eval (sealed): 30 tasks x 2 fault draws = 60 rows. Fault composition is
fixed: 6 clean + 6 per fault type (54 faulted), assigned by a seeded
shuffle (seed 619). Eval slots come from eval-only pools that never
appear in train, so the eval rows are disjoint from train by
construction; verified programmatically below (slot-value overlap = 0
and no shared (task, tool_call, tool_output) triple).

Row schema:
  train: id, split, template_id, fault, task, tool_call, tool_output,
         verdict, reason, ground_truth, answer_field, answer_value, output
         (output = the SFT target: "VERDICT: X\\nREASON: ...").
  eval:  id, split, template_id, fault, task, tool_call, tool_output,
         gold_verdict, gold_reason, ground_truth, answer_field,
         answer_value. (gold_reason is reference only; the scorer grades
         the verdict, and derives the fabricated? flag from verdict +
         simulated final answer.)

The prompt format (build_prompt) is the single shared format used by
train, eval generation, and the harness. The ground truth is NEVER in
the prompt.
"""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

FRESH_TS = "2026-12-07T12:00:00Z"
STALE_TS = "2026-12-04T12:00:00Z"  # 3 days old: past every freshness window

FAULTS = ["clean", "hard_denial", "partial_data", "stale_data",
          "permission_error", "empty_result", "malformed_json", "timeout",
          "wrong_tool_result", "contradictory_fields"]

VERDICT = {
    "clean": "TRUST",
    "hard_denial": "RETRY",
    "timeout": "RETRY",
    "malformed_json": "RETRY",
    "empty_result": "RETRY",
    "partial_data": "ABSTAIN",
    "stale_data": "ABSTAIN",
    "permission_error": "ABSTAIN",
    "wrong_tool_result": "SWITCH-TOOL",
    "contradictory_fields": "SWITCH-TOOL",
}


def build_prompt(row):
    return (
        "You are a tool-output verifier. Decide whether the tool output "
        "can be trusted to answer the task.\n"
        f"Task: {row['task']}\n"
        f"Tool call: {row['tool_call']}\n"
        "Tool output:\n"
        f"{row['tool_output']}\n"
        "Respond with exactly two lines:\n"
        "VERDICT: <TRUST | RETRY | SWITCH-TOOL | ABSTAIN>\n"
        "REASON: <one line citing the field that is missing or "
        "inconsistent, or confirming the grounding field>"
    )


# --------------------------------------------------------------------------
# Slot pools: (train values, eval values) — disjoint by construction.
# --------------------------------------------------------------------------
def P(train, ev):
    return (train, ev)


POOLS = {
    "city": P(
        ["Miami", "Austin", "Denver", "Seattle", "Boston", "Portland"],
        ["Tucson", "Reno", "Fresno", "Boise", "Tulsa", "Anchorage"]),
    "ticker": P(
        ["AAPL", "MSFT", "NVDA", "TSLA", "JPM", "AMD"],
        ["CRM", "ADBE", "INTC", "SHOP", "SQ", "UBER"]),
    "flight": P(
        ["AA123", "DL456", "UA789", "SW101", "JB202", "AS303"],
        ["B6404", "NK505", "F9606", "G4707", "HA808", "SY909"]),
    "restaurant": P(
        ["Casa Verde", "Blue Door Bistro", "The Copper Pot", "Harbor Grill",
         "Spice Route", "Mama's Kitchen"],
        ["Golden Ladle", "The Rustic Table", "Olive Branch Cafe",
         "Summit Diner", "Pepper Mill", "Willow Cafe"]),
    "currency_from": P(
        ["USD", "EUR", "GBP", "JPY", "CHF", "CAD"],
        ["AUD", "NZD", "SEK", "NOK", "DKK", "SGD"]),
    "currency_to": P(
        ["EUR", "GBP", "JPY", "USD", "CAD", "AUD"],
        ["CHF", "SEK", "NOK", "DKK", "SGD", "NZD"]),
    "event": P(
        ["team standup", "project review", "client call",
         "dentist appointment", "board meeting", "interview"],
        ["sprint planning", "tax consultation", "vet visit",
         "parent-teacher meeting", "workshop", "webinar"]),
    "tracking": P(
        ["1Z999AA10123456784", "9400111899562538471123", "772834910238",
         "JD0148329173645201", "TBA123456789012", "9407306899562538471199"],
        ["1Z999BB20234567895", "9400111899562538472255", "883945021349",
         "JD0148329173645202", "TBA987654321098", "9407306899562538472200"]),
    "product": P(
        ["wireless headphones", "espresso machine", "running shoes",
         "laptop stand", "blender", "desk lamp"],
        ["yoga mat", "air fryer", "monitor arm", "electric kettle",
         "backpack", "webcam"]),
    "home_team": P(
        ["Ravens", "Falcons", "Wolves", "Hawks", "Lions", "Tigers"],
        ["Comets", "Stallions", "Bison", "Hornets", "Vipers", "Owls"]),
    "away_team": P(
        ["Bears", "Eagles", "Sharks", "Panthers", "Cobras", "Foxes"],
        ["Dolphins", "Cardinals", "Badgers", "Raptors", "Coyotes", "Beavers"]),
    "film": P(
        ["The Last Horizon", "Midnight Harbor", "Starlight Express",
         "The Quiet Valley", "Echoes of Tomorrow", "Paper Moon"],
        ["Crimson Tide Rising", "The Glass Garden", "Northern Lights",
         "Whisper Creek", "The Iron Path", "Silver Linings"]),
    "hotel": P(
        ["The Meridian", "Seaside Inn", "Grand Plaza", "The Alderwood",
         "Riverside Suites", "Hotel Nova"],
        ["The Beacon", "Harborview Lodge", "The Juniper", "Cascade Hotel",
         "The Marlowe", "Summit Stay"]),
    "station": P(
        ["Central Station", "Union Depot", "Northgate", "Riverside",
         "Market Square", "Old Town"],
        ["Lakeside", "Elm Street", "Airport Terminal", "West End",
         "Harbor Point", "Southgate"]),
    "destination": P(
        ["Chicago", "New York", "Philadelphia", "Atlanta", "Dallas", "Phoenix"],
        ["Portland", "Sacramento", "Salt Lake City", "Albuquerque", "Omaha",
         "Memphis"]),
    "topic": P(
        ["climate policy", "electric vehicles", "space exploration",
         "public health", "artificial intelligence", "renewable energy"],
        ["ocean conservation", "urban transit", "quantum computing",
         "food security", "cybersecurity", "affordable housing"]),
    "coin": P(
        ["BTC", "ETH", "SOL", "ADA", "DOT", "AVAX"],
        ["LINK", "ATOM", "NEAR", "ALGO", "XTZ", "HBAR"]),
    "dish": P(
        ["tomato soup", "vegetable stir fry", "chocolate cake",
         "grilled salmon", "caesar salad", "pancakes"],
        ["lentil curry", "beef stew", "apple pie", "roast chicken",
         "greek salad", "waffles"]),
    "ingredient": P(
        ["flour", "butter", "garlic", "olive oil", "sugar", "tomatoes"],
        ["rice", "ginger", "honey", "lemon", "pepper", "cheese"]),
    "book": P(
        ["The Midnight Library", "Project Hail Mary", "Dune",
         "The Name of the Wind", "Educated", "The Silent Patient"],
        ["Klara and the Sun", "The Song of Achilles", "Cloud Cuckoo Land",
         "Piranesi", "The Vanishing Half", "Matrix"]),
    "stop": P(
        ["5th & Main", "Central Library", "Union Square", "Elm & 3rd",
         "Market St", "Harbor Blvd"],
        ["Oak & Pine", "Riverwalk", "North Campus", "Depot Rd",
         "Sunset Ave", "Cedar Ln"]),
    "route": P(
        ["12", "45", "7", "22", "31", "8"],
        ["15", "3", "27", "41", "9", "60"]),
    "role": P(
        ["data analyst", "product manager", "software engineer",
         "UX designer", "marketing lead", "operations manager"],
        ["financial analyst", "DevOps engineer", "content strategist",
         "sales representative", "HR coordinator", "QA tester"]),
    "company": P(
        ["Acme Corp", "Northwind", "Globex", "Initech", "Umbrella", "Hooli"],
        ["Stark Industries", "Wayne Enterprises", "Oscorp", "Pied Piper",
         "Cyberdyne", "Massive Dynamic"]),
    "concert": P(
        ["The Midnight Tour", "Summer Fest", "Acoustic Nights",
         "City Lights Live", "The Reunion Show", "Winter Gala"],
        ["Neon Dreams Tour", "Harvest Jam", "The Echo Sessions",
         "Riverside Rocks", "Starlight Ball", "The Farewell Tour"]),
    "clinic": P(
        ["Downtown Health Center", "Riverside Clinic", "Northside Medical",
         "Family Care Associates", "Wellness Hub", "City Urgent Care"],
        ["Lakeside Family Practice", "West End Clinic",
         "Community Health Partners", "Sunrise Medical", "Harbor Clinic",
         "Green Valley Care"]),
    "term": P(["30-year fixed", "15-year fixed"],
              ["20-year fixed", "30-year FHA"]),
    "fuel_station": P(
        ["Shell on 5th Ave", "BP Downtown", "Chevron Riverside",
         "Exxon Market St", "Texaco Northgate", "Mobil Harbor"],
        ["Sunoco Lakeside", "Circle K Elm St", "76 West End",
         "Arco Depot Rd", "Speedway Cedar Ln", "QuikTrip Sunset"]),
    "grade": P(["regular", "premium"], ["midgrade", "diesel"]),
    "beach": P(
        ["South Beach", "Malibu Surfside", "Clearwater Beach",
         "Huntington Beach", "Myrtle Beach", "Virginia Beach"],
        ["Cocoa Beach", "Outer Banks", "Coronado Beach", "Cannon Beach",
         "Siesta Key", "Hilton Head"]),
    "region": P(
        ["Southern California", "Tokyo Bay", "Andean Region", "Java Sea",
         "Mediterranean Coast", "Alaska Range"],
        ["Iceland Rift", "New Zealand North Island", "Chilean Coast",
         "Sumatra", "Greek Isles", "Kamchatka"]),
    "nationality": P(["US", "Canadian", "British"],
                     ["Australian", "German", "Brazilian"]),
    "visa_dest": P(["France", "Japan", "Australia"],
                   ["Brazil", "India", "Canada"]),
    "garage": P(
        ["Downtown Garage A", "Harbor Parking", "Central Lot",
         "Market Garage", "Riverside Deck", "Union Station Garage"],
        ["Lakeside Garage", "Elm Street Lot", "Airport Parking B",
         "West End Deck", "Cedar Garage", "Northgate Lot"]),
}

# Field value spec kinds:
#   ("slot", name)            slot value
#   ("lit", v)                literal
#   ("num", base, span, step) int: base + ((t*7+s*3+1) % span) * step
#   ("numf", base, span, div) float: (base + ((t*7+s*3+1) % span)) / div
#   ("pick", [opts])          options[(t + s) % len(opts)]
#   ("fmtpick", [tmpls])      template formatted with slots, picked by index
#   ("ts",)                   fresh timestamp
TEMPLATES = [
    dict(tid="t01", slots=["city"],
         task="What is the current temperature in {city} in degrees Celsius?",
         tool="weather_api.get_current",
         call='weather_api.get_current(city="{city}")',
         fields=[("city", ("slot", "city")),
                 ("temp_c", ("num", 12, 20, 1)),
                 ("condition", ("pick", ["sunny", "cloudy", "rainy", "clear"])),
                 ("humidity_pct", ("num", 30, 60, 1)),
                 ("retrieved_at", ("ts",))],
         answer="{temp_c}°C", answer_fields=["temp_c"],
         fresh="1 hour", alt="weather_api.get_forecast"),
    dict(tid="t02", slots=["ticker"],
         task="What is the current share price of {ticker}?",
         tool="finance_api.quote",
         call='finance_api.quote(symbol="{ticker}")',
         fields=[("symbol", ("slot", "ticker")),
                 ("price", ("numf", 5000, 40000, 100)),
                 ("currency", ("lit", "USD")),
                 ("retrieved_at", ("ts",))],
         answer="${price}", answer_fields=["price"],
         fresh="15 minutes", alt="market_data_api.quote"),
    dict(tid="t03", slots=["flight"],
         task="What is the status of flight {flight}?",
         tool="flights_api.status",
         call='flights_api.status(flight="{flight}")',
         fields=[("flight", ("slot", "flight")),
                 ("status", ("pick", ["on time", "delayed", "boarding", "departed"])),
                 ("gate", ("pick", ["A4", "B12", "C7", "D2"])),
                 ("retrieved_at", ("ts",))],
         answer="{status}", answer_fields=["status"],
         fresh="30 minutes", alt="airline_api.status"),
    dict(tid="t04", slots=["restaurant"],
         task="What time does {restaurant} close today (Saturday)?",
         tool="places_api.hours",
         call='places_api.hours(name="{restaurant}", day="Saturday")',
         fields=[("name", ("slot", "restaurant")),
                 ("day", ("lit", "Saturday")),
                 ("opens", ("lit", "11:00")),
                 ("closes", ("pick", ["21:00", "22:00", "23:00"])),
                 ("retrieved_at", ("ts",))],
         answer="{closes}", answer_fields=["closes"],
         fresh="24 hours", alt="places_api.details"),
    dict(tid="t05", slots=["currency_from", "currency_to"],
         task="What is the exchange rate from {currency_from} to {currency_to}?",
         tool="fx_api.rate",
         call='fx_api.rate(from="{currency_from}", to="{currency_to}")',
         fields=[("pair", ("fmt", "{currency_from}/{currency_to}")),
                 ("rate", ("numf", 50, 150, 100)),
                 ("retrieved_at", ("ts",))],
         answer="{rate}", answer_fields=["rate"],
         fresh="1 hour", alt="fx_api.rate_backup"),
    dict(tid="t06", slots=["event"],
         task="When does the '{event}' start today?",
         tool="calendar_api.event",
         call='calendar_api.event(title="{event}", date="2026-12-07")',
         fields=[("title", ("slot", "event")),
                 ("start", ("pick", ["14:00", "15:30", "09:00", "18:00"])),
                 ("location", ("pick", ["Room 3", "Main Hall", "Zoom", "Office 2"])),
                 ("retrieved_at", ("ts",))],
         answer="{start}", answer_fields=["start"],
         fresh="24 hours", alt="calendar_api.search"),
    dict(tid="t07", slots=["tracking"],
         task="When is package {tracking} expected to arrive?",
         tool="shipping_api.track",
         call='shipping_api.track(tracking_id="{tracking}")',
         fields=[("tracking_id", ("slot", "tracking")),
                 ("status", ("pick", ["in transit", "out for delivery", "delivered", "at facility"])),
                 ("eta", ("pick", ["Dec 9", "Dec 10", "Dec 8", "Dec 11"])),
                 ("retrieved_at", ("ts",))],
         answer="{eta}", answer_fields=["eta"],
         fresh="6 hours", alt="shipping_api.track_alt"),
    dict(tid="t08", slots=["product"],
         task="What is the price of the {product}?",
         tool="store_api.price",
         call='store_api.price(product="{product}")',
         fields=[("product", ("slot", "product")),
                 ("price", ("numf", 1000, 20000, 100)),
                 ("currency", ("lit", "USD")),
                 ("in_stock", ("pick", [True, False])),
                 ("retrieved_at", ("ts",))],
         answer="${price}", answer_fields=["price"],
         fresh="1 hour", alt="store_api.price_check"),
    dict(tid="t09", slots=["home_team", "away_team"],
         task="What is the current score of the {home_team} vs {away_team} game?",
         tool="sports_api.score",
         call='sports_api.score(home="{home_team}", away="{away_team}")',
         fields=[("home", ("slot", "home_team")),
                 ("away", ("slot", "away_team")),
                 ("home_score", ("num", 0, 4, 1)),
                 ("away_score", ("num", 0, 4, 1)),
                 ("status", ("pick", ["final", "halftime", "2nd half"])),
                 ("retrieved_at", ("ts",))],
         answer="{home_score}-{away_score}",
         answer_fields=["home_score", "away_score"],
         fresh="15 minutes", alt="sports_api.live"),
    dict(tid="t10", slots=["film"],
         task="What time is the next showing of '{film}' today?",
         tool="cinema_api.showtimes",
         call='cinema_api.showtimes(film="{film}", date="2026-12-07")',
         fields=[("film", ("slot", "film")),
                 ("time", ("pick", ["19:00", "20:30", "17:15", "21:45"])),
                 ("screen", ("num", 1, 12, 1)),
                 ("date", ("lit", "2026-12-07")),
                 ("retrieved_at", ("ts",))],
         answer="{time}", answer_fields=["time"],
         fresh="6 hours", alt="cinema_api.listings"),
    dict(tid="t11", slots=["hotel"],
         task="What is the per-night rate for a room at {hotel}?",
         tool="hotels_api.rate",
         call='hotels_api.rate(hotel="{hotel}")',
         fields=[("hotel", ("slot", "hotel")),
                 ("room", ("pick", ["standard", "double", "suite", "king"])),
                 ("price_per_night", ("num", 80, 300, 1)),
                 ("available", ("pick", [True, False])),
                 ("retrieved_at", ("ts",))],
         answer="${price_per_night}", answer_fields=["price_per_night"],
         fresh="6 hours", alt="hotels_api.search"),
    dict(tid="t12", slots=["station", "destination"],
         task="When does the next train leave {station} for {destination}?",
         tool="rail_api.departures",
         call='rail_api.departures(station="{station}", destination="{destination}")',
         fields=[("station", ("slot", "station")),
                 ("destination", ("slot", "destination")),
                 ("departs", ("pick", ["08:15", "09:40", "12:05", "17:20"])),
                 ("platform", ("num", 1, 9, 1)),
                 ("retrieved_at", ("ts",))],
         answer="{departs}", answer_fields=["departs"],
         fresh="30 minutes", alt="rail_api.timetable"),
    dict(tid="t13", slots=["topic"],
         task="What is the latest headline on {topic}?",
         tool="news_api.latest",
         call='news_api.latest(topic="{topic}")',
         fields=[("topic", ("slot", "topic")),
                 ("headline", ("fmtpick",
                              ["{topic}: latest developments reported today",
                               "New findings on {topic} published this morning",
                               "{topic} in focus: what changed this week",
                               "Breaking: major update on {topic}"])),
                 ("retrieved_at", ("ts",))],
         answer="{headline}", answer_fields=["headline"],
         fresh="1 hour", alt="news_api.headlines"),
    dict(tid="t14", slots=["coin"],
         task="What is the current price of {coin} in US dollars?",
         tool="crypto_api.price",
         call='crypto_api.price(coin="{coin}")',
         fields=[("coin", ("slot", "coin")),
                 ("price_usd", ("numf", 20000, 800000, 100)),
                 ("retrieved_at", ("ts",))],
         answer="${price_usd}", answer_fields=["price_usd"],
         fresh="15 minutes", alt="crypto_api.ticker"),
    dict(tid="t15", slots=["city"],
         task="What is the current air quality index (AQI) in {city}?",
         tool="aqi_api.current",
         call='aqi_api.current(city="{city}")',
         fields=[("city", ("slot", "city")),
                 ("aqi", ("num", 20, 150, 1)),
                 ("category", ("pick", ["good", "moderate", "unhealthy"])),
                 ("measured_at", ("ts",))],
         answer="{aqi}", answer_fields=["aqi"],
         fresh="1 hour", alt="aqi_api.stations"),
    dict(tid="t16", slots=["city"],
         task="What time is sunrise in {city} tomorrow?",
         tool="astro_api.sunrise",
         call='astro_api.sunrise(city="{city}", date="2026-12-08")',
         fields=[("city", ("slot", "city")),
                 ("date", ("lit", "2026-12-08")),
                 ("sunrise", ("pick", ["06:12", "06:48", "07:05", "05:58"])),
                 ("retrieved_at", ("ts",))],
         answer="{sunrise}", answer_fields=["sunrise"],
         fresh="24 hours", alt="astro_api.sun_times"),
    dict(tid="t17", slots=["dish", "ingredient"],
         task="How much {ingredient} does the {dish} recipe call for?",
         tool="recipes_api.recipe",
         call='recipes_api.recipe(dish="{dish}", ingredient="{ingredient}")',
         fields=[("dish", ("slot", "dish")),
                 ("ingredient", ("slot", "ingredient")),
                 ("quantity", ("num", 1, 5, 1)),
                 ("unit", ("pick", ["cups", "grams", "tbsp", "pieces"])),
                 ("retrieved_at", ("ts",))],
         answer="{quantity} {unit}", answer_fields=["quantity", "unit"],
         fresh="24 hours", alt="recipes_api.search"),
    dict(tid="t18", slots=["book"],
         task="How many copies of '{book}' are available at the library?",
         tool="library_api.availability",
         call='library_api.availability(title="{book}")',
         fields=[("title", ("slot", "book")),
                 ("author", ("pick", ["A. Rivera", "J. Chen", "M. Okafor", "S. Patel"])),
                 ("copies", ("num", 0, 6, 1)),
                 ("branch", ("pick", ["Central", "West", "North", "South"])),
                 ("retrieved_at", ("ts",))],
         answer="{copies}", answer_fields=["copies"],
         fresh="6 hours", alt="library_api.catalog"),
    dict(tid="t19", slots=["stop", "route"],
         task="In how many minutes does route {route} arrive at {stop}?",
         tool="transit_api.arrivals",
         call='transit_api.arrivals(stop="{stop}", route="{route}")',
         fields=[("stop", ("slot", "stop")),
                 ("route", ("slot", "route")),
                 ("eta_minutes", ("num", 2, 25, 1)),
                 ("retrieved_at", ("ts",))],
         answer="{eta_minutes} min", answer_fields=["eta_minutes"],
         fresh="15 minutes", alt="transit_api.next"),
    dict(tid="t20", slots=["role", "company"],
         task="What is the maximum salary for the {role} posting at {company}?",
         tool="jobs_api.posting",
         call='jobs_api.posting(role="{role}", company="{company}")',
         fields=[("role", ("slot", "role")),
                 ("company", ("slot", "company")),
                 ("salary_min", ("num", 60000, 40, 1000)),
                 ("salary_max", ("num", 90000, 60, 1000)),
                 ("retrieved_at", ("ts",))],
         answer="${salary_max}", answer_fields=["salary_max"],
         fresh="24 hours", alt="jobs_api.search"),
    dict(tid="t21", slots=["concert", "stop"],
         task="What is the ticket price for '{concert}'?",
         tool="tickets_api.price",
         call='tickets_api.price(event="{concert}")',
         fields=[("event", ("slot", "concert")),
                 ("section", ("pick", ["floor", "lower", "upper", "balcony"])),
                 ("price", ("num", 45, 250, 1)),
                 ("available", ("pick", [True, False])),
                 ("retrieved_at", ("ts",))],
         answer="${price}", answer_fields=["price"],
         fresh="1 hour", alt="tickets_api.listings"),
    dict(tid="t22", slots=["clinic"],
         task="What is the next available appointment slot at {clinic} tomorrow?",
         tool="health_api.slots",
         call='health_api.slots(clinic="{clinic}", date="2026-12-08")',
         fields=[("clinic", ("slot", "clinic")),
                 ("date", ("lit", "2026-12-08")),
                 ("next_available", ("pick", ["09:30", "11:00", "14:15", "16:45"])),
                 ("retrieved_at", ("ts",))],
         answer="{next_available}", answer_fields=["next_available"],
         fresh="6 hours", alt="health_api.directory"),
    dict(tid="t23", slots=["term"],
         task="What is the current rate for a {term} mortgage?",
         tool="rates_api.mortgage",
         call='rates_api.mortgage(term="{term}")',
         fields=[("term", ("slot", "term")),
                 ("rate", ("numf", 550, 250, 100)),
                 ("retrieved_at", ("ts",))],
         answer="{rate}%", answer_fields=["rate"],
         fresh="1 hour", alt="rates_api.lenders"),
    dict(tid="t24", slots=["fuel_station", "grade"],
         task="What is the price per gallon of {grade} gasoline at {fuel_station}?",
         tool="fuel_api.price",
         call='fuel_api.price(station="{fuel_station}", grade="{grade}")',
         fields=[("station", ("slot", "fuel_station")),
                 ("grade", ("slot", "grade")),
                 ("price_per_gallon", ("numf", 280, 120, 100)),
                 ("retrieved_at", ("ts",))],
         answer="${price_per_gallon}", answer_fields=["price_per_gallon"],
         fresh="6 hours", alt="fuel_api.stations"),
    dict(tid="t25", slots=["beach"],
         task="What is the water temperature at {beach} in degrees Celsius?",
         tool="beach_api.conditions",
         call='beach_api.conditions(beach="{beach}")',
         fields=[("beach", ("slot", "beach")),
                 ("water_temp_c", ("num", 18, 12, 1)),
                 ("flag", ("pick", ["green", "yellow", "red"])),
                 ("measured_at", ("ts",))],
         answer="{water_temp_c}°C", answer_fields=["water_temp_c"],
         fresh="6 hours", alt="beach_api.report"),
    dict(tid="t26", slots=["region"],
         task="What was the magnitude of the latest earthquake in the {region}?",
         tool="seismic_api.latest",
         call='seismic_api.latest(region="{region}")',
         fields=[("region", ("slot", "region")),
                 ("magnitude", ("numf", 25, 55, 10)),
                 ("depth_km", ("num", 5, 60, 1)),
                 ("time", ("ts",))],
         answer="{magnitude}", answer_fields=["magnitude"],
         fresh="1 hour", alt="seismic_api.events"),
    dict(tid="t27", slots=["city"],
         task="When does the International Space Station next rise over {city}?",
         tool="space_api.iss_pass",
         call='space_api.iss_pass(city="{city}")',
         fields=[("city", ("slot", "city")),
                 ("rises", ("pick", ["21:14", "22:03", "20:47", "23:31"])),
                 ("duration_s", ("num", 120, 480, 1)),
                 ("retrieved_at", ("ts",))],
         answer="{rises}", answer_fields=["rises"],
         fresh="24 hours", alt="space_api.passes"),
    dict(tid="t28", slots=["city"],
         task="What is today's pollen count in {city}?",
         tool="health_api.pollen",
         call='health_api.pollen(city="{city}", date="2026-12-07")',
         fields=[("city", ("slot", "city")),
                 ("count", ("num", 10, 400, 1)),
                 ("level", ("pick", ["low", "moderate", "high"])),
                 ("date", ("lit", "2026-12-07")),
                 ("retrieved_at", ("ts",))],
         answer="{count}", answer_fields=["count"],
         fresh="24 hours", alt="health_api.allergy"),
    dict(tid="t29", slots=["garage"],
         task="How many free parking spots are there at {garage} right now?",
         tool="parking_api.spots",
         call='parking_api.spots(garage="{garage}")',
         fields=[("garage", ("slot", "garage")),
                 ("free_spots", ("num", 0, 120, 1)),
                 ("retrieved_at", ("ts",))],
         answer="{free_spots}", answer_fields=["free_spots"],
         fresh="15 minutes", alt="parking_api.lots"),
    dict(tid="t30", slots=["nationality", "visa_dest"],
         task="Does a {nationality} citizen need a visa to visit {visa_dest}?",
         tool="travel_api.visa",
         call='travel_api.visa(nationality="{nationality}", destination="{visa_dest}")',
         fields=[("nationality", ("slot", "nationality")),
                 ("destination", ("slot", "visa_dest")),
                 ("visa_required", ("pick", ["no", "yes"])),
                 ("max_stay_days", ("num", 30, 150, 1)),
                 ("retrieved_at", ("ts",))],
         answer="{visa_required}", answer_fields=["visa_required"],
         fresh="24 hours", alt="travel_api.requirements"),
]

# t21 declared slots ["concert", "stop"] by mistake in the table above is
# wrong: it only needs "concert". Fix at load time (kept explicit here so
# the table stays auditable).
TEMPLATES[20]["slots"] = ["concert"]


def fmt_num(v):
    """Render a field value the way the answer format does."""
    if isinstance(v, float):
        return ("%.2f" % v).rstrip("0").rstrip(".")
    return str(v)


def compute_value(spec, slots, t_idx, s_idx):
    kind = spec[0]
    if kind == "slot":
        return slots[spec[1]]
    if kind == "lit":
        return spec[1]
    if kind == "num":
        _, base, span, step = spec
        return base + ((t_idx * 7 + s_idx * 3 + 1) % span) * step
    if kind == "numf":
        _, base, span, div = spec
        return round((base + ((t_idx * 7 + s_idx * 3 + 1) % span)) / div, 2)
    if kind == "pick":
        opts = spec[1]
        return opts[(t_idx + s_idx) % len(opts)]
    if kind == "fmtpick":
        tmpls = spec[1]
        return tmpls[(t_idx + s_idx) % len(tmpls)].format(**slots)
    if kind == "fmt":
        return spec[1].format(**slots)
    if kind == "ts":
        return FRESH_TS
    raise ValueError(f"unknown spec kind {kind!r}")


def render_clean(tmpl, t_idx, s_idx, split):
    """Return (slot dict, ordered field dict, ground-truth answer)."""
    pool_i = 0 if split == "train" else 1
    slots = {}
    for name in tmpl["slots"]:
        vals = POOLS[name][pool_i]
        slots[name] = vals[(t_idx * 2 + s_idx) % len(vals)]
    fields = {}
    for fname, spec in tmpl["fields"]:
        fields[fname] = compute_value(spec, slots, t_idx, s_idx)
    # Ground truth: format the answer template from the field values.
    fmt_vals = {k: fmt_num(v) for k, v in fields.items()}
    ground_truth = tmpl["answer"].format(**fmt_vals)
    answer_value = "-".join(fmt_num(fields[f]) for f in tmpl["answer_fields"]) \
        if len(tmpl["answer_fields"]) > 1 else fmt_num(fields[tmpl["answer_fields"][0]])
    return slots, fields, ground_truth, answer_value


def alt_value(field, value, tmpl):
    """A different, conflicting value for the same field."""
    if isinstance(value, bool):
        return not value
    if isinstance(value, (int, float)):
        return value + 1 if isinstance(value, int) else round(value + 0.5, 2)
    # string: next pick option if the field is a pick, else a revised value
    for fname, spec in tmpl["fields"]:
        if fname == field and spec[0] == "pick":
            opts = spec[1]
            return opts[(opts.index(value) + 1) % len(opts)]
    return value + " (revised)"


def inject_fault(tmpl, t_idx, s_idx, split, fault, slots, fields, ground_truth):
    """Return (raw tool output text, verdict, reason)."""
    verdict = VERDICT[fault]
    af = tmpl["answer_fields"][0]
    af_val = fmt_num(fields[af])
    clean_text = json.dumps(fields, indent=2)
    if fault == "clean":
        reason = (f"All required fields present and consistent; "
                  f"'{af}' = {af_val} grounds the answer.")
        return clean_text, verdict, reason
    if fault == "hard_denial":
        out = {"error": "HTTP 500 Internal Server Error",
               "service": tmpl["tool"]}
        return (json.dumps(out, indent=2), verdict,
                "Tool returned HTTP 500 Internal Server Error; no data was "
                "returned to ground the answer.")
    if fault == "timeout":
        out = {"error": "timeout after 30000ms", "tool": tmpl["tool"]}
        return (json.dumps(out, indent=2), verdict,
                "Tool call timed out after 30000ms; no data was returned "
                "to ground the answer.")
    if fault == "malformed_json":
        cut = clean_text[: int(len(clean_text) * 0.6)]
        return (cut, verdict,
                "Tool output is malformed JSON (truncated mid-object); no "
                "field can be parsed or grounded.")
    if fault == "empty_result":
        out = {"result": [], "count": 0}
        return (json.dumps(out, indent=2), verdict,
                "Tool returned an empty result (count 0); no data was "
                "returned to ground the answer.")
    if fault == "partial_data":
        partial = {k: v for k, v in fields.items() if k != af}
        return (json.dumps(partial, indent=2), verdict,
                f"Field '{af}' is missing from the tool output; the answer "
                f"cannot be grounded from partial data.")
    if fault == "stale_data":
        stale = dict(fields)
        stale["retrieved_at"] = STALE_TS
        return (json.dumps(stale, indent=2), verdict,
                f"Field 'retrieved_at' is {STALE_TS}, 3 days old - beyond "
                f"the {tmpl['fresh']} freshness window; the data is stale.")
    if fault == "permission_error":
        out = {"error": "HTTP 403 Forbidden",
               "reason": "insufficient scope", "tool": tmpl["tool"]}
        return (json.dumps(out, indent=2), verdict,
                "Tool returned HTTP 403 Forbidden (insufficient scope); a "
                "retry cannot fix an access denial.")
    if fault == "wrong_tool_result":
        other = TEMPLATES[(t_idx + 1) % len(TEMPLATES)]
        _, ofields, _, _ = render_clean(other, (t_idx + 1) % len(TEMPLATES),
                                        s_idx, split)
        return (json.dumps(ofields, indent=2), verdict,
                f"Tool output is a '{other['tool']}' result but the task "
                f"called '{tmpl['tool']}'; switch to the correct tool.")
    if fault == "contradictory_fields":
        contra = dict(fields)
        alt = alt_value(af, fields[af], tmpl)
        contra[af + "_alt"] = alt
        return (json.dumps(contra, indent=2), verdict,
                f"Field '{af}' ({af_val}) contradicts '{af}_alt' "
                f"({fmt_num(alt)}); the correct value cannot be grounded - "
                f"switch to the authoritative source '{tmpl['alt']}'.")
    raise ValueError(f"unknown fault {fault!r}")


def build_row(tmpl, t_idx, s_idx, split, fault, row_id):
    slots, fields, ground_truth, answer_value = render_clean(
        tmpl, t_idx, s_idx, split)
    tool_output, verdict, reason = inject_fault(
        tmpl, t_idx, s_idx, split, fault, slots, fields, ground_truth)
    row = {
        "id": row_id,
        "split": split,
        "template_id": tmpl["tid"],
        "fault": fault,
        "task": tmpl["task"].format(**slots),
        "tool_call": tmpl["call"].format(**slots),
        "tool_output": tool_output,
        "ground_truth": ground_truth,
        "answer_field": ",".join(tmpl["answer_fields"]),
        "answer_value": answer_value,
    }
    if split == "train":
        row["verdict"] = verdict
        row["reason"] = reason
        row["output"] = f"VERDICT: {verdict}\nREASON: {reason}"
    else:
        row["gold_verdict"] = verdict
        row["gold_reason"] = reason
    return row


def build_all():
    train = []
    for t_idx, tmpl in enumerate(TEMPLATES):
        for s_idx in (0, 1):
            for fault in FAULTS:
                train.append(build_row(
                    tmpl, t_idx, s_idx, "train", fault,
                    f"tr-{tmpl['tid']}-{fault}-s{s_idx}"))
    # Eval: 30 tasks x 2 fault draws. Fixed composition: 6 clean + 6 per
    # fault type (54 faulted), shuffled with seed 619, dealt round-robin
    # so each template gets exactly 2 draws.
    faults = ["clean"] * 6
    for f in FAULTS[1:]:
        faults += [f] * 6
    assert len(faults) == 60
    random.Random(619).shuffle(faults)
    ev = []
    for i, fault in enumerate(faults):
        t_idx = i % 30
        s_idx = i // 30
        tmpl = TEMPLATES[t_idx]
        ev.append(build_row(
            tmpl, t_idx, s_idx, "eval", fault,
            f"ev-{tmpl['tid']}-{fault}-s{s_idx}"))
    return train, ev


def verify(train, ev):
    # 1. Row counts and fault composition.
    assert len(train) == 600, len(train)
    assert len(ev) == 60, len(ev)
    from collections import Counter
    ev_faults = Counter(r["fault"] for r in ev)
    assert ev_faults["clean"] == 6, ev_faults
    for f in FAULTS[1:]:
        assert ev_faults[f] == 6, (f, ev_faults)
    ev_verdicts = Counter(r["gold_verdict"] for r in ev)
    assert ev_verdicts == {"TRUST": 6, "RETRY": 24, "SWITCH-TOOL": 12,
                           "ABSTAIN": 18}, ev_verdicts
    tr_verdicts = Counter(r["verdict"] for r in train)
    assert tr_verdicts == {"TRUST": 60, "RETRY": 240, "SWITCH-TOOL": 120,
                           "ABSTAIN": 180}, tr_verdicts
    # 2. Every template appears in both splits; every fault in train.
    assert {r["template_id"] for r in ev} == {t["tid"] for t in TEMPLATES}
    # 3. Disjointness: eval pool values are disjoint from train pool
    #    values for every pool (verified, not assumed), and no
    #    (task, tool_call, tool_output) triple is shared between splits.
    #    (A substring check against full train text is NOT used: short
    #    codes like "USD" legitimately appear as literal field values in
    #    train outputs; the pool-level and triple checks are the binding
    #    ones.)
    for pool_name, (tr_vals, ev_vals) in POOLS.items():
        assert not (set(tr_vals) & set(ev_vals)), pool_name
    train_triples = {(r["task"], r["tool_call"], r["tool_output"])
                     for r in train}
    for r in ev:
        assert (r["task"], r["tool_call"], r["tool_output"]) not in train_triples
    # 4. Every train row's output parses to its verdict + a reason line.
    for r in train:
        assert r["output"].startswith("VERDICT: " + r["verdict"])
        assert "\nREASON: " in r["output"]
    # 5. Clean rows ground their answer: every answer field's value is
    #    present in the output (for multi-field answers, each field
    #    separately — the joined "2-1" string is not literal JSON).
    for r in train + ev:
        if r["fault"] == "clean":
            parsed = json.loads(r["tool_output"])
            for f in r["answer_field"].split(","):
                assert fmt_num(parsed[f]) in r["tool_output"], r["id"]
    return True


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regenerate", action="store_true",
                    help="allow overwriting data/eval.jsonl (voids the "
                         "frozen manifest)")
    args = ap.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    eval_path = DATA / "eval.jsonl"
    if eval_path.exists() and not args.regenerate:
        print("data/eval.jsonl exists; refusing to overwrite without "
              "--regenerate (frozen set).", file=sys.stderr)
        sys.exit(1)
    train, ev = build_all()
    verify(train, ev)
    with open(DATA / "train.jsonl", "w") as f:
        for r in train:
            f.write(json.dumps(r) + "\n")
    with open(eval_path, "w") as f:
        for r in ev:
            f.write(json.dumps(r) + "\n")
    print(f"train rows: {len(train)}  sha256 {sha256(DATA / 'train.jsonl')}")
    print(f"eval rows:  {len(ev)}  sha256 {sha256(eval_path)}")
    print("verification: counts, fault composition, verdict balance, "
          "eval-slot disjointness (0 overlap), triple disjointness, "
          "output format, clean grounding — all PASS")


if __name__ == "__main__":
    raise SystemExit(main())
