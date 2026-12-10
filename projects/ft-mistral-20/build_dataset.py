#!/usr/bin/env python3
"""Candidate #20 — API Breaking-Change Classifier (ft-mistral).

Programmatic dataset generator. Stdlib only, deterministic.

Generates synthetic API changelog diffs from small fictional OpenAPI-style
specs. Labels are exact by construction: the generator applies a known
change operation to a known spec, so the label is the operation, never a
teacher-model guess.

Splits:
  train: 1,500 rows (500 per class) from 6 TRAIN specs.
  eval:    300 rows (100 per class) from 3 EVAL specs, disjoint from train.
Disjoint by construction: different services, different paths, different
field vocabularies; the generator asserts zero diff_text overlap and zero
shared (service, endpoint, field) triples across splits, and unique ids.

Version bumps are drawn INDEPENDENT of label (1.4.1 / 1.5.0 / 2.0.0) so the
version number cannot leak the class. Diff text never contains the words
"breaking", "non-breaking" or "new feature".

Second output mode (call-site correction): BREAKING rows produced by the
mechanical ops (rename field, remove parameter, change type) also carry
`call_site` + `corrected_call` — the minimal corrected call, derived by the
same transform that produced the diff. Other rows carry nulls. The call-site
mode is a secondary diagnostic only; the frozen metric is classification.

Usage:
  python3 build_dataset.py            # writes train.jsonl, eval.jsonl, train_sft.jsonl
  python3 build_dataset.py --check    # regenerate to temp files and compare hashes

Row schema:
  {id, split, label, change_type, service, endpoint, field,
   diff_text, call_site, corrected_call, synthetic: true,
   source: "programmatic generator build_dataset.py"}
"""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

LABELS = ["BREAKING", "NON-BREAKING", "NEW-FEATURE"]
TRAIN_N_PER_CLASS = 500
EVAL_N_PER_CLASS = 100
# Version numbers are drawn INDEPENDENT of label, so they cannot leak it.
# 3 old x 3 new = 9 combos multiply the unique-key space of every op.
OLD_VERSIONS = ["1.3.0", "1.4.0", "1.4.2"]
NEW_VERSIONS = ["1.4.1", "1.5.0", "2.0.0"]


# ---------------------------------------------------------------- specs
def ep(method, path, query=(), body=(), resp=(), enums=None):
    """query/body/resp entries are (name, type) or (name, type, required)."""
    def norm(items):
        out = []
        for it in items:
            if len(it) == 2:
                out.append((it[0], it[1], False))
            else:
                out.append(tuple(it))
        return out
    return {"method": method, "path": path, "query": norm(query),
            "body": norm(body), "resp": norm(resp), "enums": enums or {}}


def spec(service, endpoints, future):
    return {"service": service, "endpoints": endpoints, "future": future}


TRAIN_SPECS = [
    spec("LedgerAPI", [
        ep("GET", "/v1/charges",
           query=[("limit", "integer"), ("status", "string")],
           resp=[("id", "string"), ("amount", "integer"), ("currency", "string"),
                 ("status", "string"), ("user_id", "string"), ("created_at", "string")],
           enums={"status": ["succeeded", "pending", "failed"]}),
        ep("POST", "/v1/charges",
           body=[("amount", "integer", True), ("currency", "string", True),
                 ("user_id", "string", True), ("description", "string")],
           resp=[("id", "string"), ("amount", "integer"), ("currency", "string"),
                 ("status", "string"), ("user_id", "string"), ("created_at", "string")]),
        ep("GET", "/v1/refunds",
           query=[("charge_id", "string")],
           resp=[("id", "string"), ("charge_id", "string"), ("amount", "integer"),
                 ("status", "string"), ("reason", "string")]),
        ep("POST", "/v1/refunds",
           body=[("charge_id", "string", True), ("amount", "integer"),
                 ("reason", "string")],
           resp=[("id", "string"), ("charge_id", "string"), ("amount", "integer"),
                 ("status", "string"), ("reason", "string")]),
        ep("GET", "/v1/customers/{id}",
           resp=[("id", "string"), ("email", "string"), ("name", "string"),
                 ("balance", "integer"), ("active", "boolean")]),
        ep("PATCH", "/v1/customers/{id}",
           body=[("email", "string"), ("name", "string"), ("active", "boolean")],
           resp=[("id", "string"), ("email", "string"), ("name", "string"),
                 ("balance", "integer"), ("active", "boolean")]),
    ], {
        "add_endpoint": [("POST", "/v1/charges/{id}/capture",
                          "captures a previously authorized charge"),
                         ("GET", "/v1/payouts",
                          "lists payouts to the connected account"),
                         ("POST", "/v1/disputes",
                          "opens a dispute on a charge")],
        "add_operation": [("PATCH", "/v1/charges/{id}",
                           "updates a charge's description"),
                          ("DELETE", "/v1/refunds/{id}",
                           "cancels a pending refund")],
        "add_collection": [("GET", "/v1/webhooks",
                            "lists registered webhook endpoints"),
                           ("POST", "/v1/exports",
                            "starts a data export")],
        "add_webhook": ["charge.refunded", "charge.disputed", "payout.sent"],
        "add_nested": [("GET", "/v1/customers/{id}/charges",
                        "lists charges for one customer"),
                       ("GET", "/v1/charges/{id}/refunds",
                        "lists refunds for one charge")],
    }),
    spec("ShipTrack", [
        ep("GET", "/v1/shipments",
           query=[("status", "string"), ("carrier", "string"),
                  ("verbose", "boolean")],
           resp=[("id", "string"), ("tracking_number", "string"),
                 ("status", "string"), ("carrier", "string"),
                 ("weight_kg", "number"), ("destination", "string")],
           enums={"status": ["created", "in_transit", "delivered", "returned"]}),
        ep("POST", "/v1/shipments",
           body=[("destination", "string", True), ("weight_kg", "number", True),
                 ("carrier", "string", True), ("service_level", "string")],
           resp=[("id", "string"), ("tracking_number", "string"),
                 ("status", "string"), ("carrier", "string"),
                 ("weight_kg", "number"), ("destination", "string")]),
        ep("GET", "/v1/tracking/{id}",
           resp=[("id", "string"), ("status", "string"), ("location", "string"),
                 ("updated_at", "string"), ("estimated_delivery", "string")]),
        ep("POST", "/v1/labels",
           body=[("shipment_id", "string", True), ("format", "string")],
           resp=[("id", "string"), ("shipment_id", "string"), ("url", "string"),
                 ("format", "string")],
           enums={"format": ["pdf", "png", "zpl"]}),
        ep("GET", "/v1/carriers",
           resp=[("id", "string"), ("name", "string"), ("code", "string"),
                 ("active", "boolean")]),
    ], {
        "add_endpoint": [("POST", "/v1/shipments/{id}/cancel",
                          "cancels a shipment before dispatch"),
                         ("GET", "/v1/rates", "quotes shipping rates"),
                         ("POST", "/v1/returns", "creates a return label")],
        "add_operation": [("PATCH", "/v1/shipments/{id}",
                           "updates a shipment's destination"),
                          ("DELETE", "/v1/labels/{id}",
                           "voids a printed label")],
        "add_collection": [("GET", "/v1/webhooks",
                            "lists registered webhook endpoints"),
                           ("GET", "/v1/zones", "lists shipping zones")],
        "add_webhook": ["shipment.delivered", "shipment.delayed", "label.voided"],
        "add_nested": [("GET", "/v1/shipments/{id}/events",
                        "lists tracking events for one shipment"),
                       ("GET", "/v1/carriers/{id}/services",
                        "lists services for one carrier")],
    }),
    spec("NoteHub", [
        ep("GET", "/v1/notes",
           query=[("tag", "string"), ("limit", "integer")],
           resp=[("id", "string"), ("title", "string"), ("body", "string"),
                 ("tag", "string"), ("archived", "boolean")]),
        ep("POST", "/v1/notes",
           body=[("title", "string", True), ("body", "string", True),
                 ("tag", "string")],
           resp=[("id", "string"), ("title", "string"), ("body", "string"),
                 ("tag", "string"), ("archived", "boolean")]),
        ep("PATCH", "/v1/notes/{id}",
           body=[("title", "string"), ("body", "string"),
                 ("archived", "boolean")],
           resp=[("id", "string"), ("title", "string"), ("body", "string"),
                 ("tag", "string"), ("archived", "boolean")]),
        ep("DELETE", "/v1/notes/{id}",
           resp=[("id", "string"), ("deleted", "boolean")]),
        ep("GET", "/v1/notebooks",
           resp=[("id", "string"), ("name", "string"),
                 ("note_count", "integer"), ("owner_id", "string")]),
        ep("POST", "/v1/tags",
           body=[("name", "string", True), ("color", "string")],
           resp=[("id", "string"), ("name", "string"), ("color", "string")]),
    ], {
        "add_endpoint": [("POST", "/v1/notes/{id}/share",
                          "shares a note with another user"),
                         ("GET", "/v1/search", "searches notes by text"),
                         ("POST", "/v1/notebooks/{id}/archive",
                          "archives a notebook")],
        "add_operation": [("PATCH", "/v1/notebooks/{id}",
                           "renames a notebook"),
                          ("DELETE", "/v1/tags/{id}", "deletes a tag")],
        "add_collection": [("GET", "/v1/templates", "lists note templates"),
                           ("POST", "/v1/exports",
                            "exports a notebook as a file")],
        "add_webhook": ["note.shared", "notebook.archived", "tag.created"],
        "add_nested": [("GET", "/v1/notebooks/{id}/notes",
                        "lists notes in one notebook"),
                       ("GET", "/v1/notes/{id}/history",
                        "lists revision history for one note")],
    }),
    spec("FitLog", [
        ep("GET", "/v1/workouts",
           query=[("athlete_id", "string"), ("type", "string")],
           resp=[("id", "string"), ("athlete_id", "string"), ("type", "string"),
                 ("duration_min", "integer"), ("calories", "integer"),
                 ("recorded_at", "string")],
           enums={"type": ["run", "ride", "swim", "lift"]}),
        ep("POST", "/v1/workouts",
           body=[("athlete_id", "string", True), ("type", "string", True),
                 ("duration_min", "integer", True), ("calories", "integer")],
           resp=[("id", "string"), ("athlete_id", "string"), ("type", "string"),
                 ("duration_min", "integer"), ("calories", "integer"),
                 ("recorded_at", "string")]),
        ep("GET", "/v1/athletes/{id}",
           resp=[("id", "string"), ("name", "string"), ("age", "integer"),
                 ("weight_kg", "number"), ("goal_id", "string")]),
        ep("POST", "/v1/goals",
           body=[("athlete_id", "string", True), ("target", "string", True),
                 ("deadline", "string")],
           resp=[("id", "string"), ("athlete_id", "string"),
                 ("target", "string"), ("progress", "number"),
                 ("deadline", "string")]),
        ep("GET", "/v1/goals/{id}",
           resp=[("id", "string"), ("athlete_id", "string"),
                 ("target", "string"), ("progress", "number"),
                 ("deadline", "string")]),
    ], {
        "add_endpoint": [("POST", "/v1/workouts/{id}/split",
                          "records a split time on a workout"),
                         ("GET", "/v1/leaderboards",
                          "lists weekly leaderboards"),
                         ("POST", "/v1/challenges",
                          "creates a fitness challenge")],
        "add_operation": [("PATCH", "/v1/athletes/{id}",
                           "updates an athlete's profile"),
                          ("DELETE", "/v1/goals/{id}", "deletes a goal")],
        "add_collection": [("GET", "/v1/activities",
                            "lists recent activities across athletes"),
                           ("POST", "/v1/exports", "exports workout history")],
        "add_webhook": ["goal.achieved", "workout.logged", "challenge.joined"],
        "add_nested": [("GET", "/v1/athletes/{id}/workouts",
                        "lists workouts for one athlete"),
                       ("GET", "/v1/goals/{id}/progress",
                        "returns progress detail for one goal")],
    }),
    spec("MenuBoard", [
        ep("GET", "/v1/menus",
           resp=[("id", "string"), ("name", "string"), ("active", "boolean"),
                 ("item_count", "integer")]),
        ep("POST", "/v1/orders",
           body=[("menu_id", "string", True), ("items", "array", True),
                 ("table", "integer"), ("notes", "string")],
           resp=[("id", "string"), ("menu_id", "string"), ("status", "string"),
                 ("total", "number"), ("table", "integer")],
           enums={"status": ["placed", "preparing", "served", "cancelled"]}),
        ep("GET", "/v1/orders/{id}",
           resp=[("id", "string"), ("menu_id", "string"), ("status", "string"),
                 ("total", "number"), ("table", "integer")]),
        ep("PATCH", "/v1/orders/{id}",
           body=[("status", "string"), ("notes", "string")],
           resp=[("id", "string"), ("menu_id", "string"), ("status", "string"),
                 ("total", "number"), ("table", "integer")]),
        ep("GET", "/v1/items",
           query=[("menu_id", "string"), ("available", "boolean")],
           resp=[("id", "string"), ("name", "string"), ("price", "number"),
                 ("available", "boolean"), ("category", "string")],
           enums={"category": ["starter", "main", "dessert", "drink"]}),
        ep("POST", "/v1/items",
           body=[("name", "string", True), ("price", "number", True),
                 ("category", "string", True)],
           resp=[("id", "string"), ("name", "string"), ("price", "number"),
                 ("available", "boolean"), ("category", "string")]),
    ], {
        "add_endpoint": [("POST", "/v1/orders/{id}/pay",
                          "takes payment for an order"),
                         ("GET", "/v1/tables",
                          "lists dining tables and status"),
                         ("POST", "/v1/reservations",
                          "creates a table reservation")],
        "add_operation": [("PATCH", "/v1/items/{id}",
                           "updates an item's price"),
                          ("DELETE", "/v1/menus/{id}", "removes a menu")],
        "add_collection": [("GET", "/v1/coupons", "lists active coupons"),
                           ("POST", "/v1/feedback",
                            "records diner feedback")],
        "add_webhook": ["order.served", "order.paid", "table.freed"],
        "add_nested": [("GET", "/v1/menus/{id}/items",
                        "lists items on one menu"),
                       ("GET", "/v1/orders/{id}/receipt",
                        "returns the receipt for one order")],
    }),
    spec("TicketDesk", [
        ep("GET", "/v1/tickets",
           query=[("status", "string"), ("priority", "string"),
                  ("assignee", "string")],
           resp=[("id", "string"), ("title", "string"), ("status", "string"),
                 ("priority", "string"), ("assignee", "string"),
                 ("created_at", "string")],
           enums={"status": ["open", "in_progress", "resolved", "closed"],
                  "priority": ["low", "medium", "high", "urgent"]}),
        ep("POST", "/v1/tickets",
           body=[("title", "string", True), ("description", "string", True),
                 ("priority", "string")],
           resp=[("id", "string"), ("title", "string"), ("status", "string"),
                 ("priority", "string"), ("assignee", "string"),
                 ("created_at", "string")]),
        ep("PATCH", "/v1/tickets/{id}",
           body=[("status", "string"), ("assignee", "string"),
                 ("priority", "string")],
           resp=[("id", "string"), ("title", "string"), ("status", "string"),
                 ("priority", "string"), ("assignee", "string"),
                 ("created_at", "string")]),
        ep("GET", "/v1/agents",
           resp=[("id", "string"), ("name", "string"), ("email", "string"),
                 ("team", "string"), ("on_shift", "boolean")]),
        ep("POST", "/v1/queues",
           body=[("name", "string", True), ("team", "string", True)],
           resp=[("id", "string"), ("name", "string"), ("team", "string"),
                 ("open_count", "integer")]),
        ep("GET", "/v1/queues/{id}",
           resp=[("id", "string"), ("name", "string"), ("team", "string"),
                 ("open_count", "integer")]),
    ], {
        "add_endpoint": [("POST", "/v1/tickets/{id}/escalate",
                          "escalates a ticket to the next tier"),
                         ("GET", "/v1/reports",
                          "lists support volume reports"),
                         ("POST", "/v1/macros", "creates a reply macro")],
        "add_operation": [("PATCH", "/v1/agents/{id}",
                           "updates an agent's team"),
                          ("DELETE", "/v1/queues/{id}",
                           "removes an empty queue")],
        "add_collection": [("GET", "/v1/slas",
                            "lists service-level policies"),
                           ("POST", "/v1/surveys",
                            "sends a satisfaction survey")],
        "add_webhook": ["ticket.escalated", "ticket.resolved",
                        "survey.completed"],
        "add_nested": [("GET", "/v1/tickets/{id}/comments",
                        "lists comments on one ticket"),
                       ("GET", "/v1/agents/{id}/tickets",
                        "lists tickets assigned to one agent")],
    }),
]

EVAL_SPECS = [
    spec("PayGate", [
        ep("GET", "/v1/invoices",
           query=[("status", "string"), ("customer_id", "string")],
           resp=[("id", "string"), ("customer_id", "string"),
                 ("amount", "integer"), ("currency", "string"),
                 ("status", "string"), ("due_date", "string")],
           enums={"status": ["draft", "sent", "paid", "overdue"]}),
        ep("POST", "/v1/invoices",
           body=[("customer_id", "string", True), ("amount", "integer", True),
                 ("currency", "string", True), ("due_date", "string")],
           resp=[("id", "string"), ("customer_id", "string"),
                 ("amount", "integer"), ("currency", "string"),
                 ("status", "string"), ("due_date", "string")]),
        ep("GET", "/v1/subscriptions/{id}",
           resp=[("id", "string"), ("customer_id", "string"),
                 ("plan_id", "string"), ("status", "string"),
                 ("current_period_end", "string")],
           enums={"status": ["active", "past_due", "cancelled"]}),
        ep("PATCH", "/v1/subscriptions/{id}",
           body=[("plan_id", "string"), ("status", "string")],
           resp=[("id", "string"), ("customer_id", "string"),
                 ("plan_id", "string"), ("status", "string"),
                 ("current_period_end", "string")]),
        ep("POST", "/v1/plans",
           body=[("name", "string", True), ("price", "integer", True),
                 ("interval", "string", True)],
           resp=[("id", "string"), ("name", "string"), ("price", "integer"),
                 ("interval", "string"), ("active", "boolean")],
           enums={"interval": ["month", "year"]}),
        ep("GET", "/v1/plans",
           resp=[("id", "string"), ("name", "string"), ("price", "integer"),
                 ("interval", "string"), ("active", "boolean")]),
    ], {
        "add_endpoint": [("POST", "/v1/invoices/{id}/void",
                          "voids an unpaid invoice"),
                         ("GET", "/v1/payments", "lists received payments"),
                         ("POST", "/v1/credits", "issues a credit note")],
        "add_operation": [("PATCH", "/v1/plans/{id}",
                           "updates a plan's price"),
                          ("DELETE", "/v1/invoices/{id}",
                           "deletes a draft invoice")],
        "add_collection": [("GET", "/v1/webhooks",
                            "lists registered webhook endpoints"),
                           ("GET", "/v1/tax-rates", "lists tax rates")],
        "add_webhook": ["invoice.paid", "subscription.cancelled",
                        "payment.failed"],
        "add_nested": [("GET", "/v1/subscriptions/{id}/invoices",
                        "lists invoices for one subscription"),
                       ("GET", "/v1/plans/{id}/subscribers",
                        "lists subscribers to one plan")],
    }),
    spec("WeatherDeck", [
        ep("GET", "/v1/forecasts",
           query=[("station_id", "string"), ("days", "integer")],
           resp=[("station_id", "string"), ("date", "string"),
                 ("high_c", "number"), ("low_c", "number"),
                 ("condition", "string"), ("precip_mm", "number")],
           enums={"condition": ["sunny", "cloudy", "rain", "snow"]}),
        ep("GET", "/v1/stations",
           resp=[("id", "string"), ("name", "string"), ("latitude", "number"),
                 ("longitude", "number"), ("elevation_m", "integer")]),
        ep("POST", "/v1/alerts",
           body=[("station_id", "string", True), ("severity", "string", True),
                 ("message", "string", True)],
           resp=[("id", "string"), ("station_id", "string"),
                 ("severity", "string"), ("message", "string"),
                 ("active", "boolean")],
           enums={"severity": ["watch", "warning", "emergency"]}),
        ep("GET", "/v1/alerts/{id}",
           resp=[("id", "string"), ("station_id", "string"),
                 ("severity", "string"), ("message", "string"),
                 ("active", "boolean")]),
        ep("POST", "/v1/observations",
           body=[("station_id", "string", True), ("temp_c", "number", True),
                 ("humidity", "integer")],
           resp=[("id", "string"), ("station_id", "string"),
                 ("temp_c", "number"), ("humidity", "integer"),
                 ("recorded_at", "string")]),
    ], {
        "add_endpoint": [("POST", "/v1/alerts/{id}/acknowledge",
                          "acknowledges an active alert"),
                         ("GET", "/v1/climate",
                          "returns monthly climate normals"),
                         ("POST", "/v1/subscriptions",
                          "subscribes to station updates")],
        "add_operation": [("PATCH", "/v1/stations/{id}",
                           "updates a station's location"),
                          ("DELETE", "/v1/alerts/{id}", "withdraws an alert")],
        "add_collection": [("GET", "/v1/radar",
                            "lists radar imagery layers"),
                           ("POST", "/v1/exports",
                            "exports station readings")],
        "add_webhook": ["alert.issued", "alert.expired", "station.offline"],
        "add_nested": [("GET", "/v1/stations/{id}/forecasts",
                        "returns forecasts for one station"),
                       ("GET", "/v1/alerts/{id}/history",
                        "lists status changes for one alert")],
    }),
    spec("BookShelf", [
        ep("GET", "/v1/books",
           query=[("author", "string"), ("available", "boolean")],
           resp=[("id", "string"), ("title", "string"), ("author", "string"),
                 ("isbn", "string"), ("available", "boolean"),
                 ("shelf", "string")]),
        ep("POST", "/v1/books",
           body=[("title", "string", True), ("author", "string", True),
                 ("isbn", "string", True), ("shelf", "string")],
           resp=[("id", "string"), ("title", "string"), ("author", "string"),
                 ("isbn", "string"), ("available", "boolean"),
                 ("shelf", "string")]),
        ep("GET", "/v1/loans",
           query=[("member_id", "string"), ("overdue", "boolean")],
           resp=[("id", "string"), ("book_id", "string"),
                 ("member_id", "string"), ("due_date", "string"),
                 ("returned", "boolean")]),
        ep("POST", "/v1/loans",
           body=[("book_id", "string", True), ("member_id", "string", True),
                 ("due_date", "string", True)],
           resp=[("id", "string"), ("book_id", "string"),
                 ("member_id", "string"), ("due_date", "string"),
                 ("returned", "boolean")]),
        ep("PATCH", "/v1/loans/{id}",
           body=[("due_date", "string"), ("returned", "boolean")],
           resp=[("id", "string"), ("book_id", "string"),
                 ("member_id", "string"), ("due_date", "string"),
                 ("returned", "boolean")]),
        ep("GET", "/v1/members/{id}",
           resp=[("id", "string"), ("name", "string"), ("email", "string"),
                 ("member_since", "string"), ("active", "boolean")]),
    ], {
        "add_endpoint": [("POST", "/v1/loans/{id}/renew",
                          "extends a loan's due date"),
                         ("GET", "/v1/holds", "lists active holds"),
                         ("POST", "/v1/fines", "records a fine")],
        "add_operation": [("PATCH", "/v1/books/{id}",
                           "updates a book's shelf"),
                          ("DELETE", "/v1/members/{id}",
                           "removes a member record")],
        "add_collection": [("GET", "/v1/authors",
                            "lists authors in the catalogue"),
                           ("POST", "/v1/recommendations",
                            "requests reading recommendations")],
        "add_webhook": ["loan.overdue", "book.returned", "hold.ready"],
        "add_nested": [("GET", "/v1/members/{id}/loans",
                        "lists loans for one member"),
                       ("GET", "/v1/books/{id}/loans",
                        "lists loan history for one book")],
    }),
]

# Pools for additive ops (checked against the endpoint so nothing collides).
ADD_RESP_FIELDS = [("trace_id", "string"), ("request_id", "string"),
                   ("updated_at", "string"), ("metadata", "object"),
                   ("tags", "array"), ("locale", "string"),
                   ("version", "string")]
ADD_QUERY_PARAMS = [("limit", "integer"), ("offset", "integer"),
                    ("sort", "string"), ("locale", "string"),
                    ("fields", "string"), ("include_archived", "boolean")]
ADD_BODY_FIELDS = [("notes", "string"), ("metadata", "object"),
                   ("tags", "array"), ("locale", "string"),
                   ("dry_run", "boolean")]
ADD_ENUM_VALUES = ["archived", "refunded", "snoozed", "exported", "verified",
                   "beta", "legacy"]

# Numeric-ish field names, for the type-change op (literals stay plausible).
NUMERIC_FIELDS = {"amount", "price", "total", "count", "limit", "age",
                  "weight_kg", "duration_min", "calories", "elevation_m",
                  "temp_c", "humidity", "precip_mm", "high_c", "low_c",
                  "progress", "balance", "note_count", "open_count",
                  "item_count", "table", "per_page", "page"}
TYPE_CHANGE = {
    # old_type -> (new_type, old_literal, new_literal)
    "string": ("integer", '"100"', "100"),
    "integer": ("string", "100", '"100"'),
    "boolean": ("string", "true", '"true"'),
    "number": ("integer", "9.99", "10"),
}


def camelize(snake):
    parts = snake.split("_")
    return parts[0] + "".join(p.title() for p in parts[1:])


def literal_for(ftype):
    return {"string": '"x"', "integer": "10", "boolean": "True",
            "number": "9.99", "array": '["a"]', "object": "{}"}.get(ftype, '"x"')


def diff_text(service, old_ver, new_ver, endpoint, change, old, new):
    return (f"Service: {service} — API {old_ver} → {new_ver}\n"
            f"Endpoint: {endpoint}\n"
            f"Change: {change}\n"
            f"Old: {old}\n"
            f"New: {new}")


def row(label, change_type, sp, endpoint, field, change, old, new,
        rng, call_site=None, corrected_call=None):
    old_ver = rng.choice(OLD_VERSIONS)
    new_ver = rng.choice(NEW_VERSIONS)
    return {"label": label, "change_type": change_type,
            "service": sp["service"], "endpoint": endpoint, "field": field,
            "diff_text": diff_text(sp["service"], old_ver, new_ver, endpoint,
                                   change, old, new),
            "call_site": call_site, "corrected_call": corrected_call}


def endpoint_label(e):
    return f"{e['method']} {e['path']}"


# ------------------------------------------------------------------ ops
def op_b1_rename_field(rng, sp, e):
    cands = [f for f in e["resp"] if "_" in f[0]]
    if not cands:
        return None
    name, ftype, _ = rng.choice(cands)
    new_name = camelize(name)
    endp = endpoint_label(e)
    return row("BREAKING", "rename_field", sp, endp, name,
               f"Renamed response field `{name}` to `{new_name}`.",
               f'response field "{name}" ({ftype})',
               f'response field "{new_name}" ({ftype})', rng,
               call_site=f'resp["{name}"]',
               corrected_call=f'resp["{new_name}"]')


def op_b2_remove_param(rng, sp, e):
    opts = [q for q in e["query"] if not q[2]]
    if not opts:
        return None
    name, ftype, _ = rng.choice(opts)
    endp = endpoint_label(e)
    lit = literal_for(ftype)
    return row("BREAKING", "remove_param", sp, endp, name,
               f"Removed query parameter `{name}` from {endp}. "
               f"Clients passing `{name}` now receive a 400 error.",
               f"query parameter `{name}` ({ftype}, optional)",
               f"query parameter `{name}` removed", rng,
               call_site=f'client.{e["method"].lower()}("{e["path"]}", '
                         f'params={{"{name}": {lit}}})',
               corrected_call=f'client.{e["method"].lower()}("{e["path"]}")')


def op_b3_change_type(rng, sp, e):
    # body fields only: the client supplies the value, so the fix is mechanical
    cands = []
    for name, ftype, req in e["body"]:
        if ftype not in TYPE_CHANGE:
            continue
        if name not in NUMERIC_FIELDS and ftype != "boolean":
            continue
        cands.append((name, ftype))
    if not cands:
        return None
    name, ftype = rng.choice(cands)
    new_type, old_lit, new_lit = TYPE_CHANGE[ftype]
    endp = endpoint_label(e)
    return row("BREAKING", "change_type", sp, endp, name,
               f"Changed request field `{name}` from {ftype} to {new_type} "
               f"in {endp}.",
               f'request field "{name}" ({ftype})',
               f'request field "{name}" ({new_type})', rng,
               call_site=f'payload = {{"{name}": {old_lit}}}',
               corrected_call=f'payload = {{"{name}": {new_lit}}}')


def op_b4_remove_resp_field(rng, sp, e):
    if not e["resp"]:
        return None
    name, ftype, _ = rng.choice(e["resp"])
    endp = endpoint_label(e)
    return row("BREAKING", "remove_response_field", sp, endp, name,
               f"Removed response field `{name}` from {endp}.",
               f'response field "{name}" ({ftype})',
               f'response field "{name}" removed', rng)


def op_b5_optional_to_required(rng, sp, e):
    opts = [(n, t, "query parameter") for n, t, req in e["query"] if not req]
    opts += [(n, t, "request field") for n, t, req in e["body"] if not req]
    if not opts:
        return None
    name, ftype, kind = rng.choice(opts)
    endp = endpoint_label(e)
    return row("BREAKING", "optional_to_required", sp, endp, name,
               f"{kind.capitalize()} `{name}` is now required in {endp} "
               f"(was optional). Requests omitting it now receive a 400 error.",
               f"{kind} `{name}` ({ftype}, optional)",
               f"{kind} `{name}` ({ftype}, required)", rng)


def op_b6_remove_enum_value(rng, sp, e):
    if not e["enums"]:
        return None
    field = rng.choice(list(e["enums"].keys()))
    value = rng.choice(e["enums"][field])
    endp = endpoint_label(e)
    rest = [v for v in e["enums"][field] if v != value]
    return row("BREAKING", "remove_enum_value", sp, endp, field,
               f"Removed `{value}` from the allowed values of `{field}` "
               f"in {endp}.",
               f'`{field}` allowed values: {", ".join(e["enums"][field])}',
               f'`{field}` allowed values: {", ".join(rest)}', rng)


def op_b7_remove_endpoint(rng, sp, e):
    endp = endpoint_label(e)
    return row("BREAKING", "remove_endpoint", sp, endp, "(endpoint)",
               f"Removed endpoint {endp}. Requests to it now return 404.",
               f"endpoint {endp} exists",
               f"endpoint {endp} removed", rng)


def op_b8_change_auth(rng, sp, e):
    endp = endpoint_label(e)
    return row("BREAKING", "change_auth", sp, endp, "(auth)",
               f"Authentication for {endp} changed from API key header "
               f"`X-API-Key` to OAuth 2.0 bearer token. API keys are no "
               f"longer accepted.",
               "auth: API key header `X-API-Key`",
               "auth: OAuth 2.0 bearer token", rng)


def op_n1_add_resp_field(rng, sp, e):
    have = {f[0] for f in e["resp"]}
    cands = [f for f in ADD_RESP_FIELDS if f[0] not in have]
    if not cands:
        return None
    name, ftype = rng.choice(cands)
    endp = endpoint_label(e)
    return row("NON-BREAKING", "add_optional_response_field", sp, endp, name,
               f"Added optional response field `{name}` ({ftype}) to {endp}. "
               f"Existing clients are unaffected.",
               f'response field "{name}" absent',
               f'response field "{name}" ({ftype}, optional)', rng)


def op_n2_add_param(rng, sp, e):
    have = {q[0] for q in e["query"]}
    cands = [p for p in ADD_QUERY_PARAMS if p[0] not in have]
    if not cands:
        return None
    name, ftype = rng.choice(cands)
    endp = endpoint_label(e)
    return row("NON-BREAKING", "add_optional_param", sp, endp, name,
               f"Added optional query parameter `{name}` ({ftype}) to {endp}.",
               f"query parameter `{name}` absent",
               f"query parameter `{name}` ({ftype}, optional)", rng)


def op_n3_add_enum_value(rng, sp, e):
    if not e["enums"]:
        return None
    field = rng.choice(list(e["enums"].keys()))
    cands = [v for v in ADD_ENUM_VALUES if v not in e["enums"][field]]
    if not cands:
        return None
    value = rng.choice(cands)
    endp = endpoint_label(e)
    return row("NON-BREAKING", "add_enum_value", sp, endp, field,
               f"Added `{value}` to the allowed values of `{field}` "
               f"in {endp}.",
               f'`{field}` allowed values: {", ".join(e["enums"][field])}',
               f'`{field}` allowed values: '
               f'{", ".join(e["enums"][field] + [value])}', rng)


def op_n4_deprecate(rng, sp, e):
    endp = endpoint_label(e)
    others = [x for x in sp["endpoints"] if x["path"] != e["path"]]
    if not others:
        return None
    repl = rng.choice(others)
    repl_endp = endpoint_label(repl)
    return row("NON-BREAKING", "deprecate_endpoint", sp, endp, "(endpoint)",
               f"Deprecated {endp}. It still works; use {repl_endp} "
               f"instead. A Sunset header is returned; no removal date "
               f"is set.",
               f"endpoint {endp} active, no deprecation",
               f"endpoint {endp} deprecated, still functional; "
               f"replacement {repl_endp}", rng)


def op_n5_widen_constraint(rng, sp, e):
    cands = [(n, t) for n, t, _ in e["body"] + e["resp"]
             if t in ("string", "integer")]
    if not cands:
        return None
    name, ftype = rng.choice(cands)
    endp = endpoint_label(e)
    if ftype == "string":
        change = (f"Relaxed the maximum length of `{name}` from 50 to 200 "
                  f"characters in {endp}.")
        old, new = f"`{name}` maximum length 50", f"`{name}` maximum length 200"
    else:
        change = (f"Relaxed the minimum value of `{name}` from 1 to 0 "
                  f"in {endp}.")
        old, new = f"`{name}` minimum 1", f"`{name}` minimum 0"
    return row("NON-BREAKING", "widen_constraint", sp, endp, name,
               change, old, new, rng)


def op_n6_add_body_field(rng, sp, e):
    if e["method"] not in ("POST", "PATCH", "PUT"):
        return None
    have = {f[0] for f in e["body"]}
    cands = [f for f in ADD_BODY_FIELDS if f[0] not in have]
    if not cands:
        return None
    name, ftype = rng.choice(cands)
    endp = endpoint_label(e)
    return row("NON-BREAKING", "add_optional_request_field", sp, endp, name,
               f"Added optional request field `{name}` ({ftype}) to {endp}.",
               f'request field "{name}" absent',
               f'request field "{name}" ({ftype}, optional)', rng)


def op_n7_add_pagination(rng, sp, e):
    if e["method"] != "GET":
        return None
    have_q = {q[0] for q in e["query"]}
    have_r = {f[0] for f in e["resp"]}
    if "page" in have_q or "total" in have_r:
        return None
    endp = endpoint_label(e)
    return row("NON-BREAKING", "add_pagination", sp, endp, "page",
               f"Added optional pagination to {endp}: query parameters "
               f"`page` and `per_page`, and response field `total` (integer).",
               "no pagination; full list returned",
               "optional `page` / `per_page` query parameters; "
               "`total` (integer) in response", rng)


def _future_op(key, label, change_type, field_fn):
    def op(rng, sp, e):
        pool = sp["future"][key]
        existing = {(x["method"], x["path"]) for x in sp["endpoints"]}
        if key in ("add_endpoint", "add_operation", "add_collection",
                   "add_nested"):
            cands = [(m, p, d) for m, p, d in pool if (m, p) not in existing]
            if not cands:
                return None
            method, path, desc = rng.choice(cands)
            endp = f"{method} {path}"
            return row(label, change_type, sp, endp, field_fn(path, desc),
                       f"Added new endpoint {endp} — {desc}.",
                       f"endpoint {endp} absent",
                       f"endpoint {endp} exists", rng)
        # webhook event
        event = rng.choice(pool)
        return row(label, change_type, sp, "POST /v1/webhooks", event,
                   f"Added new webhook event `{event}` — delivered to "
                   f"subscribed endpoints when it occurs.",
                   f"webhook event `{event}` absent",
                   f"webhook event `{event}` delivered", rng)
    return op


OPS = {
    "BREAKING": [op_b1_rename_field, op_b2_remove_param, op_b3_change_type,
                 op_b4_remove_resp_field, op_b5_optional_to_required,
                 op_b6_remove_enum_value, op_b7_remove_endpoint,
                 op_b8_change_auth],
    "NON-BREAKING": [op_n1_add_resp_field, op_n2_add_param, op_n3_add_enum_value,
                     op_n4_deprecate, op_n5_widen_constraint,
                     op_n6_add_body_field, op_n7_add_pagination],
    "NEW-FEATURE": [
        _future_op("add_endpoint", "NEW-FEATURE", "add_endpoint",
                   lambda p, d: "(endpoint)"),
        _future_op("add_operation", "NEW-FEATURE", "add_operation",
                   lambda p, d: "(endpoint)"),
        _future_op("add_collection", "NEW-FEATURE", "add_resource_collection",
                   lambda p, d: "(endpoint)"),
        _future_op("add_webhook", "NEW-FEATURE", "add_webhook_event",
                   lambda p, d: p),
        _future_op("add_nested", "NEW-FEATURE", "add_nested_subresource",
                   lambda p, d: "(endpoint)"),
    ],
}


# ---------------------------------------------------------------- prompts
def build_prompt(r):
    return (
        "You are an API compatibility classifier. Given one API changelog "
        "entry, classify the change and name the affected surface. Reply "
        "with exactly two lines and nothing else:\n"
        "CLASS: <BREAKING | NON-BREAKING | NEW-FEATURE>\n"
        "SURFACE: <METHOD> <path> :: <field>\n"
        "\nCHANGELOG:\n" + r["diff_text"])


def gold_output(r):
    return (f"CLASS: {r['label']}\n"
            f"SURFACE: {r['endpoint']} :: {r['field']}")


def build_callsite_prompt(r):
    return (
        "You are an API migration assistant. Given an API change and a "
        "client call site that uses the old API, emit the minimal corrected "
        "call. Reply with exactly one line and nothing else:\n"
        "CORRECTED: <code>\n"
        "\nCHANGELOG:\n" + r["diff_text"] +
        "\n\nCALL SITE:\n" + r["call_site"])


def gold_callsite_output(r):
    return f"CORRECTED: {r['corrected_call']}"


# -------------------------------------------------------------- generation
def generate(specs, rng, n_per_class, split, prefix):
    rows = []
    seen_keys = set()
    for label in LABELS:
        ops = OPS[label]
        # Per-op quota: even representation of every change operation.
        base, rem = divmod(n_per_class, len(ops))
        quotas = [base + (1 if i < rem else 0) for i in range(len(ops))]
        for op, quota in zip(ops, quotas):
            made = 0
            attempts = 0
            while made < quota and attempts < 20000:
                attempts += 1
                sp = rng.choice(specs)
                e = rng.choice(sp["endpoints"])
                r = op(rng, sp, e)
                if r is None:
                    continue
                key = (r["service"], r["endpoint"], r["field"],
                       r["change_type"], r["diff_text"])
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                r["id"] = f"{prefix}-{len(rows):04d}"
                r["split"] = split
                r["synthetic"] = True
                r["source"] = "programmatic generator build_dataset.py"
                rows.append(r)
                made += 1
            if made < quota:
                raise RuntimeError(
                    f"{split} {label} {op.__name__}: only "
                    f"{made}/{quota} (key space exhausted)")
    return rows


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="regenerate to temp files and compare hashes only")
    args = ap.parse_args()

    train = generate(TRAIN_SPECS, random.Random(617), TRAIN_N_PER_CLASS,
                     "train", "train")
    eval_rows = generate(EVAL_SPECS, random.Random(619), EVAL_N_PER_CLASS,
                         "eval", "eval")

    # ---- disjointness assertions (fail the build otherwise) ----
    train_services = {r["service"] for r in train}
    eval_services = {r["service"] for r in eval_rows}
    assert not train_services & eval_services, "spec overlap across splits"
    train_texts = {r["diff_text"] for r in train}
    eval_texts = {r["diff_text"] for r in eval_rows}
    assert not train_texts & eval_texts, "diff_text overlap across splits"
    train_keys = {(r["service"], r["endpoint"], r["field"]) for r in train}
    eval_keys = {(r["service"], r["endpoint"], r["field"]) for r in eval_rows}
    assert not train_keys & eval_keys, "surface overlap across splits"
    assert len({r["id"] for r in train + eval_rows}) == len(train + eval_rows)
    for rows, n in ((train, TRAIN_N_PER_CLASS), (eval_rows, EVAL_N_PER_CLASS)):
        for label in LABELS:
            got = sum(1 for r in rows if r["label"] == label)
            assert got == n, f"{label}: {got} != {n}"
    # no label-leak words in any diff text
    for r in train + eval_rows:
        low = r["diff_text"].lower()
        assert "breaking" not in low and "non-breaking" not in low \
            and "new feature" not in low, r["id"]
    # future-pool endpoints never collide with real spec endpoints
    for sp in TRAIN_SPECS + EVAL_SPECS:
        existing = {(x["method"], x["path"]) for x in sp["endpoints"]}
        for key in ("add_endpoint", "add_operation", "add_collection",
                    "add_nested"):
            for m, p, _ in sp["future"][key]:
                assert (m, p) not in existing, (sp["service"], m, p)

    outdir = HERE if not args.check else Path("/tmp/api-bc-check")
    outdir.mkdir(parents=True, exist_ok=True)
    train_path = outdir / "train.jsonl"
    eval_path = outdir / "eval.jsonl"
    sft_path = outdir / "train_sft.jsonl"
    with open(train_path, "w") as f:
        for r in train:
            f.write(json.dumps(r) + "\n")
    with open(eval_path, "w") as f:
        for r in eval_rows:
            f.write(json.dumps(r) + "\n")
    # SFT export: one classify example per train row + one call-site example
    # per train row that carries a mechanical call-site pair.
    sft_rows = []
    for r in train:
        sft_rows.append({"text": build_prompt(r) + "\n" + gold_output(r)})
        if r["call_site"]:
            sft_rows.append({"text": build_callsite_prompt(r) + "\n"
                             + gold_callsite_output(r)})
    with open(sft_path, "w") as f:
        for s in sft_rows:
            f.write(json.dumps(s) + "\n")

    n_callsite_train = sum(1 for r in train if r["call_site"])
    n_callsite_eval = sum(1 for r in eval_rows if r["call_site"])
    print(f"train: {len(train)} rows "
          f"({', '.join(f'{l}={sum(1 for r in train if r['label']==l)}' for l in LABELS)})")
    print(f"eval:  {len(eval_rows)} rows "
          f"({', '.join(f'{l}={sum(1 for r in eval_rows if r['label']==l)}' for l in LABELS)})")
    print(f"train_sft: {len(sft_rows)} rows "
          f"(1,500 classify + {n_callsite_train} call-site)")
    print(f"call-site pairs: train {n_callsite_train}, eval {n_callsite_eval}")
    print(f"train.jsonl sha256: {sha256_file(train_path)}")
    print(f"eval.jsonl sha256: {sha256_file(eval_path)}")
    print(f"train_sft.jsonl sha256: {sha256_file(sft_path)}")
    if args.check:
        for name in ("train.jsonl", "eval.jsonl", "train_sft.jsonl"):
            a = sha256_file(HERE / name)
            b = sha256_file(outdir / name)
            print(f"{name}: {'IDENTICAL' if a == b else 'DIFFERS!!'}")
            assert a == b, name


if __name__ == "__main__":
    sys.exit(main())
