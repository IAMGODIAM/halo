"""Hash-chained decision receipts, R4 schema v3 — Chancellor Judge, Ministral prompt-compression entry.

The product of this entry is verifiability of its own scores, so the
receipts are the point, not an afterthought. This module implements
the R4 receipt schema (schema e5.decision_receipt.v3) as used by the
Dec 5, 2026 Chancellor audit log and the Upland algorithm receipts
(~/workspace/council-r4/upland-algorithm/receipts/receipts.jsonl):

  * One JSON object per line in receipts.jsonl (append-only).
  * Each entry carries: schema, seq, ts (ISO), ts_seconds, did, scope,
    action, action_class, path, http_status, approved, decider,
    rationale, cost, prev_hash, parent_provenance, door_call,
    canonical, entry_hash, sig_alg, signing_key, signature.
  * seq 0 has prev_hash "GENESIS". Every later entry's prev_hash is
    the previous entry's entry_hash.
  * entry_hash = sha256 of the canonical string (UTF-8). The canonical
    string is a newline-joined, field-labelled rendering of the entry
    WITHOUT entry_hash/signature — recomputable by any reader from the
    entry itself. That is the whole chain: tamper with any field and
    the hash no longer matches; reorder or drop an entry and the
    prev_hash link breaks.
  * A checkpoint (e5.receipt_checkpoint.v3) binds the log: an RFC 9162
    Merkle root over the entry_hashes, the log size, and the head hash.
    A checkpoint may be signed; signing is Ed25519 (via the
    `cryptography` package) and the signing key NEVER travels with the
    log — the key path is passed at signing time, on the operator's
    own box. If no signer is given, the checkpoint is unsigned and
    says so plainly (signature null, sig_alg null). An unsigned
    checkpoint proves order only, not authorship — the same honesty
    the R4 verify file states ("checkpoint MISSING — no signed
    checkpoint", verified false).

Signing key custody (open decision, named in the AAR): do NOT copy
the operator's Terminal identity private key to a GPU box. The clean
design is to emit chained receipts on the GPU box and sign the
checkpoint locally afterwards, with the key never leaving this box.
This module supports that flow: `emit` on the box, `checkpoint
--sign-key` here.

The dev HMAC signer exists for local tests ONLY. It is marked
dev_only, it cannot be used from the CLI, and any receipt it signs
says so. Never use it for a filed receipt.
"""
import argparse
import hashlib
import hmac as hmac_mod
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = 'e5.decision_receipt.v3'
CHECKPOINT_SCHEMA = 'e5.receipt_checkpoint.v3'
GENESIS = 'GENESIS'

CANONICAL_FIELDS = (
    'schema', 'seq', 'ts', 'ts_seconds', 'did', 'scope', 'action',
    'action_class', 'path', 'http_status', 'approved', 'decider',
    'rationale', 'cost', 'prev_hash', 'parent_provenance', 'door_call',
)


def canonical_string(entry):
    """Newline-joined, field-labelled rendering of the entry (no hash/signature)."""
    lines = [SCHEMA]
    for field in CANONICAL_FIELDS:
        value = entry.get(field)
        lines.append(f'{field}: {"" if value is None else value}')
    return '\n'.join(lines)


def entry_hash(entry):
    return hashlib.sha256(canonical_string(entry).encode('utf-8')).hexdigest()


def load_log(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append_receipt(log_path, *, did, scope, action, action_class='read',
                   path=None, http_status=None, approved=None, decider=None,
                   rationale=None, cost=None, parent_provenance=None,
                   door_call=None, ts_seconds=None):
    """Append one receipt to the log. Returns the entry."""
    log_path = Path(log_path)
    entries = load_log(log_path)
    seq = len(entries)
    prev_hash = GENESIS if seq == 0 else entries[-1]['entry_hash']
    ts_seconds = ts_seconds if ts_seconds is not None else int(time.time())
    ts = datetime.fromtimestamp(ts_seconds, tz=timezone.utc).isoformat().replace('+00:00', 'Z')
    entry = {
        'schema': SCHEMA, 'seq': seq, 'ts': ts, 'ts_seconds': ts_seconds,
        'did': did, 'scope': scope, 'action': action,
        'action_class': action_class, 'path': path,
        'http_status': http_status, 'approved': approved,
        'decider': decider, 'rationale': rationale, 'cost': cost,
        'prev_hash': prev_hash, 'parent_provenance': parent_provenance,
        'door_call': door_call,
    }
    entry['canonical'] = canonical_string(entry)
    entry['entry_hash'] = entry_hash(entry)
    entry['sig_alg'] = None
    entry['signing_key'] = None
    entry['signature'] = None
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open('a') as f:
        f.write(json.dumps(entry) + '\n')
    return entry


def verify_log(path):
    """Replay the chain. Returns a report dict; verified is False on any break."""
    entries = load_log(path)
    report = {'log': str(path), 'entries': len(entries), 'verified': True,
              'chained': 0, 'signed': 0, 'first_bad_seq': None, 'issues': []}
    prev = GENESIS
    for entry in entries:
        seq = entry.get('seq')
        if seq != report['chained']:
            report['issues'].append(f'seq {seq} out of order (expected {report["chained"]})')
            report['verified'] = False
            report['first_bad_seq'] = seq
            break
        if entry.get('prev_hash') != prev:
            report['issues'].append(f'seq {seq}: prev_hash does not match entry {seq - 1} hash')
            report['verified'] = False
            report['first_bad_seq'] = seq
            break
        if entry.get('entry_hash') != entry_hash(entry):
            report['issues'].append(f'seq {seq}: entry_hash does not recompute from canonical')
            report['verified'] = False
            report['first_bad_seq'] = seq
            break
        if entry.get('canonical') != canonical_string(entry):
            report['issues'].append(f'seq {seq}: canonical string does not recompute')
            report['verified'] = False
            report['first_bad_seq'] = seq
            break
        if entry.get('signature'):
            report['signed'] += 1
        prev = entry['entry_hash']
        report['chained'] += 1
    if report['chained'] != len(entries):
        report['verified'] = False
    report['head_hash'] = entries[-1]['entry_hash'] if entries else None
    return report


# --- RFC 9162 Merkle root over the entry hashes ---

def _leaf(h):
    return hashlib.sha256(b'\x00' + bytes.fromhex(h)).digest()


def _node(left, right):
    return hashlib.sha256(b'\x01' + left + right).digest()


def merkle_root(entry_hashes):
    """RFC 9162 root: leaf = H(0x00 || hash), node = H(0x01 || L || R), odd promoted."""
    if not entry_hashes:
        return hashlib.sha256(b'').hexdigest()
    level = [_leaf(h) for h in entry_hashes]
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level) - 1, 2):
            nxt.append(_node(level[i], level[i + 1]))
        if len(level) % 2:
            nxt.append(level[-1])
        level = nxt
    return level[0].hex()


def checkpoint_payload(log_path):
    entries = load_log(log_path)
    return {
        'schema': CHECKPOINT_SCHEMA,
        'log_size': len(entries),
        'merkle_root': merkle_root([e['entry_hash'] for e in entries]),
        'head_receipt_hash': entries[-1]['entry_hash'] if entries else None,
        'created_at': datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z'),
    }


# --- Signers ---

class DevHmacSigner:
    """Local tests ONLY. Never for a filed receipt. Marked dev_only."""
    sig_alg = 'HMAC-SHA256-DEV'
    dev_only = True

    def __init__(self, key=b'dev-only-receipt-key'):
        self.key = key

    def sign(self, payload_bytes):
        return hmac_mod.new(self.key, payload_bytes, hashlib.sha256).hexdigest()


class Ed25519Signer:
    """Production signer. Loads a PEM private key; the key never leaves the box."""
    sig_alg = 'Ed25519'
    dev_only = False

    def __init__(self, key_path):
        from cryptography.hazmat.primitives import serialization
        self.key_path = str(key_path)
        self.key = serialization.load_pem_private_key(
            Path(key_path).read_bytes(), password=None)

    def sign(self, payload_bytes):
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        if not isinstance(self.key, Ed25519PrivateKey):
            raise ValueError('signing key is not Ed25519')
        return self.key.sign(payload_bytes).hex()


def write_checkpoint(log_path, out_path, signer=None, allow_dev=False):
    """Write a checkpoint for the log. Unsigned unless a signer is given."""
    payload = checkpoint_payload(log_path)
    if signer is not None:
        if getattr(signer, 'dev_only', False) and not allow_dev:
            raise ValueError('dev signer refused for a filed checkpoint')
        payload_bytes = json.dumps(payload, sort_keys=True, separators=(',', ':')).encode('utf-8')
        payload['sig_alg'] = signer.sig_alg
        payload['signing_key'] = getattr(signer, 'key_path', 'dev-hmac')
        payload['signature'] = signer.sign(payload_bytes)
    else:
        payload['sig_alg'] = None
        payload['signing_key'] = None
        payload['signature'] = None
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + '\n')
    return payload


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('emit')
    e.add_argument('--log', required=True, type=Path)
    e.add_argument('--did', required=True)
    e.add_argument('--scope', required=True)
    e.add_argument('--action', required=True)
    e.add_argument('--action-class', default='read')
    e.add_argument('--path')
    e.add_argument('--http-status', type=int)
    e.add_argument('--approved', type=lambda s: s.lower() == 'true')
    e.add_argument('--decider')
    e.add_argument('--rationale')
    e.add_argument('--cost')
    e.add_argument('--parent-provenance')
    e.add_argument('--door-call')
    v = sub.add_parser('verify')
    v.add_argument('--log', required=True, type=Path)
    c = sub.add_parser('checkpoint')
    c.add_argument('--log', required=True, type=Path)
    c.add_argument('--out', required=True, type=Path)
    c.add_argument('--sign-key', type=Path,
                   help='PEM Ed25519 private key. The key never leaves this box; '
                        'the checkpoint records only the key path, never the key.')
    args = p.parse_args()
    if args.cmd == 'emit':
        entry = append_receipt(
            args.log, did=args.did, scope=args.scope, action=args.action,
            action_class=args.action_class, path=args.path,
            http_status=args.http_status, approved=args.approved,
            decider=args.decider, rationale=args.rationale, cost=args.cost,
            parent_provenance=args.parent_provenance, door_call=args.door_call)
        print(json.dumps({'seq': entry['seq'], 'entry_hash': entry['entry_hash']}))
    elif args.cmd == 'verify':
        report = verify_log(args.log)
        print(json.dumps(report, indent=2))
        return 0 if report['verified'] else 1
    elif args.cmd == 'checkpoint':
        signer = Ed25519Signer(args.sign_key) if args.sign_key else None
        payload = write_checkpoint(args.log, args.out, signer=signer)
        print(json.dumps(payload, indent=2))
        if signer is None:
            print('NOTE: checkpoint is UNSIGNED — it proves order only, not authorship. '
                  'Sign it locally afterwards with --sign-key.', file=sys.stderr)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
