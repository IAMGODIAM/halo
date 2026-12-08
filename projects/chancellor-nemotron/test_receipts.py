"""Tests for the R4 v3 receipt chain (receipts.py). CPU only, no GPU, no network.

Run: python -m pytest test_receipts.py -q   (or: python test_receipts.py)
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from receipts import (append_receipt, verify_log, write_checkpoint,
                      checkpoint_payload, DevHmacSigner, GENESIS)


def test_chain_appends_and_verifies(tmp_path):
    log = tmp_path / 'receipts.jsonl'
    e0 = append_receipt(log, did='did:e5key:shalom', scope='halo.entry.ft-nemotron',
                        action='eval.paired', rationale='seed 617, base, eval, 9/15')
    e1 = append_receipt(log, did='did:e5key:shalom', scope='halo.entry.ft-nemotron',
                        action='eval.paired', rationale='seed 617, adapter, eval, 12/15')
    assert e0['seq'] == 0 and e0['prev_hash'] == GENESIS
    assert e1['seq'] == 1 and e1['prev_hash'] == e0['entry_hash']
    assert e0['entry_hash'] != e1['entry_hash']
    report = verify_log(log)
    assert report['verified'] is True
    assert report['chained'] == 2 and report['entries'] == 2
    assert report['head_hash'] == e1['entry_hash']
    assert report['signed'] == 0


def test_tamper_breaks_the_chain(tmp_path):
    log = tmp_path / 'receipts.jsonl'
    append_receipt(log, did='did:e5key:shalom', scope='halo.entry.ft-nemotron',
                   action='eval.paired', rationale='seed 617, base, eval, 9/15')
    append_receipt(log, did='did:e5key:shalom', scope='halo.entry.ft-nemotron',
                   action='eval.paired', rationale='seed 617, adapter, eval, 12/15')
    # Tamper with the second entry's rationale, leaving the hash stale.
    lines = log.read_text().splitlines()
    row = json.loads(lines[1])
    row['rationale'] = 'seed 617, adapter, eval, 15/15'
    lines[1] = json.dumps(row)
    log.write_text('\n'.join(lines) + '\n')
    report = verify_log(log)
    assert report['verified'] is False
    assert report['first_bad_seq'] == 1
    assert report['chained'] == 1


def test_dropped_entry_breaks_the_link(tmp_path):
    log = tmp_path / 'receipts.jsonl'
    for i in range(3):
        append_receipt(log, did='did:e5key:shalom', scope='halo.entry.ft-nemotron',
                       action='eval.paired', rationale=f'seed {617 + i}')
    lines = log.read_text().splitlines()
    log.write_text('\n'.join([lines[0], lines[2]]) + '\n')
    report = verify_log(log)
    assert report['verified'] is False


def test_checkpoint_root_and_unsigned_note(tmp_path):
    log = tmp_path / 'receipts.jsonl'
    append_receipt(log, did='did:e5key:shalom', scope='halo.entry.ft-nemotron',
                   action='eval.paired', rationale='seed 617')
    payload = write_checkpoint(log, tmp_path / 'checkpoint.json')
    assert payload['schema'] == 'e5.receipt_checkpoint.v3'
    assert payload['log_size'] == 1
    assert payload['signature'] is None and payload['sig_alg'] is None
    assert payload['merkle_root'] == checkpoint_payload(log)['merkle_root']
    # The checkpoint root changes when the log grows.
    append_receipt(log, did='did:e5key:shalom', scope='halo.entry.ft-nemotron',
                   action='eval.paired', rationale='seed 618')
    payload2 = write_checkpoint(log, tmp_path / 'checkpoint2.json')
    assert payload2['merkle_root'] != payload['merkle_root']
    assert payload2['log_size'] == 2


def test_dev_signer_refused_for_filed_checkpoint(tmp_path):
    log = tmp_path / 'receipts.jsonl'
    append_receipt(log, did='did:e5key:shalom', scope='halo.entry.ft-nemotron',
                   action='eval.paired', rationale='seed 617')
    try:
        write_checkpoint(log, tmp_path / 'checkpoint.json', signer=DevHmacSigner())
    except ValueError as e:
        assert 'dev signer refused' in str(e)
    else:
        raise AssertionError('dev signer was not refused')
    # With explicit allow_dev (test-only path), it signs and is marked.
    payload = write_checkpoint(log, tmp_path / 'checkpoint.json',
                               signer=DevHmacSigner(), allow_dev=True)
    assert payload['sig_alg'] == 'HMAC-SHA256-DEV'
    assert payload['signature'] is not None


def test_ed25519_signer_when_available(tmp_path):
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from cryptography.hazmat.primitives import serialization
    except ImportError:
        print('SKIP: cryptography not installed — Ed25519 signing untested on this box')
        return
    from receipts import Ed25519Signer
    key = Ed25519PrivateKey.generate()
    key_path = tmp_path / 'test-key.pem'
    key_path.write_bytes(key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption()))
    log = tmp_path / 'receipts.jsonl'
    append_receipt(log, did='did:e5key:shalom', scope='halo.entry.ft-nemotron',
                   action='eval.paired', rationale='seed 617')
    payload = write_checkpoint(log, tmp_path / 'checkpoint.json',
                               signer=Ed25519Signer(key_path))
    assert payload['sig_alg'] == 'Ed25519'
    assert payload['signature'] is not None
    # The signature verifies against the payload it was made over.
    signed = {k: v for k, v in payload.items() if k not in ('sig_alg', 'signing_key', 'signature')}
    key.public_key().verify(
        bytes.fromhex(payload['signature']),
        json.dumps(signed, sort_keys=True, separators=(',', ':')).encode('utf-8'))


if __name__ == '__main__':
    # Minimal runner (no pytest dependency on the GPU box).
    import traceback
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    with tempfile.TemporaryDirectory() as d:
        for test in tests:
            tmp_path = Path(d) / test.__name__
            tmp_path.mkdir(parents=True, exist_ok=True)
            try:
                test(tmp_path)
                print(f'PASS {test.__name__}')
            except Exception:
                print(f'FAIL {test.__name__}')
                traceback.print_exc()
                sys.exit(1)
    print(f'{len(tests)} receipt tests passed')
