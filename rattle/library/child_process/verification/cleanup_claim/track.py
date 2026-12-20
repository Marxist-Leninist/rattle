#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Transactional metadata coordinator. Never backs up, restores or removes target content."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import sys
import time

# Resolve a launcher symlink to the private installation, independent of cwd.
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy as P

DB = "/var/lib/sg-rattle-reclaim/tracker.db"
KEEP = 256
VERBS = ("status", "claim", "backup", "verify", "plan", "apply", "complete",
         "fail", "repair", "release", "renew")
STATES = ("free", "claimed", "backed_up", "restored", "planned", "applying", "needs_repair")
SCHEMA = (
    "CREATE TABLE IF NOT EXISTS agents (id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL)",
    """CREATE TABLE IF NOT EXISTS targets (
        target INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL, pin TEXT NOT NULL,
        owner INTEGER NOT NULL, generation TEXT NOT NULL,
        phase INTEGER NOT NULL CHECK(phase BETWEEN 0 AND 6), expires INTEGER NOT NULL,
        digest TEXT NOT NULL, restored_digest TEXT NOT NULL, size TEXT NOT NULL,
        restored_size TEXT NOT NULL, backup_ref TEXT NOT NULL, verify_ref TEXT NOT NULL,
        plan TEXT NOT NULL, plan_ref TEXT NOT NULL)""",
    "CREATE INDEX IF NOT EXISTS occupied ON targets(phase,path) WHERE phase != 0",
    """CREATE TABLE IF NOT EXISTS events (
         id INTEGER PRIMARY KEY, at INTEGER NOT NULL, target INTEGER NOT NULL, agent INTEGER NOT NULL,
         verb TEXT NOT NULL, phase INTEGER NOT NULL, generation TEXT NOT NULL,
         bytes TEXT NOT NULL, receipt TEXT NOT NULL, digest TEXT NOT NULL, plan TEXT NOT NULL)""",
)
EMPTY = dict(digest="", restored_digest="", size="0", restored_size="0",
             backup_ref="", verify_ref="", plan="", plan_ref="")
GUIDE = ("Use status PATH first. Supply --agent NAME --generation N --phase N for every change. "
         "claim -> backup -> verify -> plan -> apply -> complete. "
         "In-flight claims stay pinned. fail -> repair restarts from claimed. "
         "This records metadata only. It grants no deletion permission.")


class Refusal(ValueError):
    pass


def number(text):
    if not re.fullmatch(r"(0|[1-9][0-9]{0,19})", text) or int(text) > P.MAX:
        raise argparse.ArgumentTypeError("expected canonical unsigned 64-bit integer")
    return int(text)


def parse(argv):
    cli = argparse.ArgumentParser(description=__doc__, epilog=GUIDE)
    cli.add_argument("--db", default=DB, help="SQLite coordinator path for an isolated deployment")
    subs = cli.add_subparsers(dest="verb")
    guard = subs.add_parser("guard-status", help="read recent receipt metadata (directory scan) or one guard receipt by ID")
    guard.add_argument("--receipt", help="read one lowercase 32-hex guard receipt ID without a directory scan")
    for verb in VERBS:
        sub = subs.add_parser(verb)
        if verb == "status":
            sub.add_argument("path", nargs="?")
            continue
        sub.add_argument("path")
        sub.add_argument("--agent", required=True)
        sub.add_argument("--generation", type=number, required=True)
        sub.add_argument("--phase", type=number, required=True)
        if verb in ("claim","renew","repair"):
            sub.add_argument("--ttl", type=number, default=900)
        if verb in ("backup","verify","plan","apply"):
            sub.add_argument("--digest", required=True)
            sub.add_argument("--bytes", type=number, required=True)
        if verb in ("plan","apply"):
            sub.add_argument("--plan", required=True)
        required = verb in ("backup","verify","plan")
        sub.add_argument("--receipt", required=required, default="")
    args = cli.parse_args(argv)
    if not args.verb:
        args.verb, args.path = "status", None
    if args.verb not in ("status","guard-status"):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:@+-]{0,79}", args.agent):
            raise Refusal("invalid agent label")
        if args.receipt and not re.fullmatch(r"[A-Za-z0-9./_:@+=-]{1,192}", args.receipt):
            raise Refusal("receipt must be a compact, nonsecret reference")
        if args.verb in ("backup","verify","plan") and not args.receipt:
            raise Refusal("receipt reference required")
        if hasattr(args,"ttl") and not 1 <= args.ttl <= 86400:
            raise Refusal("lease must be 1 through 86400 seconds")
        if hasattr(args,"digest") and (not P.valid_digest(args.digest) or not args.bytes):
            raise Refusal("positive byte count and canonical SHA-256 digest required")
        if hasattr(args,"plan") and not P.valid_digest(args.plan):
            raise Refusal("canonical plan SHA-256 digest required")
    return args


def inspect(path):
    """Walk absolute path components with O_NOFOLLOW. Never open file contents."""
    if (not path.startswith("/") or path.startswith("//") or path == "/" or
            os.path.normpath(path) != path or len(os.fsencode(path)) > 4096 or
            any(ord(c) < 32 or ord(c) == 127 for c in path)):
        raise Refusal("use an absolute canonical path below /")
    flags = os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC
    fd = os.open("/", flags | os.O_DIRECTORY)
    try:
        parents = []
        parts = path[1:].split("/")
        for i, part in enumerate(parts):
            old = os.fstat(fd)
            parents.append(f"{old.st_dev}:{old.st_ino}")
            try:
                new = os.open(part, flags, dir_fd=fd)
            except FileNotFoundError:
                return "", parents
            os.close(fd)
            fd = new
            found = os.fstat(fd)
            if stat.S_ISLNK(found.st_mode):
                raise Refusal("symlinks are not valid targets or ancestors")
            if not stat.S_ISDIR(found.st_mode) and (i+1 < len(parts) or not stat.S_ISREG(found.st_mode)):
                raise Refusal("target must be a regular file or directory")
        return f"{found.st_dev}:{found.st_ino}", parents
    finally:
        os.close(fd)


def public(row, now):
    row = dict(row)
    for f in ("generation","size","restored_size"):
        row[f] = int(row[f])
    row.update(state=STATES[row["phase"]], expired=bool(row["phase"] and row["expires"]<=now),
               takeover_allowed=bool(1<=row["phase"]<=4 and row["expires"]<=now))
    return row


def lookup(db, path):
    r = db.execute("""SELECT t.*, coalesce(a.name,'') AS agent FROM targets t
                      LEFT JOIN agents a ON a.id=t.owner WHERE t.path=?""", (path,)).fetchone()
    return dict(r) if r else dict(EMPTY, path=path, pin="", target=0, owner=0,
                                  phase=0, generation="0", expires=0, agent="")


def conflict(db, path, pin, parents, now):
    for r in db.execute("""SELECT t.path, t.pin, t.phase, t.generation, t.expires, a.name AS agent
                          FROM targets t LEFT JOIN agents a ON t.owner=a.id
                          WHERE t.path != ? AND t.phase != 0 AND
                            (t.phase IN (5,6) OR t.expires > ?)""", (path, now)):
        other = r["path"]
        if (path.startswith(other+"/") or other.startswith(path+"/") or
                (pin and pin == r["pin"]) or r["pin"] in parents):
            return dict(r)
        # Check the reverse alias relationship too, including mounted aliases.
        if pin:
            try:
                _, ancestors = inspect(other)
            except (OSError, Refusal):
                raise Refusal("overlap unresolved for an active path")
            if pin in ancestors:
                return dict(r)
    return None


def status(db, path, now, *, compact=False):
    if path:
        pin, parents = inspect(path)
        item = public(lookup(db,path),now)
        item.update(current_pin=pin, exists=bool(pin),
                    pin_matches=bool(pin and pin==item["pin"]),
                    overlap=conflict(db,path,pin,parents,now))
        return dict(guide=GUIDE, row=item)
    if compact:
        # Mixed descending/ascending sort otherwise builds a temporary B-tree.
        # Each range can stream from the existing occupied(phase,path) index.
        active = []
        for phase in range(len(STATES)-1, 0, -1):
            rows = db.execute("""SELECT t.target,t.path,t.phase,t.generation,t.expires,
                                        t.size,t.restored_size,a.name AS agent
                                 FROM targets t LEFT JOIN agents a ON t.owner=a.id
                                 WHERE t.phase != 0 AND t.phase = ?
                                 ORDER BY t.path LIMIT ?""", (phase,24-len(active)))
            active.extend(public(r,now) for r in rows)
            if len(active)==24:
                break
        recent = db.execute("""SELECT e.at,e.target,e.verb,a.name AS actor,e.generation,e.bytes
                               FROM events e JOIN agents a ON e.agent=a.id
                               JOIN targets t ON e.target=t.target ORDER BY e.id DESC LIMIT 12""")
    else:
        rows = db.execute("""SELECT t.*,a.name AS agent FROM targets t LEFT JOIN agents a ON t.owner=a.id
                           WHERE t.phase != 0 ORDER BY t.phase DESC, t.path LIMIT 100""")
        active = [public(r,now) for r in rows]
        recent = db.execute("""SELECT e.*,a.name AS actor,t.path FROM events e
                               JOIN agents a ON e.agent=a.id JOIN targets t ON e.target=t.target
                               ORDER BY e.id DESC LIMIT 20""")
    history = [dict(r, bytes=int(r["bytes"]), generation=int(r["generation"])) for r in recent]
    return dict(guide=GUIDE, states=dict(enumerate(STATES)), active=active,
                active_count=db.execute("SELECT count(*) FROM targets WHERE phase != 0").fetchone()[0],
                recent=history, history_limit=KEEP)


def change(db, arg, now):
    path, op = arg.path, VERBS.index(arg.verb)
    pin, parents = inspect(path)
    row = lookup(db,path)
    if (row["phase"], int(row["generation"])) != (arg.phase, arg.generation):
        raise Refusal("stale phase or generation, run status PATH")
    if not pin and op not in (P.COMPLETE,P.RELEASE,P.FAIL):
        raise Refusal("missing target")
    if row["phase"] and pin and pin != row["pin"] and op not in (P.FAIL,P.RELEASE):
        raise Refusal("target identity changed")
    if op not in (P.COMPLETE,P.FAIL,P.RELEASE):
        other = conflict(db,path,pin,parents,now)
        if other:
            raise Refusal("overlapping reservation on " + other["path"])
    db.execute("INSERT OR IGNORE INTO agents(name) VALUES (?)",(arg.agent,))
    actor = db.execute("SELECT id FROM agents WHERE name=?",(arg.agent,)).fetchone()[0]
    if not row["target"]:
        if op != P.CLAIM:
            raise Refusal("target has no reservation")
        row["target"] = db.execute("""INSERT INTO targets VALUES
            (NULL,?,?,0,'0',0,0,'','','0','0','','','','')""",(path,pin)).lastrowid
    new_expires = now + getattr(arg,"ttl",0)
    if op == P.BACKUP:
        row.update(digest=arg.digest, size=str(arg.bytes), backup_ref=arg.receipt)
    if op == P.VERIFY:
        if row["backup_ref"] == arg.receipt:
            raise Refusal("restore needs its own receipt")
        row.update(restored_digest=arg.digest, restored_size=str(arg.bytes), verify_ref=arg.receipt)
    if op in (P.PLAN,P.APPLY):
        if ((arg.digest,arg.bytes) != (row["digest"],int(row["size"])) or not row["backup_ref"]
                or not row["verify_ref"] or row["backup_ref"] == row["verify_ref"]):
            raise Refusal("evidence does not match the stored backup and restore")
        if op == P.PLAN:
            row.update(plan=arg.plan,plan_ref=arg.receipt)
        elif arg.plan != row["plan"] or not row["plan_ref"]:
            raise Refusal("plan does not match the stored plan")
    phase = P.decide(row["target"], row["target"], row["owner"], actor,
                     int(row["generation"]), arg.generation, row["phase"], arg.phase, op,
                     now, row["expires"], new_expires, row["digest"], row["restored_digest"],
                     int(row["size"]), int(row["restored_size"]))
    if phase == P.REJECT:
        raise Refusal("policy rejected the action, check the owner, phase, lease and evidence")
    evidence = ("0","","") if op in (P.CLAIM,P.REPAIR) else (row["size"], row["digest"], row["plan"])
    if op in (P.CLAIM,P.REPAIR):
        row.update(EMPTY, pin=pin, owner=actor, expires=new_expires)
    elif op == P.RENEW:
        row["expires"]=new_expires
    elif phase == P.FREE:
        row.update(EMPTY, owner=0, expires=0)
    if op not in (P.COMPLETE,P.FAIL,P.RELEASE) and inspect(path)[0] != pin:
        raise Refusal("target changed while comparing state")
    row.update(phase=phase, generation=str(arg.generation+1), old=str(arg.generation), prior=arg.phase)
    result = db.execute("""UPDATE targets SET pin=:pin,owner=:owner,generation=:generation,
                         phase=:phase,expires=:expires,digest=:digest,restored_digest=:restored_digest,
                         size=:size,restored_size=:restored_size,backup_ref=:backup_ref,
                         verify_ref=:verify_ref,plan=:plan,plan_ref=:plan_ref
                         WHERE path=:path AND target=:target AND generation=:old AND phase=:prior""",row)
    if result.rowcount != 1:
        raise Refusal("compare-and-swap failed")
    event = db.execute("""INSERT INTO events VALUES (NULL,?,?,?,?,?,?,?,?,?,?)""",
                       (now,row["target"],actor,arg.verb,phase,row["generation"],evidence[0],
                        arg.receipt,evidence[1],evidence[2])).lastrowid
    db.execute("DELETE FROM events WHERE id<=?",(event-KEEP,))
    return dict(action=arg.verb,row=public(lookup(db,path),now))


def run(arg, clock=time.time, *, compact=False):
    if arg.verb == "guard-status":
        import guard_status
        try:
            return guard_status.sample(receipt_id=getattr(arg, "receipt", None))
        except ValueError as e:
            raise Refusal(str(e)) from e
    path=Path(arg.db)
    write = arg.verb != "status"
    if not path.is_absolute() or path.is_symlink():
        raise Refusal("database must be an absolute path without a symlink")
    if write:
        path.parent.mkdir(parents=True,mode=0o700,exist_ok=True)
    absent = not write and not path.exists()
    name = ":memory:" if absent else path.as_uri()+("?mode=rwc" if write else "?mode=ro")
    with contextlib.closing(sqlite3.connect(name,uri=True,isolation_level=None,timeout=8)) as db:
        db.row_factory=sqlite3.Row
        if write:
            db.execute("PRAGMA synchronous=FULL")
        db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        if write or absent:
            for statement in SCHEMA:
                db.execute(statement)
        now=int(clock())
        result=change(db,arg,now) if write else status(db,arg.path,now,compact=compact)
        db.commit()
        return dict(ok=True, server_time=now, **result)


def main():
    os.umask(0o077)
    try:
        print(json.dumps(run(parse(sys.argv[1:])),separators=(",",":")))
    except (Refusal,sqlite3.Error,OSError) as e:
        print(json.dumps(dict(ok=False,error=str(e))))
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
