#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Read a bounded sample of cleanup guard receipt metadata. No payload or path is returned."""
import heapq
import json
import os
import re
import stat

ROOT = "/var/lib/sg-cleanup/receipts"
LIMIT = 128 * 1024
RECENT = 8
STATES = {"staging", "removing", "applied", "restored", "interrupted_or_blocked"}


def sample(directory=ROOT, *, receipt_id=None):
    if receipt_id is not None and (type(receipt_id) is not str or
                                   not re.fullmatch(r"[0-9a-f]{32}", receipt_id)):
        raise ValueError("expected a lowercase 32-hex guard receipt ID")

    def entries(fd):
        with os.scandir(fd) as scan:
            for entry in scan:
                if not re.fullmatch(r"[0-9a-f]{32}\.json", entry.name):
                    continue
                try:
                    info = entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                if stat.S_ISREG(info.st_mode):
                    yield info.st_mtime_ns, entry.name, info.st_ino, info.st_size

    result = []
    root = os.open(directory, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
    try:
        if receipt_id is None:
            selected = heapq.nlargest(RECENT, entries(root))
        else:
            # A known ID needs one directory-relative stat, never a directory walk.
            name = receipt_id + ".json"
            try:
                info = os.stat(name, dir_fd=root, follow_symlinks=False)
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError("not a regular file")
            except (OSError, ValueError):
                return dict(ok=False, receipt_id=receipt_id, reason="unavailable_or_not_regular")
            selected = [(info.st_mtime_ns, name, info.st_ino, info.st_size)]
        for mtime, name, ino, size in selected:
            item = dict(receipt_id=name[:-5], modified=mtime//10**9, receipt_bytes=size)
            result.append(item)
            if size > LIMIT:
                item["state"] = "skipped_large"
                continue
            try:
                fd = os.open(name,os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,dir_fd=root)
                with os.fdopen(fd,"rb") as f:
                    for pass_number in range(2):
                        info = os.fstat(f.fileno())
                        if (not stat.S_ISREG(info.st_mode) or
                                (info.st_ino,info.st_size,info.st_mtime_ns) != (ino,size,mtime)):
                            raise ValueError("changed")
                        if pass_number == 0:
                            data=f.read(size+1)
                    if len(data) != size:
                        raise ValueError("changed")
                receipt=json.loads(data)
                if (type(receipt) is not dict or receipt.get("receipt_id") != name[:-5] or
                        receipt.get("state") not in STATES):
                    raise ValueError("unrecognized")
                item["state"]=receipt["state"]
            except (OSError,ValueError,TypeError,RecursionError):
                item["state"]="unreadable_or_changed"
    finally:
        os.close(root)
    if receipt_id is not None:
        return dict(ok=True, requested=result[0], max_bytes_per_receipt=LIMIT)
    return dict(ok=True, recent=result, max_bytes_per_receipt=LIMIT, max_receipts=RECENT)


if __name__=="__main__":
    print(json.dumps(sample()))
