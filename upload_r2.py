#!/usr/bin/env python3
"""Upload the panel images to a Cloudflare R2 bucket.

    export R2_ACCOUNT_ID=...  R2_ACCESS_KEY_ID=...  R2_SECRET_ACCESS_KEY=...
    python3 upload_r2.py <bucket>

Sends out/extract_panels/crops/<book>/<page>.jpg to <bucket>/<book>/<page>.jpg
(or to <bucket>/<folder>/<book>/<page>.jpg with --prefix <folder>).
Images that are already in the bucket are skipped, so it can be rerun after an interruption.
Needs boto3:  python3 -m pip install --user boto3
"""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
from botocore.config import Config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bucket")
    ap.add_argument("--src", default="out/extract_panels/crops", help="folder with <book>/<page>.jpg")
    ap.add_argument("--prefix", default="", help="folder in the bucket; default: none")
    ap.add_argument("--threads", type=int, default=32)
    args = ap.parse_args()

    s3 = boto3.client(
        "s3",
        endpoint_url=f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
        # R2 has rejected the checksums newer boto3 versions add by default
        config=Config(max_pool_connections=args.threads, retries={"max_attempts": 5},
                      request_checksum_calculation="when_required", response_checksum_validation="when_required"),
    )

    src = Path(args.src)
    present = set()
    prefix = args.prefix.strip("/") + "/" if args.prefix.strip("/") else ""  # "" puts the books at the top of the bucket
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=args.bucket, Prefix=prefix):
        present.update(obj["Key"] for obj in page.get("Contents", []))
    todo = []
    for path in sorted(src.rglob("*.jpg")):
        key = prefix + path.relative_to(src).as_posix()
        if key not in present:
            todo.append((path, key))
    print(f"{len(present)} already in the bucket, {len(todo)} to upload", flush=True)

    def upload(job):
        path, key = job
        s3.upload_file(str(path), args.bucket, key, ExtraArgs={"ContentType": "image/jpeg"})

    pool = ThreadPoolExecutor(args.threads)
    try:
        for done, _ in enumerate(pool.map(upload, todo), 1):
            if done % 1000 == 0 or done == len(todo):
                print(f"{done}/{len(todo)}", flush=True)
    finally:
        pool.shutdown(cancel_futures=True)  # after an error, stop instead of trying every remaining image


if __name__ == "__main__":
    main()
