"""Step 1e: browse the public SEA-AD S3 bucket folder by folder (names + sizes only)."""
import sys
import time
import xml.etree.ElementTree as ET

import requests

BUCKET = "https://sea-ad-single-cell-profiling.s3.us-west-2.amazonaws.com"
NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}


def get(params, tries=5):
    for i in range(tries):
        try:
            return ET.fromstring(requests.get(BUCKET, params=params, timeout=60).content)
        except requests.RequestException as e:
            print(f"   (retry {i+1}: {type(e).__name__})")
            time.sleep(3)
    raise RuntimeError("S3 request kept failing")


def browse(prefix):
    """Return (sub-folders, files) directly inside prefix."""
    folders, files, token = [], [], None
    while True:
        p = {"list-type": "2", "delimiter": "/", "prefix": prefix, "max-keys": "1000"}
        if token:
            p["continuation-token"] = token
        root = get(p)
        folders += [c.find("s:Prefix", NS).text for c in root.findall("s:CommonPrefixes", NS)]
        files += [(c.find("s:Key", NS).text, int(c.find("s:Size", NS).text)) for c in root.findall("s:Contents", NS)]
        nxt = root.find("s:NextContinuationToken", NS)
        if nxt is None:
            return folders, files
        token = nxt.text


for prefix in sys.argv[1:] or [""]:
    folders, files = browse(prefix)
    print(f"\n=== '{prefix or '/'}' : {len(folders)} folders, {len(files)} files ===")
    for f in folders[:60]:
        print("  [folder]", f)
    if len(folders) > 60:
        print(f"  ... {len(folders)-60} more folders")
    for k, s in files[:80]:
        print(f"  {k:95s} {s/1e9:8.3f} GB")
    if len(files) > 80:
        print(f"  ... {len(files)-80} more files")
