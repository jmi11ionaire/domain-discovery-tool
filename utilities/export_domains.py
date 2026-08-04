#!/usr/bin/env python3
"""
Export approved domains to publisher list
"""

import sqlite3
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / 'domain_discovery.db'
EXISTING_DOMAINS_PATH = PROJECT_ROOT / 'docs' / 'existing_domains.txt'

# Get approved domains
conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()
cursor.execute('SELECT domain FROM domains_analyzed WHERE current_status = "approved" ORDER BY domain')
approved = [row[0] for row in cursor.fetchall()]
conn.close()

print(f"📋 EXPORTING {len(approved)} APPROVED DOMAINS")
print("=" * 40)

# Update existing_domains.txt
try:
    with EXISTING_DOMAINS_PATH.open('r') as f:
        existing = set(line.strip() for line in f if line.strip())
except FileNotFoundError:
    existing = set()

new_domains = [d for d in approved if d not in existing]

if new_domains:
    print(f"✅ Adding {len(new_domains)} new domains:")
    for domain in new_domains:
        print(f"   {domain}")
    
    with EXISTING_DOMAINS_PATH.open('a') as f:
        for domain in new_domains:
            f.write(f"{domain}\n")
    
    print(f"\n📝 Updated {EXISTING_DOMAINS_PATH}")
else:
    print("ℹ️  All approved domains already in existing_domains.txt")

print(f"\n🎯 TOTAL PUBLISHER DOMAINS: {len(existing) + len(new_domains)}")
