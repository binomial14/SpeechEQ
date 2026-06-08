#!/usr/bin/env python3
"""
Diagnostic script to check which OPENAI_API_KEY is being used.
Shows whether it's from system environment or .env file.
"""

import os
from pathlib import Path

print("=" * 70)
print("OPENAI_API_KEY Source Check")
print("=" * 70)

# Check system environment variable
system_key = os.environ.get("OPENAI_API_KEY")
if system_key:
    print(f"\n[OK] System environment variable found")
    print(f"  First 10 chars: {system_key[:10]}...")
    print(f"  Last 4 chars: ...{system_key[-4:]}")
    print(f"  Length: {len(system_key)}")
else:
    print("\n[X] No system environment variable found")

# Check .env file
env_file = Path(".env")
if env_file.exists():
    print(f"\n[OK] .env file exists: {env_file.absolute()}")
    try:
        with env_file.open("r") as f:
            for line in f:
                line = line.strip()
                if line.startswith("OPENAI_API_KEY=") and not line.startswith("#"):
                    # Extract the key value
                    key_value = line.split("=", 1)[1].strip()
                    # Remove quotes if present
                    if key_value.startswith('"') and key_value.endswith('"'):
                        key_value = key_value[1:-1]
                    elif key_value.startswith("'") and key_value.endswith("'"):
                        key_value = key_value[1:-1]
                    
                    print(f"  First 10 chars: {key_value[:10]}...")
                    print(f"  Last 4 chars: ...{key_value[-4:]}")
                    print(f"  Length: {len(key_value)}")
                    
                    # Check if it matches system key
                    if system_key and key_value == system_key:
                        print("  [WARNING] .env key matches system key")
                    elif system_key:
                        print("  [WARNING] .env key DIFFERS from system key")
                        print("  -> System key will be used (load_dotenv() doesn't override by default)")
                    break
            else:
                print("  [X] OPENAI_API_KEY not found in .env file")
    except Exception as e:
        print(f"  [X] Error reading .env file: {e}")
else:
    print(f"\n[X] .env file not found: {env_file.absolute()}")

# Check what load_dotenv() would do
print("\n" + "=" * 70)
print("After load_dotenv() (default behavior):")
print("=" * 70)

try:
    from dotenv import load_dotenv
    
    # Check before
    before_key = os.environ.get("OPENAI_API_KEY")
    
    # Load dotenv (default: override=False)
    load_dotenv(override=False)
    
    after_key = os.environ.get("OPENAI_API_KEY")
    
    if before_key == after_key:
        if system_key:
            print("[OK] Using system environment variable (not overridden by .env)")
            print(f"  Key: {after_key[:10]}...{after_key[-4:]}")
        else:
            print("[OK] Using .env file (no system variable was set)")
            print(f"  Key: {after_key[:10]}...{after_key[-4:]}")
    else:
        print("[OK] .env file loaded (system variable was not set)")
        print(f"  Key: {after_key[:10]}...{after_key[-4:]}")
    
    # Show what would happen with override=True
    print("\n" + "-" * 70)
    print("If load_dotenv(override=True) was used:")
    print("-" * 70)
    if env_file.exists():
        # Reload to check .env value
        load_dotenv(override=True)
        override_key = os.environ.get("OPENAI_API_KEY")
        if override_key != system_key:
            print(f"[OK] Would use .env file key: {override_key[:10]}...{override_key[-4:]}")
        else:
            print(f"[OK] Would still use same key: {override_key[:10]}...{override_key[-4:]}")
    else:
        print("[X] No .env file to override with")
        
except ImportError:
    print("[X] python-dotenv not installed, cannot test load_dotenv()")

print("\n" + "=" * 70)
print("Summary:")
print("=" * 70)
if system_key:
    print("[WARNING] Currently using SYSTEM environment variable")
    print("  (load_dotenv() does not override existing env vars by default)")
    print("\nTo use .env file instead, you need to:")
    print("  1. Unset system variable: unset OPENAI_API_KEY")
    print("  2. Or modify code to use: load_dotenv(override=True)")
else:
    print("[OK] No system variable set, .env file will be used")

