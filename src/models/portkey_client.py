"""Shared Portkey client helper for Gemini evaluation via Portkey gateway."""
import os
from typing import Any, Dict, Optional

from portkey_ai import Portkey


def create_portkey_client(config: Optional[Dict[str, Any]] = None) -> Portkey:
    """Create a Portkey client from environment variables.

    Requires PORTKEY_API_KEY. PORTKEY_BASE_URL is optional.
    """
    config = config or {}
    api_key = os.getenv("PORTKEY_API_KEY")
    if not api_key:
        raise ValueError("PORTKEY_API_KEY not found in environment variables")

    kwargs: Dict[str, Any] = {"api_key": api_key}
    base_url = os.getenv("PORTKEY_BASE_URL")
    if base_url:
        kwargs["base_url"] = base_url
    return Portkey(**kwargs)
