"""Vercel entry point: exposes the Flask app as a serverless function."""

import os
import sys

# The Flask app and its image_processing package live in the project root,
# one level above this function directory.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app  # noqa: E402  (import after sys.path is set up)
