"""
Production Entrypoint for FoodieHelp AI (Embarko & PaaS Compatible).
Starts FastAPI with Uvicorn on 0.0.0.0 and reads PORT from environment.
"""

from __future__ import annotations

import os
import uvicorn
from app import app


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
