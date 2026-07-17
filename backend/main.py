"""
main.py
--------
Run with:   uvicorn main:app --reload --port 8000
Then open:  http://localhost:8000/docs   (interactive API tester)
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

import database
from routes import router

app = FastAPI(title="Sentinel VR Fraud Detection API")

# Allow the frontend (running on a different port/origin) to call this API.
# Lock this down to your real frontend domain before going to production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup():
    database.load_data()


app.include_router(router, prefix="/api")
