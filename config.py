"""Central configuration for the ML pipeline."""

import os
from dotenv import load_dotenv

load_dotenv()

DATA_FILE = os.getenv("DATA_FILE", "data/housing.csv")
TARGET_COLUMN = os.getenv("TARGET_COLUMN", "price")
TEST_SIZE = float(os.getenv("TEST_SIZE", "0.2"))
RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))
MODEL_DIR = os.getenv("MODEL_DIR", "models")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
