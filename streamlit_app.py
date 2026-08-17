import os
import sys

# Add parent directory to path to allow imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import everything from the main app
from app.main import *
