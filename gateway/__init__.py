"""Cost-aware routing gateway."""
from dotenv import load_dotenv

load_dotenv()  # must run before langsmith is imported: it reads LANGSMITH_* env vars lazily but caches them
