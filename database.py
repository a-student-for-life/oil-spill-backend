import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

# 1. Get the Database URL from the Cloud Environment (or use local fallback)
# Render provides a variable called 'DATABASE_URL' automatically.
SQLALCHEMY_DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./oil_spill.db")

# Fix for Render's URL format (Postgres requires 'postgresql://', Render gives 'postgres://')
if SQLALCHEMY_DATABASE_URL.startswith("postgres://"):
    SQLALCHEMY_DATABASE_URL = SQLALCHEMY_DATABASE_URL.replace("postgres://", "postgresql://", 1)

# 2. Connect
if "sqlite" in SQLALCHEMY_DATABASE_URL:
    # Local Settings (Laptop)
    engine = create_engine(SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False})
else:
    # Cloud Settings (Render/Postgres)
    engine = create_engine(SQLALCHEMY_DATABASE_URL)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()        