import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy import text

load_dotenv()

DATABASE_URL= os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise ValueError("DATABASE_URL environment variable is not set")


engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    pool_timeout=5,
    connect_args={
        "connect_timeout": 5,
        "options": "-c statement_timeout=15000",
    },
)

def check_database_connection():
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))


def get_ito_group_secure_score() -> str:
    query = text("""
     SELECT s.absa_group_secure_score, s."date"
        FROM absagroupsecurescore AS s
        JOIN businessunit AS b ON b.id = s.business_unit_id
        WHERE b.id = :business_unit_id
          AND b.name = :business_unit_name
        ORDER BY s."date" DESC NULLS LAST,
                 s.created_at DESC NULLS LAST,
                 s.id DESC
        LIMIT 1
""")

    with engine.connect() as connection:
        row = connection.execute(query,
                                   {"business_unit_id": 6, "business_unit_name": "Information Technology Office (ITO)"}
                                   ).mappings().first()


    if row is None:
        return "No ITO group secure score found."    

    return(
        f"ITO Group secure score: {row['absa_group_secure_score']}"
        f"(date: {row['date']})"
    )
        
