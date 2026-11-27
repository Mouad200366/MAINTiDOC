"""Connexion et vérification PGVector avec fixtures synthétiques temporaires."""
import psycopg

from maintidoc.config import Settings


def connect(settings: Settings):
    return psycopg.connect(**settings.connection_kwargs())


def verify_database(settings: Settings) -> dict:
    """Ne crée aucune table permanente ; la table temporaire est supprimée au commit."""
    with connect(settings) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT version(), current_setting('server_version'), current_database(), current_user")
            banner, version, database, user = cur.fetchone()
            cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            row = cur.fetchone()
            if row is None:
                raise RuntimeError("Extension vector absente : exécuter scripts/init_db.py.")
            extension_version = row[0]
            cur.execute("CREATE TEMP TABLE p1_vector_fixture (id integer PRIMARY KEY, embedding vector(3)) ON COMMIT DROP")
            cur.executemany(
                "INSERT INTO p1_vector_fixture (id, embedding) VALUES (%s, %s::vector)",
                [(1, "[1,0,0]"), (2, "[0,1,0]"), (3, "[-1,0,0]")],
            )
            cur.execute(
                "SELECT id, 1 - (embedding <=> %s::vector) AS similarity "
                "FROM p1_vector_fixture ORDER BY embedding <=> %s::vector, id",
                ("[1,0,0]", "[1,0,0]"),
            )
            matches = [{"id": r[0], "cosine_similarity": float(r[1])} for r in cur.fetchall()]
            expected = [(1, 1.0), (2, 0.0), (3, -1.0)]
            passed = len(matches) == 3 and all(
                item["id"] == eid and abs(item["cosine_similarity"] - score) < 1e-6
                for item, (eid, score) in zip(matches, expected)
            )
            if not passed:
                raise AssertionError("Résultat de similarité inattendu.")
        conn.commit()
        with conn.cursor() as cur:
            cur.execute("SELECT to_regclass('pg_temp.p1_vector_fixture') IS NULL")
            removed = cur.fetchone()[0]
            if not removed:
                raise AssertionError("La fixture temporaire subsiste après commit.")
    return {
        "connection": "passed", "postgresql_version": version,
        "postgresql_banner": banner, "database": database, "user": user,
        "pgvector_version": extension_version,
        "similarity": {
            "fixture_type": "synthetic_infrastructure_vectors",
            "dimensions": 3, "query": [1, 0, 0], "inserted_vectors": 3,
            "expected_nearest_id": 1, "actual_nearest_id": matches[0]["id"],
            "matches": matches, "passed": passed,
        },
        "temporary_table_removed": removed,
    }
