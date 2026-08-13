"""CineGraph — one dataset stored three ways, three agents that each retrieve
from a different store, because each answers a question the others can't.

    Postgres   the facts        exact filters, joins, aggregates
    pgvector   the meaning      cosine neighbours in the SAME database
    Neo4j      the connections  variable-depth traversal
"""

__version__ = "0.1.0"
