"""Fill the introspected Chinook draft into `context/chinook.yaml`.

Usage:
    uv run python -m sql_engine.introspect --db-url <chinook ro url> --out context/chinook.yaml
    uv run python -m data.second_db.build_context

Descriptions, glossary, examples and policy are written by hand below; the schema and the sample
values come from introspection. Catalogue names (artist, genre, track...) are not personal data,
so they are sampled even though the introspection flags every `name` column.
"""

from pathlib import Path

import psycopg

from common.settings import get_settings
from data.second_db.load_chinook import chinook_ro_url
from sql_engine.context import (
    ExampleContext,
    GlossaryEntry,
    PolicyContext,
    dump_context,
    load_context,
)
from sql_engine.introspect import sample_values

CONTEXT_PATH = Path(__file__).parents[2] / "context" / "chinook.yaml"

DESCRIPTION = (
    "Chinook: a digital music store. Artists have albums, albums have tracks, customers buy "
    "tracks through invoices (one invoice line per track bought). Public sample data."
)

TABLES = {
    "album": "Albums. One album belongs to one artist.",
    "artist": "Music artists and bands.",
    "customer": "Store customers, with their country and their support representative.",
    "employee": "Store employees. `reports_to` points to the manager (self reference).",
    "genre": "Music genres (Rock, Jazz, Latin...).",
    "invoice": "One purchase by a customer: date, billing address and total amount.",
    "invoice_line": "One line of an invoice: a track, its unit price and the quantity bought.",
    "media_type": "File formats a track is sold in (MPEG audio, AAC, video...).",
    "playlist": "Named playlists.",
    "playlist_track": "Link table: which tracks are in which playlist.",
    "track": "Tracks sold by the store, with album, genre, media type, length and price.",
}

COLUMNS = {
    "album.album_id": "Primary key.",
    "album.title": "Album title.",
    "album.artist_id": "Artist of the album (artist.artist_id).",
    "artist.artist_id": "Primary key.",
    "artist.name": "Artist or band name.",
    "customer.customer_id": "Primary key.",
    "customer.first_name": "First name.",
    "customer.last_name": "Last name.",
    "customer.company": "Company the customer works for, if any.",
    "customer.address": "Street address.",
    "customer.city": "City.",
    "customer.state": "State or province, if any.",
    "customer.country": "Country of the customer.",
    "customer.postal_code": "Postal code.",
    "customer.phone": "Phone number.",
    "customer.fax": "Fax number.",
    "customer.email": "Email address.",
    "customer.support_rep_id": "Employee who supports this customer (employee.employee_id).",
    "employee.employee_id": "Primary key.",
    "employee.last_name": "Last name.",
    "employee.first_name": "First name.",
    "employee.title": "Job title, for example Sales Support Agent.",
    "employee.reports_to": "Manager of this employee (employee.employee_id), null for the top.",
    "employee.birth_date": "Date of birth.",
    "employee.hire_date": "Date of hire.",
    "employee.address": "Street address.",
    "employee.city": "City.",
    "employee.state": "State or province.",
    "employee.country": "Country.",
    "employee.postal_code": "Postal code.",
    "employee.phone": "Phone number.",
    "employee.fax": "Fax number.",
    "employee.email": "Email address.",
    "genre.genre_id": "Primary key.",
    "genre.name": "Genre name.",
    "invoice.invoice_id": "Primary key.",
    "invoice.customer_id": "Customer who was invoiced (customer.customer_id).",
    "invoice.invoice_date": "Date and time of the purchase.",
    "invoice.billing_address": "Billing street address.",
    "invoice.billing_city": "Billing city.",
    "invoice.billing_state": "Billing state or province.",
    "invoice.billing_country": "Billing country. Use it for sales by country.",
    "invoice.billing_postal_code": "Billing postal code.",
    "invoice.total": "Invoice amount in dollars: the sum of unit_price * quantity of its lines.",
    "invoice_line.invoice_line_id": "Primary key.",
    "invoice_line.invoice_id": "Invoice of the line (invoice.invoice_id).",
    "invoice_line.track_id": "Track bought (track.track_id).",
    "invoice_line.unit_price": "Price of one unit at the time of purchase, in dollars.",
    "invoice_line.quantity": "Number of units bought.",
    "media_type.media_type_id": "Primary key.",
    "media_type.name": "Format name.",
    "playlist.playlist_id": "Primary key.",
    "playlist.name": "Playlist name.",
    "playlist_track.playlist_id": "Playlist (playlist.playlist_id).",
    "playlist_track.track_id": "Track in the playlist (track.track_id).",
    "track.track_id": "Primary key.",
    "track.name": "Track title.",
    "track.album_id": "Album of the track (album.album_id), null for singles.",
    "track.media_type_id": "File format (media_type.media_type_id).",
    "track.genre_id": "Genre (genre.genre_id), may be null.",
    "track.composer": "Composer names, free text, may be null.",
    "track.milliseconds": "Track length in milliseconds.",
    "track.bytes": "File size in bytes.",
    "track.unit_price": "Catalogue price of the track in dollars.",
}

# Not personal data, although the introspection flags every column called `name`.
CATALOGUE_NAME_COLUMNS = {
    ("artist", "name"),
    ("genre", "name"),
    ("media_type", "name"),
    ("playlist", "name"),
    ("track", "name"),
}

GLOSSARY = [
    ("revenue", "Money earned from sales: the sum of invoice.total, or of unit_price * quantity."),
    ("sales", "Same as revenue unless the question says units: then sum invoice_line.quantity."),
    (
        "best-selling",
        "Ranked by units sold (sum of invoice_line.quantity) unless revenue is asked.",
    ),
    ("track", "One song or video file, a row of `track`. Tracks are what customers buy."),
    ("catalogue", "All rows of `track` (or album, artist) regardless of whether they were sold."),
    ("track length", "track.milliseconds. One minute is 60000 milliseconds."),
    ("support rep", "The employee in customer.support_rep_id who looks after a customer."),
    ("manager", "The employee in employee.reports_to; an employee reports to their manager."),
    ("country of sale", "invoice.billing_country, not customer.country, when asked about sales."),
    ("year of sale", "The year of invoice.invoice_date: EXTRACT(YEAR FROM invoice.invoice_date)."),
    ("media type", "The file format of a track (table media_type), for example AAC or MPEG."),
    ("average order", "The average of invoice.total over a set of invoices."),
]

EXAMPLES = [
    (
        "How many artists are in the catalogue?",
        "SELECT count(*) FROM artist",
    ),
    (
        "How many customers are there in each country?",
        "SELECT country, count(*) AS customers FROM customer "
        "GROUP BY country ORDER BY customers DESC",
    ),
    (
        "What is the most expensive invoice and its date?",
        "SELECT invoice_id, invoice_date, total FROM invoice ORDER BY total DESC LIMIT 1",
    ),
    (
        "List the albums of the artist Queen.",
        "SELECT al.title FROM album al JOIN artist ar ON ar.artist_id = al.artist_id "
        "WHERE ar.name = 'Queen' ORDER BY al.title",
    ),
    (
        "How many tracks does each genre have?",
        "SELECT g.name, count(*) AS tracks FROM track t JOIN genre g ON g.genre_id = t.genre_id "
        "GROUP BY g.name ORDER BY tracks DESC",
    ),
    (
        "What was the total revenue in 2022?",
        "SELECT sum(total) FROM invoice WHERE EXTRACT(YEAR FROM invoice_date) = 2022",
    ),
    (
        "Which 3 tracks are the longest, with their length in minutes?",
        "SELECT name, round(milliseconds / 60000.0, 2) AS minutes FROM track "
        "ORDER BY milliseconds DESC LIMIT 3",
    ),
    (
        "How many tracks are in the playlist 'Music'?",
        "SELECT count(*) FROM playlist_track pt JOIN playlist p ON p.playlist_id = pt.playlist_id "
        "WHERE p.name = 'Music'",
    ),
]


def build(db_url: str, path: Path = CONTEXT_PATH) -> None:
    context = load_context(path)
    context.description = DESCRIPTION
    with psycopg.connect(db_url) as conn:
        for table in context.tables:
            table.description = TABLES[table.name]
            for column in table.columns:
                column.description = COLUMNS[f"{table.name}.{column.name}"]
                if (table.name, column.name) in CATALOGUE_NAME_COLUMNS:
                    column.pii = False
                    column.sample_values = sample_values(conn, "public", table.name, column.name, 5)
    context.glossary = [GlossaryEntry(term=t, definition=d) for t, d in GLOSSARY]
    context.examples = [ExampleContext(question=q, sql=s) for q, s in EXAMPLES]
    # Public sample data with no authenticated customers: no row filter. Every table is readable.
    context.policy = PolicyContext(
        allowed_tables=[t.name for t in context.tables], read_only=True, max_rows=100
    )
    dump_context(context, path)


def main() -> None:
    build(chinook_ro_url(get_settings().database_url_ro))
    print(f"wrote {CONTEXT_PATH}")


if __name__ == "__main__":
    main()
