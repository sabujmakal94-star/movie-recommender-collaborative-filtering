"""Deterministic MovieLens-style dataset generator for Collaborative Filtering Movie Recommender."""

from pathlib import Path
import numpy as np
import pandas as pd


MOVIES_CATALOG = [
    ("The Shawshank Redemption", "Drama", 1994), ("The Godfather", "Crime|Drama", 1972),
    ("The Dark Knight", "Action|Crime|Drama", 2008), ("Inception", "Action|Sci-Fi|Thriller", 2010),
    ("Interstellar", "Adventure|Drama|Sci-Fi", 2014), ("Pulp Fiction", "Crime|Drama", 1994),
    ("Forrest Gump", "Drama|Romance", 1994), ("The Matrix", "Action|Sci-Fi", 1999),
    ("Fight Club", "Drama|Thriller", 1999), ("Goodfellas", "Biography|Crime|Drama", 1990),
    ("The Lord of the Rings: The Fellowship of the Ring", "Action|Adventure|Fantasy", 2001),
    ("The Lord of the Rings: The Return of the King", "Action|Adventure|Fantasy", 2003),
    ("Star Wars: Episode V - The Empire Strikes Back", "Action|Adventure|Sci-Fi", 1980),
    ("Parasite", "Drama|Thriller", 2019), ("Spirited Away", "Animation|Adventure|Family", 2001),
    ("Whiplash", "Drama|Music", 2014), ("The Prestige", "Drama|Mystery|Sci-Fi", 2006),
    ("Gladiator", "Action|Adventure|Drama", 2000), ("The Departed", "Crime|Drama|Thriller", 2006),
    ("The Green Mile", "Crime|Drama|Fantasy", 1999), ("Saving Private Ryan", "Drama|War", 1998),
    ("Schindler's List", "Biography|Drama|History", 1993), ("Se7en", "Crime|Drama|Mystery", 1995),
    ("The Silence of the Lambs", "Crime|Drama|Thriller", 1991), ("City of God", "Crime|Drama", 2002),
    ("Life Is Beautiful", "Comedy|Drama|Romance", 1997), ("Memento", "Mystery|Thriller", 2000),
    ("WALL-E", "Animation|Adventure|Family", 2008), ("Toy Story", "Animation|Adventure|Comedy", 1995),
    ("Coco", "Animation|Adventure|Family", 2017), ("Inside Out", "Animation|Adventure|Comedy", 2015),
    ("Up", "Animation|Adventure|Comedy", 2009), ("Finding Nemo", "Animation|Adventure|Comedy", 2003),
    ("Spider-Man: Into the Spider-Verse", "Animation|Action|Adventure", 2018),
    ("Your Name", "Animation|Drama|Romance", 2016), ("3 Idiots", "Comedy|Drama", 2009),
    ("Dangal", "Action|Biography|Drama", 2016), ("Taare Zameen Par", "Drama|Family", 2007),
    ("Avengers: Endgame", "Action|Adventure|Sci-Fi", 2019), ("Avengers: Infinity War", "Action|Adventure|Sci-Fi", 2018),
    ("Mad Max: Fury Road", "Action|Adventure|Sci-Fi", 2015), ("Blade Runner 2049", "Action|Drama|Sci-Fi", 2017),
    ("Arrival", "Drama|Mystery|Sci-Fi", 2016), ("Ex Machina", "Drama|Sci-Fi|Thriller", 2014),
    ("Dune", "Action|Adventure|Sci-Fi", 2021), ("Dune: Part Two", "Action|Adventure|Sci-Fi", 2024),
    ("Oppenheimer", "Biography|Drama|History", 2023), ("Barbie", "Adventure|Comedy|Fantasy", 2023),
    ("Everything Everywhere All at Once", "Action|Adventure|Comedy", 2022), ("Top Gun: Maverick", "Action|Drama", 2022),
    ("The Truman Show", "Comedy|Drama", 1998), ("Eternal Sunshine of the Spotless Mind", "Drama|Romance|Sci-Fi", 2004),
    ("Her", "Drama|Romance|Sci-Fi", 2013), ("La La Land", "Comedy|Drama|Music", 2016),
    ("Before Sunrise", "Drama|Romance", 1995), ("Pride & Prejudice", "Drama|Romance", 2005),
    ("Amelie", "Comedy|Romance", 2001), ("The Grand Budapest Hotel", "Adventure|Comedy|Crime", 2014),
    ("Knives Out", "Comedy|Crime|Drama", 2019), ("Glass Onion", "Comedy|Crime|Mystery", 2022),
    ("Superbad", "Comedy", 2007), ("The Hangover", "Comedy", 2009),
    ("Groundhog Day", "Comedy|Drama|Fantasy", 1993), ("Monty Python and the Holy Grail", "Adventure|Comedy|Fantasy", 1975),
    ("The Big Lebowski", "Comedy|Crime", 1998), ("In Bruges", "Comedy|Crime|Drama", 2008),
    ("Get Out", "Horror|Mystery|Thriller", 2017), ("A Quiet Place", "Drama|Horror|Sci-Fi", 2018),
    ("Hereditary", "Drama|Horror|Mystery", 2018), ("The Shining", "Drama|Horror", 1980),
    ("Alien", "Horror|Sci-Fi", 1979), ("Aliens", "Action|Adventure|Sci-Fi", 1986),
    ("The Thing", "Horror|Mystery|Sci-Fi", 1982), ("Psycho", "Horror|Mystery|Thriller", 1960),
    ("Rear Window", "Mystery|Thriller", 1954), ("Vertigo", "Mystery|Romance|Thriller", 1958),
    ("12 Angry Men", "Crime|Drama", 1957), ("Casablanca", "Drama|Romance|War", 1942),
    ("Citizen Kane", "Drama|Mystery", 1941), ("Good Will Hunting", "Drama|Romance", 1997),
    ("A Beautiful Mind", "Biography|Drama", 2001), ("The Social Network", "Biography|Drama", 2010),
    ("Moneyball", "Biography|Drama|Sport", 2011), ("Ford v Ferrari", "Action|Biography|Drama", 2019),
    ("Rush", "Action|Biography|Drama", 2013), ("Joker", "Crime|Drama|Thriller", 2019),
    ("Taxi Driver", "Crime|Drama", 1976), ("No Country for Old Men", "Crime|Drama|Thriller", 2007),
    ("There Will Be Blood", "Drama", 2007), ("Zodiac", "Crime|Drama|Mystery", 2007),
    ("Prisoners", "Crime|Drama|Mystery", 2013), ("Gone Girl", "Drama|Mystery|Thriller", 2014),
    ("Shutter Island", "Mystery|Thriller", 2010), ("The Wolf of Wall Street", "Biography|Comedy|Crime", 2013),
    ("Catch Me If You Can", "Biography|Crime|Drama", 2002), ("Heat", "Action|Crime|Drama", 1995),
    ("L.A. Confidential", "Crime|Drama|Mystery", 1997), ("Fargo", "Crime|Thriller", 1996),
    ("Jurassic Park", "Action|Adventure|Sci-Fi", 1993), ("Back to the Future", "Adventure|Comedy|Sci-Fi", 1985),
    ("Indiana Jones: Raiders of the Lost Ark", "Action|Adventure", 1981), ("Terminator 2: Judgment Day", "Action|Sci-Fi", 1991),
    ("Die Hard", "Action|Thriller", 1988), ("John Wick", "Action|Crime|Thriller", 2014),
    ("Casino Royale", "Action|Adventure|Thriller", 2006), ("Skyfall", "Action|Adventure|Thriller", 2012),
    ("Mission: Impossible - Fallout", "Action|Adventure|Thriller", 2018), ("Edge of Tomorrow", "Action|Adventure|Sci-Fi", 2014),
    ("District 9", "Action|Sci-Fi|Thriller", 2009), ("Moon", "Drama|Mystery|Sci-Fi", 2009),
    ("The Martian", "Adventure|Drama|Sci-Fi", 2015), ("Gravity", "Drama|Sci-Fi|Thriller", 2013),
    ("Ratatouille", "Animation|Adventure|Comedy", 2007), ("The Incredibles", "Animation|Action|Adventure", 2004),
    ("Monsters, Inc.", "Animation|Adventure|Comedy", 2001), ("How to Train Your Dragon", "Animation|Action|Adventure", 2010),
    ("Zootopia", "Animation|Adventure|Comedy", 2016), ("Puss in Boots: The Last Wish", "Animation|Adventure|Comedy", 2022),
    ("Studio Ghibli: Princess Mononoke", "Animation|Action|Adventure", 1997), ("Grave of the Fireflies", "Animation|Drama|War", 1988),
    ("Oldboy", "Action|Drama|Mystery", 2003), ("Memories of Murder", "Crime|Drama|Mystery", 2003),
    ("In the Mood for Love", "Drama|Romance", 2000), ("Cinema Paradiso", "Drama|Romance", 1988),
    ("Pan's Labyrinth", "Drama|Fantasy|War", 2006), ("Roma", "Drama", 2018),
    ("Moonlight", "Drama", 2016), ("Manchester by the Sea", "Drama", 2016),
    ("Past Lives", "Drama|Romance", 2023), ("Aftersun", "Drama", 2022),
    ("The Banshees of Inisherin", "Comedy|Drama", 2022), ("Tar", "Drama|Music", 2022),
    ("Tumbbad", "Drama|Fantasy|Horror", 2018), ("Andhadhun", "Crime|Mystery|Thriller", 2018),
    ("Gangs of Wasseypur", "Action|Comedy|Crime", 2012), ("Drishyam", "Crime|Drama|Mystery", 2015),
    ("Lagaan", "Drama|Musical|Sport", 2001), ("Swades", "Drama", 2004),
    ("Dil Chahta Hai", "Comedy|Drama|Romance", 2001), ("Zindagi Na Milegi Dobara", "Comedy|Drama", 2011),
    ("Spider-Man: Across the Spider-Verse", "Animation|Action|Adventure", 2023), ("The Batman", "Action|Crime|Drama", 2022),
    ("Logan", "Action|Drama|Sci-Fi", 2017), ("Deadpool", "Action|Comedy", 2016),
    ("Guardians of the Galaxy", "Action|Adventure|Comedy", 2014), ("Iron Man", "Action|Adventure|Sci-Fi", 2008),
    ("Harry Potter and the Prisoner of Azkaban", "Adventure|Family|Fantasy", 2004),
    ("The Lion King", "Animation|Adventure|Drama", 1994), ("Aladdin", "Animation|Adventure|Comedy", 1992),
    ("Beauty and the Beast", "Animation|Family|Fantasy", 1991),
]


def generate_movie_ratings(n_users: int = 300, seed: int = 116) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    movies_df = pd.DataFrame(
        [
            {"movie_id": idx + 1, "title": title, "genres": genres, "release_year": year}
            for idx, (title, genres, year) in enumerate(MOVIES_CATALOG)
        ]
    )

    all_genres = sorted({g for gs in movies_df["genres"] for g in gs.split("|")})
    genre_idx = {g: i for i, g in enumerate(all_genres)}

    # Movie latent genre profiles + movie baseline quality
    movie_genre_vec = np.zeros((len(movies_df), len(all_genres)))
    for i, gs in enumerate(movies_df["genres"]):
        parts = gs.split("|")
        for g in parts:
            movie_genre_vec[i, genre_idx[g]] = 1.0 / np.sqrt(len(parts))
    movie_quality = rng.normal(0.15, 0.35, size=len(movies_df))

    # User latent taste preferences (with 4 user archetypes + individual noise)
    user_prefs = rng.normal(0.0, 0.65, size=(n_users, len(all_genres)))
    user_bias = rng.normal(3.6, 0.35, size=n_users)

    rating_rows = []
    for u in range(1, n_users + 1):
        n_rated = int(rng.integers(32, 68))
        # Users tend to sample movies aligned with their taste + popular films
        affinities = movie_genre_vec @ user_prefs[u - 1] + movie_quality
        probs = np.exp(affinities * 0.9)
        probs = probs / probs.sum()
        chosen_movies = rng.choice(len(movies_df), size=n_rated, replace=False, p=probs)
        for m_idx in chosen_movies:
            raw_score = user_bias[u - 1] + affinities[m_idx] + rng.normal(0, 0.42)
            # Snap to 0.5 star increments in [1.0, 5.0]
            rating = float(np.clip(np.round(raw_score * 2) / 2, 1.0, 5.0))
            rating_rows.append({"user_id": u, "movie_id": int(movies_df.loc[m_idx, "movie_id"]), "rating": rating})

    ratings_df = pd.DataFrame(rating_rows)
    return movies_df, ratings_df


def main() -> None:
    data_dir = Path(__file__).resolve().parent.parent / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    movies_df, ratings_df = generate_movie_ratings()
    movies_df.to_csv(data_dir / "movies.csv", index=False)
    ratings_df.to_csv(data_dir / "ratings.csv", index=False)
    print(f"Saved {len(movies_df)} movies and {len(ratings_df)} ratings to {data_dir}")


if __name__ == "__main__":
    main()
