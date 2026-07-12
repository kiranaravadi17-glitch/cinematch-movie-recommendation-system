import os
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Constants
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
CSV_PATH = os.path.join(DATA_DIR, 'movies.csv')

def generate_default_movies():
    """Generates a default list of 100 movies to seed the dataset."""
    movies_data = [
        # Sci-Fi / Space / Technology
        {
            "movie_id": 1,
            "title": "Inception",
            "genre": "Sci-Fi, Action, Thriller",
            "overview": "A thief who steals corporate secrets through the use of dream-sharing technology is given the inverse task of planting an idea into the mind of a C.E.O.",
            "keywords": "dreams, heist, subconscious, reality, mind-bending, corporate espionage",
            "cast": "Leonardo DiCaprio, Joseph Gordon-Levitt, Elliot Page, Tom Hardy",
            "director": "Christopher Nolan",
            "release_year": 2010,
            "rating": 8.8
        },
        {
            "movie_id": 2,
            "title": "Interstellar",
            "genre": "Sci-Fi, Drama, Adventure",
            "overview": "A team of explorers travel through a wormhole in space in an attempt to ensure humanity's survival in a dying Earth.",
            "keywords": "space travel, wormhole, black hole, time dilation, gravity, father-daughter",
            "cast": "Matthew McConaughey, Anne Hathaway, Jessica Chastain, Michael Caine",
            "director": "Christopher Nolan",
            "release_year": 2014,
            "rating": 8.6
        },
        {
            "movie_id": 3,
            "title": "The Matrix",
            "genre": "Sci-Fi, Action",
            "overview": "When a beautiful stranger leads computer hacker Neo to a forbidding underworld, he discovers the shocking truth--the life he knows is the elaborate deception of an evil cyber-intelligence.",
            "keywords": "virtual reality, cyberpunk, artificial intelligence, simulation, martial arts, rebellion",
            "cast": "Keanu Reeves, Laurence Fishburne, Carrie-Anne Moss, Hugo Weaving",
            "director": "Lana Wachowski",
            "release_year": 1999,
            "rating": 8.7
        },
        {
            "movie_id": 4,
            "title": "Avatar",
            "genre": "Sci-Fi, Action, Adventure",
            "overview": "A paraplegic Marine dispatched to the moon Pandora on a unique mission becomes torn between following his orders and protecting the world he feels is his home.",
            "keywords": "alien planet, colonization, avatar, nature, sacred tree, war",
            "cast": "Sam Worthington, Zoe Saldana, Sigourney Weaver, Stephen Lang",
            "director": "James Cameron",
            "release_year": 2009,
            "rating": 7.8
        },
        {
            "movie_id": 5,
            "title": "Blade Runner 2049",
            "genre": "Sci-Fi, Drama, Mystery",
            "overview": "A new blade runner, LAPD Officer K, unearths a long-buried secret that has the potential to plunge what's left of society into chaos.",
            "keywords": "replicant, cyberpunk, futuristic, detective, hologram, identity",
            "cast": "Ryan Gosling, Harrison Ford, Ana de Armas, Sylvia Hoeks",
            "director": "Denis Villeneuve",
            "release_year": 2017,
            "rating": 8.0
        },
        {
            "movie_id": 6,
            "title": "Arrival",
            "genre": "Sci-Fi, Mystery, Drama",
            "overview": "A linguist is recruited by the military to communicate with alien immigrants who have arrived on Earth in twelve mysterious spacecraft.",
            "keywords": "aliens, linguistics, time loop, communication, translation, government",
            "cast": "Amy Adams, Jeremy Renner, Forest Whitaker, Michael Stuhlbarg",
            "director": "Denis Villeneuve",
            "release_year": 2016,
            "rating": 7.9
        },
        {
            "movie_id": 7,
            "title": "The Martian",
            "genre": "Sci-Fi, Adventure, Drama",
            "overview": "An astronaut becomes stranded on Mars after his crew assumes him dead, and must rely on his ingenuity to find a way to signal to Earth that he is alive.",
            "keywords": "mars, survival, astronaut, botany, rescue, nasa",
            "cast": "Matt Damon, Jessica Chastain, Kristen Wiig, Jeff Daniels",
            "director": "Ridley Scott",
            "release_year": 2015,
            "rating": 8.0
        },
        {
            "movie_id": 8,
            "title": "Dune",
            "genre": "Sci-Fi, Adventure, Drama",
            "overview": "A noble family becomes embroiled in a war for control over the galaxy's most valuable asset, while its heir is haunted by visions of a dark future.",
            "keywords": "spice, desert planet, messiah, political intrigue, giant sandworms, prophecy",
            "cast": "Timothée Chalamet, Rebecca Ferguson, Oscar Isaac, Zendaya",
            "director": "Denis Villeneuve",
            "release_year": 2021,
            "rating": 8.0
        },
        {
            "movie_id": 9,
            "title": "Gravity",
            "genre": "Sci-Fi, Thriller, Drama",
            "overview": "Two astronauts work together to survive after an accident leaves them stranded in deep space.",
            "keywords": "orbit, space debris, survival, space station, isolation, courage",
            "cast": "Sandra Bullock, George Clooney, Ed Harris, Orto Ignatiussen",
            "director": "Alfonso Cuarón",
            "release_year": 2013,
            "rating": 7.7
        },
        {
            "movie_id": 10,
            "title": "Star Wars: A New Hope",
            "genre": "Sci-Fi, Adventure, Fantasy",
            "overview": "Luke Skywalker joins forces with a Jedi Knight, a cocky pilot, a Wookiee and two droids to save the galaxy from the Empire's world-destroying battle station.",
            "keywords": "space opera, empire, force, lightsaber, rebellion, princess",
            "cast": "Mark Hamill, Harrison Ford, Carrie Fisher, Alec Guinness",
            "director": "George Lucas",
            "release_year": 1977,
            "rating": 8.6
        },
        {
            "movie_id": 11,
            "title": "Ex Machina",
            "genre": "Sci-Fi, Drama, Mystery",
            "overview": "A young programmer is selected to participate in a ground-breaking experiment in synthetic intelligence by evaluating the human qualities of a highly advanced humanoid A.I.",
            "keywords": "artificial intelligence, android, turing test, isolation, manipulation, technology",
            "cast": "Domhnall Gleeson, Alicia Vikander, Oscar Isaac, Sonoya Mizuno",
            "director": "Alex Garland",
            "release_year": 2014,
            "rating": 7.7
        },
        {
            "movie_id": 12,
            "title": "Minority Report",
            "genre": "Sci-Fi, Action, Mystery",
            "overview": "In a future where a special police unit is able to arrest murderers before they commit their crimes, an officer from that unit is himself accused of a future murder.",
            "keywords": "precrime, future, conspiracy, run-away, technology, prediction",
            "cast": "Tom Cruise, Colin Farrell, Samantha Morton, Max von Sydow",
            "director": "Steven Spielberg",
            "release_year": 2002,
            "rating": 7.6
        },
        {
            "movie_id": 13,
            "title": "The Terminator",
            "genre": "Sci-Fi, Action",
            "overview": "A cyborg assassin is sent back in time to kill a young woman whose unborn son is the key to humanity's future survival in a post-apocalyptic world.",
            "keywords": "cyborg, time travel, machine, survival, pregnancy, apocalypse",
            "cast": "Arnold Schwarzenegger, Linda Hamilton, Michael Biehn, Paul Winfield",
            "director": "James Cameron",
            "release_year": 1984,
            "rating": 8.0
        },
        {
            "movie_id": 14,
            "title": "Terminator 2: Judgment Day",
            "genre": "Sci-Fi, Action",
            "overview": "A cyborg, identical to the one who failed to kill Sarah Connor, must now protect her ten-year-old son John from a more advanced and deadly cyborg.",
            "keywords": "cyborg, time travel, shape-shifter, protection, friendship, action",
            "cast": "Arnold Schwarzenegger, Linda Hamilton, Edward Furlong, Robert Patrick",
            "director": "James Cameron",
            "release_year": 1991,
            "rating": 8.6
        },
        {
            "movie_id": 15,
            "title": "Tenet",
            "genre": "Sci-Fi, Action, Thriller",
            "overview": "Armed with only one word, Tenet, and fighting for the survival of the entire world, a Protagonist journeys through a twilight world of international espionage on a mission that will unfold in something beyond real time.",
            "keywords": "time inversion, espionage, physics, end of the world, weapon, agents",
            "cast": "John David Washington, Robert Pattinson, Elizabeth Debicki, J.D. Washington",
            "director": "Christopher Nolan",
            "release_year": 2020,
            "rating": 7.3
        },
        # Action / Superheroes / Adventure
        {
            "movie_id": 16,
            "title": "The Dark Knight",
            "genre": "Action, Crime, Drama",
            "overview": "When the menace known as the Joker wreaks havoc and chaos on the people of Gotham, Batman must accept one of the greatest psychological and physical tests of his ability to fight injustice.",
            "keywords": "batman, joker, crime, justice, chaos, superhero, vigilante",
            "cast": "Christian Bale, Heath Ledger, Aaron Eckhart, Maggie Gyllenhaal",
            "director": "Christopher Nolan",
            "release_year": 2008,
            "rating": 9.0
        },
        {
            "movie_id": 17,
            "title": "The Dark Knight Rises",
            "genre": "Action, Crime, Drama",
            "overview": "Eight years after the Joker's reign of anarchy, Batman, with the help of the enigmatic Catwoman, is forced from his exile to save Gotham City from the brutal guerrilla terrorist Bane.",
            "keywords": "batman, bane, catwoman, revolution, bomb, final battle, superhero",
            "cast": "Christian Bale, Tom Hardy, Anne Hathaway, Gary Oldman",
            "director": "Christopher Nolan",
            "release_year": 2012,
            "rating": 8.4
        },
        {
            "movie_id": 18,
            "title": "Batman Begins",
            "genre": "Action, Crime, Drama",
            "overview": "After training with his mentor, Batman begins his fight to free crime-ridden Gotham City from corruption.",
            "keywords": "origin story, ninja, fear, league of shadows, billionaire, superhero",
            "cast": "Christian Bale, Michael Caine, Liam Neeson, Katie Holmes",
            "director": "Christopher Nolan",
            "release_year": 2005,
            "rating": 8.2
        },
        {
            "movie_id": 19,
            "title": "Avengers: Endgame",
            "genre": "Action, Sci-Fi, Adventure",
            "overview": "After the devastating events of Avengers: Infinity War, the universe is in ruins. With the help of remaining allies, the Avengers assemble once more in order to reverse Thanos' actions.",
            "keywords": "superhero, time travel, infinity stones, marvel, finale, team-up",
            "cast": "Robert Downey Jr., Chris Evans, Mark Ruffalo, Chris Hemsworth",
            "director": "Anthony Russo",
            "release_year": 2019,
            "rating": 8.4
        },
        {
            "movie_id": 20,
            "title": "Avengers: Infinity War",
            "genre": "Action, Sci-Fi, Adventure",
            "overview": "The Avengers and their allies must be willing to sacrifice all in an attempt to defeat the powerful Thanos before his blitz of devastation and ruin puts an end to the universe.",
            "keywords": "superhero, alien threat, infinity stones, marvel, cosmic battle, tragic ending",
            "cast": "Robert Downey Jr., Chris Hemsworth, Mark Ruffalo, Chris Evans",
            "director": "Anthony Russo",
            "release_year": 2018,
            "rating": 8.4
        },
        {
            "movie_id": 21,
            "title": "Iron Man",
            "genre": "Action, Sci-Fi, Adventure",
            "overview": "After being held captive in an Afghan cave, billionaire engineer Tony Stark creates a unique weaponized suit of armor to fight evil.",
            "keywords": "superhero, technology, weapons dealer, captive, mechanical suit, origin",
            "cast": "Robert Downey Jr., Gwyneth Paltrow, Jeff Bridges, Terrence Howard",
            "director": "Jon Favreau",
            "release_year": 2008,
            "rating": 7.9
        },
        {
            "movie_id": 22,
            "title": "Black Panther",
            "genre": "Action, Sci-Fi, Adventure",
            "overview": "T'Challa, heir to the hidden and advanced kingdom of Wakanda, must step forward to lead his people into a new era and confront a challenger from his country's past.",
            "keywords": "superhero, african kingdom, vibranium, royalty, revolution, legacy",
            "cast": "Chadwick Boseman, Michael B. Jordan, Lupita Nyong'o, Danai Gurira",
            "director": "Ryan Coogler",
            "release_year": 2018,
            "rating": 7.3
        },
        {
            "movie_id": 23,
            "title": "Spider-Man: Into the Spider-Verse",
            "genre": "Action, Animation, Sci-Fi",
            "overview": "Teen Miles Morales becomes the Spider-Man of his universe, and must join with five spider-powered individuals from other dimensions to stop a threat for all realities.",
            "keywords": "multiverse, superhero, comic book, coming of age, graffiti, spider-man",
            "cast": "Shameik Moore, Jake Johnson, Hailee Steinfeld, Mahershala Ali",
            "director": "Peter Ramsey",
            "release_year": 2018,
            "rating": 8.4
        },
        {
            "movie_id": 24,
            "title": "Spider-Man: No Way Home",
            "genre": "Action, Sci-Fi, Adventure",
            "overview": "With Spider-Man's identity now revealed, Peter asks Doctor Strange for help. When a spell goes wrong, dangerous foes from other worlds start to appear.",
            "keywords": "multiverse, spider-man, identity reveal, spell, marvel, team-up",
            "cast": "Tom Holland, Zendaya, Benedict Cumberbatch, Jacob Batalon",
            "director": "Jon Watts",
            "release_year": 2021,
            "rating": 8.2
        },
        {
            "movie_id": 25,
            "title": "Mad Max: Fury Road",
            "genre": "Action, Sci-Fi, Thriller",
            "overview": "In a post-apocalyptic wasteland, a woman rebels against a tyrannical ruler in search for her homeland with the aid of a group of female prisoners, a psychotic worshiper, and a drifter named Max.",
            "keywords": "post-apocalypse, desert, car chase, survival, female rebellion, warlord",
            "cast": "Tom Hardy, Charlize Theron, Nicholas Hoult, Hugh Keays-Byrne",
            "director": "George Miller",
            "release_year": 2015,
            "rating": 8.1
        },
        {
            "movie_id": 26,
            "title": "Gladiator",
            "genre": "Action, Drama, Adventure",
            "overview": "A former Roman General sets out to exact vengeance against the corrupt emperor who murdered his family and sent him into slavery.",
            "keywords": "ancient rome, gladiator, revenge, emperor, arena, slavery",
            "cast": "Russell Crowe, Joaquin Phoenix, Connie Nielsen, Oliver Reed",
            "director": "Ridley Scott",
            "release_year": 2000,
            "rating": 8.5
        },
        {
            "movie_id": 27,
            "title": "Pirates of the Caribbean: The Curse of the Black Pearl",
            "genre": "Action, Fantasy, Adventure",
            "overview": "Blacksmith Will Turner teams up with eccentric pirate \"Captain\" Jack Sparrow to save his love, the governor's daughter, from Jack's former pirate allies, who are now undead.",
            "keywords": "pirates, curse, undead, treasure, ship, sword fight",
            "cast": "Johnny Depp, Geoffrey Rush, Orlando Bloom, Keira Knightley",
            "director": "Gore Verbinski",
            "release_year": 2003,
            "rating": 8.0
        },
        {
            "movie_id": 28,
            "title": "Raiders of the Lost Ark",
            "genre": "Action, Adventure",
            "overview": "In 1936, archaeologist and adventurer Indiana Jones is hired by the U.S. government to find the Ark of the Covenant before Adolf Hitler's Nazis can obtain its awesome powers.",
            "keywords": "archaeologist, nazis, ark, ancient temple, whip, treasure hunt",
            "cast": "Harrison Ford, Karen Allen, Paul Freeman, John Rhys-Davies",
            "director": "Steven Spielberg",
            "release_year": 1981,
            "rating": 8.4
        },
        {
            "movie_id": 29,
            "title": "Jurassic Park",
            "genre": "Sci-Fi, Adventure, Thriller",
            "overview": "A pragmatic paleontologist visiting an almost complete theme park is tasked with protecting a couple of kids after a power failure causes the park's cloned dinosaurs to run loose.",
            "keywords": "dinosaurs, theme park, genetic engineering, survival, disaster, science",
            "cast": "Sam Neill, Laura Dern, Jeff Goldblum, Richard Attenborough",
            "director": "Steven Spielberg",
            "release_year": 1993,
            "rating": 8.2
        },
        {
            "movie_id": 30,
            "title": "Die Hard",
            "genre": "Action, Thriller",
            "overview": "A New York City police officer tries to save his estranged wife and several others taken hostage by terrorists during a Christmas party at the Nakatomi Plaza in Los Angeles.",
            "keywords": "hostage situation, skyscraper, terrorists, skyscraper siege, christmas, action",
            "cast": "Bruce Willis, Alan Rickman, Bonnie Bedelia, Reginald VelJohnson",
            "director": "John McTiernan",
            "release_year": 1988,
            "rating": 8.2
        },
        # Fantasy / Magic / Animation
        {
            "movie_id": 31,
            "title": "The Lord of the Rings: The Fellowship of the Ring",
            "genre": "Fantasy, Adventure",
            "overview": "A meek Hobbit from the Shire and eight companions set out on a journey to destroy the powerful One Ring and save Middle-earth from the Dark Lord Sauron.",
            "keywords": "one ring, hobbit, elves, dwarfs, wizards, dark lord, fellowship",
            "cast": "Elijah Wood, Ian McKellen, Orlando Bloom, Viggo Mortensen",
            "director": "Peter Jackson",
            "release_year": 2001,
            "rating": 8.8
        },
        {
            "movie_id": 32,
            "title": "The Lord of the Rings: The Two Towers",
            "genre": "Fantasy, Adventure",
            "overview": "While Frodo and Sam edge closer to Mordor with the help of the shifty Gollum, the divided fellowship makes a stand against Sauron's new ally, Saruman, and his hordes of Isengard.",
            "keywords": "battle, gollum, rings, fantasy world, alliance, siege",
            "cast": "Elijah Wood, Ian McKellen, Viggo Mortensen, Orlando Bloom",
            "director": "Peter Jackson",
            "release_year": 2002,
            "rating": 8.7
        },
        {
            "movie_id": 33,
            "title": "The Lord of the Rings: The Return of the King",
            "genre": "Fantasy, Adventure",
            "overview": "Gandalf and Aragorn lead the World of Men against Sauron's army to draw his gaze from Frodo and Sam as they approach Mount Doom with the One Ring.",
            "keywords": "volcano, final battle, king, coronation, ring, victory",
            "cast": "Elijah Wood, Viggo Mortensen, Ian McKellen, Orlando Bloom",
            "director": "Peter Jackson",
            "release_year": 2003,
            "rating": 9.0
        },
        {
            "movie_id": 34,
            "title": "Harry Potter and the Sorcerer's Stone",
            "genre": "Fantasy, Adventure, Family",
            "overview": "An orphaned boy enrolls in a school of wizardry, where he learns the truth about himself, his family and the terrible evil that haunts the magical world.",
            "keywords": "wizard, magic school, orphan, friendship, dark wizard, magical creatures",
            "cast": "Daniel Radcliffe, Rupert Grint, Emma Watson, Richard Harris",
            "director": "Chris Columbus",
            "release_year": 2001,
            "rating": 7.6
        },
        {
            "movie_id": 35,
            "title": "Harry Potter and the Prisoner of Azkaban",
            "genre": "Fantasy, Adventure, Mystery",
            "overview": "Harry Potter, Ron and Hermione return to Hogwarts School of Witchcraft and Wizardry for their third year of study, where they delve into the mystery surrounding an escaped prisoner who poses a dangerous threat to the young wizard.",
            "keywords": "time travel, escaped prisoner, werewolf, godfather, magic, dark fantasy",
            "cast": "Daniel Radcliffe, Rupert Grint, Emma Watson, Gary Oldman",
            "director": "Alfonso Cuarón",
            "release_year": 2004,
            "rating": 7.9
        },
        {
            "movie_id": 36,
            "title": "Spirited Away",
            "genre": "Fantasy, Animation, Family",
            "overview": "During her family's move to the suburbs, a sullen 10-year-old girl wanders into a world ruled by gods, witches, and spirits, and where humans are changed into beasts.",
            "keywords": "spirits, witch, bathhouse, curse, dragon, japanese mythology",
            "cast": "Rumi Hiiragi, Miyu Irino, Mari Natsuki, Takashi Naitô",
            "director": "Hayao Miyazaki",
            "release_year": 2001,
            "rating": 8.6
        },
        {
            "movie_id": 37,
            "title": "My Neighbor Totoro",
            "genre": "Fantasy, Animation, Family",
            "overview": "When two young girls move to the country to be near their ailing mother, they have adventures with the wondrous forest spirits who live nearby.",
            "keywords": "forest spirits, giant creature, rural life, childhood, fantasy, friendship",
            "cast": "Noriko Hidaka, Chika Sakamoto, Shigesato Itoi, Sumi Shimamoto",
            "director": "Hayao Miyazaki",
            "release_year": 1988,
            "rating": 8.2
        },
        {
            "movie_id": 38,
            "title": "Chronicles of Narnia: The Lion, the Witch and the Wardrobe",
            "genre": "Fantasy, Adventure, Family",
            "overview": "Four kids travel through a wardrobe to the land of Narnia and learn of their destiny to free it with the guidance of a mystical lion.",
            "keywords": "talking animals, white witch, wardrobe, prophecy, magical world, lion",
            "cast": "Tilda Swinton, Georgie Henley, William Moseley, Skandar Keynes",
            "director": "Andrew Adamson",
            "release_year": 2005,
            "rating": 6.9
        },
        {
            "movie_id": 39,
            "title": "Pan's Labyrinth",
            "genre": "Fantasy, Drama, War",
            "overview": "In the Falangist Spain of 1944, the young stepdaughter of a sadistic army officer escapes into a eerie but captivating fantasy world.",
            "keywords": "dark fantasy, labyrinth, faun, fairy tale, spanish civil war, tasks",
            "cast": "Ivana Baquero, Sergi López, Maribel Verdú, Doug Jones",
            "director": "Guillermo del Toro",
            "release_year": 2006,
            "rating": 8.2
        },
        {
            "movie_id": 40,
            "title": "The Hobbit: An Unexpected Journey",
            "genre": "Fantasy, Adventure",
            "overview": "A reluctant Hobbit, Bilbo Baggins, sets out to the Lonely Mountain with a spirited group of dwarves to reclaim their mountain home - and the gold within it - from the dragon Smaug.",
            "keywords": "dwarves, hobbit, dragon, wizard, treasure, middle-earth",
            "cast": "Martin Freeman, Ian McKellen, Richard Armitage, Ken Stott",
            "director": "Peter Jackson",
            "release_year": 2012,
            "rating": 7.8
        },
        # Drama / Classics
        {
            "movie_id": 41,
            "title": "The Shawshank Redemption",
            "genre": "Drama",
            "overview": "Over the course of several years, two convicts form a friendship, seeking consolation and, eventually, redemption through basic compassion.",
            "keywords": "prison escape, friendship, hope, corruption, wrongful conviction, redemption",
            "cast": "Tim Robbins, Morgan Freeman, Bob Gunton, William Sadler",
            "director": "Frank Darabont",
            "release_year": 1994,
            "rating": 9.3
        },
        {
            "movie_id": 42,
            "title": "The Godfather",
            "genre": "Drama, Crime",
            "overview": "The aging patriarch of an organized crime dynasty in postwar New York City transfers control of his clandestine empire to his reluctant youngest son.",
            "keywords": "mafia, organized crime, family loyalty, godfather, betrayal, empire",
            "cast": "Marlon Brando, Al Pacino, James Caan, Diane Keaton",
            "director": "Francis Ford Coppola",
            "release_year": 1972,
            "rating": 9.2
        },
        {
            "movie_id": 43,
            "title": "The Godfather: Part II",
            "genre": "Drama, Crime",
            "overview": "The early life and career of Vito Corleone in 1920s New York City is portrayed, while his son, Michael, expands and tightens his grip on the family syndicate.",
            "keywords": "sequel, crime family, prequel, mafia, betrayal, expansion",
            "cast": "Al Pacino, Robert De Niro, Robert Duvall, Diane Keaton",
            "director": "Francis Ford Coppola",
            "release_year": 1974,
            "rating": 9.0
        },
        {
            "movie_id": 44,
            "title": "Forrest Gump",
            "genre": "Drama, Romance, Comedy",
            "overview": "The history of the United States from the 1950s to the '70s unfolds from the perspective of an Alabama man with an IQ of 75, who yearns to be reunited with his childhood sweetheart.",
            "keywords": "vietnam war, ping pong, simpleton, run, childhood sweetheart, history",
            "cast": "Tom Hanks, Robin Wright, Gary Sinise, Sally Field",
            "director": "Robert Zemeckis",
            "release_year": 1994,
            "rating": 8.8
        },
        {
            "movie_id": 45,
            "title": "Pulp Fiction",
            "genre": "Drama, Crime",
            "overview": "The lives of two mob hitmen, a boxer, a gangster and his wife, and a pair of diner bandits intertwine in four tales of violence and redemption.",
            "keywords": "hitmen, drug overdose, boxer, briefcase, non-linear timeline, mafia",
            "cast": "John Travolta, Uma Thurman, Samuel L. Jackson, Bruce Willis",
            "director": "Quentin Tarantino",
            "release_year": 1994,
            "rating": 8.9
        },
        {
            "movie_id": 46,
            "title": "Schindler's List",
            "genre": "Drama, History, War",
            "overview": "In German-occupied Poland during World War II, industrialist Oskar Schindler gradually becomes concerned for his Jewish workforce after witnessing their persecution by the Nazis.",
            "keywords": "holocaust, concentration camp, savior, jewish history, world war ii, black and white",
            "cast": "Liam Neeson, Ralph Fiennes, Ben Kingsley, Caroline Goodall",
            "director": "Steven Spielberg",
            "release_year": 1993,
            "rating": 9.0
        },
        {
            "movie_id": 47,
            "title": "Fight Club",
            "genre": "Drama",
            "overview": "An insomniac office worker and a devil-may-care soapmaker form an underground fight club that evolves into much more.",
            "keywords": "alter ego, insomnia, soap maker, anarchy, consumerism, twist ending",
            "cast": "Brad Pitt, Edward Norton, Meat Loaf, Helena Bonham Carter",
            "director": "David Fincher",
            "release_year": 1999,
            "rating": 8.8
        },
        {
            "movie_id": 48,
            "title": "Good Will Hunting",
            "genre": "Drama, Romance",
            "overview": "Will Hunting, a janitor at M.I.T., has a gift for mathematics, but needs help from a psychologist in order to find direction in his life.",
            "keywords": "genius, mathematics, janitor, therapy, friendship, boston",
            "cast": "Robin Williams, Matt Damon, Ben Affleck, Stellan Skarsgård",
            "director": "Gus Van Sant",
            "release_year": 1997,
            "rating": 8.3
        },
        {
            "movie_id": 49,
            "title": "The Truman Show",
            "genre": "Drama, Comedy",
            "overview": "An insurance salesman discovers his whole life is actually a reality TV show.",
            "keywords": "reality tv, surveillance, dome, simulated world, boat escape, paranoia",
            "cast": "Jim Carrey, Laura Linney, Ed Harris, Noah Emmerich",
            "director": "Peter Weir",
            "release_year": 1998,
            "rating": 8.2
        },
        {
            "movie_id": 50,
            "title": "Whiplash",
            "genre": "Drama, Music",
            "overview": "A promising young drummer enrolls at a cut-throat music conservatory where his dreams of greatness are mentored by an instructor who will stop at nothing to realize a student's potential.",
            "keywords": "jazz band, drummer, abusive teacher, obsession, perfection, competition",
            "cast": "Miles Teller, J.K. Simmons, Paul Reiser, Melissa Benoist",
            "director": "Damien Chazelle",
            "release_year": 2014,
            "rating": 8.5
        },
        # Romance / Musical
        {
            "movie_id": 51,
            "title": "Titanic",
            "genre": "Romance, Drama",
            "overview": "A seventeen-year-old aristocrat falls in love with a kind but poor artist aboard the luxurious, ill-fated R.M.S. Titanic.",
            "keywords": "shipwreck, iceberg, rich girl poor boy, forbidden love, tragedy, ocean liner",
            "cast": "Leonardo DiCaprio, Kate Winslet, Billy Zane, Kathy Bates",
            "director": "James Cameron",
            "release_year": 1997,
            "rating": 7.9
        },
        {
            "movie_id": 52,
            "title": "La La Land",
            "genre": "Romance, Musical, Drama",
            "overview": "While navigating their careers in Los Angeles, a pianist and an actress fall in love while attempting to reconcile their aspirations for the future.",
            "keywords": "jazz, actress, Hollywood, musical, dreams, love story",
            "cast": "Ryan Gosling, Emma Stone, Rosemarie DeWitt, J.K. Simmons",
            "director": "Damien Chazelle",
            "release_year": 2016,
            "rating": 8.0
        },
        {
            "movie_id": 53,
            "title": "The Notebook",
            "genre": "Romance, Drama",
            "overview": "A poor and passionate young man falls in love with a rich young woman, giving her a sense of freedom, but they are soon separated because of their social differences.",
            "keywords": "nursing home, journal, summer love, separation, dementia, rich girl poor boy",
            "cast": "Ryan Gosling, Rachel McAdams, Gena Rowlands, James Garner",
            "director": "Nick Cassavetes",
            "release_year": 2004,
            "rating": 7.8
        },
        {
            "movie_id": 54,
            "title": "Pride and Prejudice",
            "genre": "Romance, Drama",
            "overview": "Sparks fly when spirited Elizabeth Bennet meets single, rich, and proud Mr. Darcy. But Mr. Darcy reluctantly finds himself falling in love with a woman beneath his class.",
            "keywords": "19th century, class divide, social expectations, sisters, pride, prejudice",
            "cast": "Keira Knightley, Matthew Macfadyen, Brenda Blethyn, Donald Sutherland",
            "director": "Joe Wright",
            "release_year": 2005,
            "rating": 7.8
        },
        {
            "movie_id": 55,
            "title": "The Fault in Our Stars",
            "genre": "Romance, Drama",
            "overview": "Two teenage cancer patients begin a life-affirming journey to visit a reclusive author in Amsterdam.",
            "keywords": "cancer support group, illness, amsterdam, author, tragedy, young adult",
            "cast": "Shailene Woodley, Ansel Elgort, Nat Wolff, Laura Dern",
            "director": "Josh Boone",
            "release_year": 2014,
            "rating": 7.7
        },
        {
            "movie_id": 56,
            "title": "A Star Is Born",
            "genre": "Romance, Drama, Music",
            "overview": "A musician helps a young singer find fame, even as age and alcoholism send his own career into a downward spiral.",
            "keywords": "singer, concert, fame, addiction, tragedy, love story",
            "cast": "Bradley Cooper, Lady Gaga, Sam Elliott, Andrew Dice Clay",
            "director": "Bradley Cooper",
            "release_year": 2018,
            "rating": 7.6
        },
        {
            "movie_id": 57,
            "title": "Before Sunrise",
            "genre": "Romance, Drama",
            "overview": "A young man and woman meet on a train in Europe, and wind up spending one evening together in Vienna. However, both know that this will probably be their only night together.",
            "keywords": "vienna, walking and talking, connection, train ride, limited time, romance",
            "cast": "Ethan Hawke, Julie Delpy, Andrea Eckert, Hanno Pöschl",
            "director": "Richard Linklater",
            "release_year": 1995,
            "rating": 8.1
        },
        {
            "movie_id": 58,
            "title": "Before Sunset",
            "genre": "Romance, Drama",
            "overview": "Nine years after two strangers met on a train and spent one night in Vienna, they cross paths again in Paris.",
            "keywords": "paris, reunion, walking and talking, second chance, real-time, romance",
            "cast": "Ethan Hawke, Julie Delpy, Vernon Dobtcheff, Louise-Laure Mariani",
            "director": "Richard Linklater",
            "release_year": 2004,
            "rating": 8.1
        },
        {
            "movie_id": 59,
            "title": "About Time",
            "genre": "Romance, Drama, Sci-Fi",
            "overview": "At the age of 21, Tim discovers he can travel in time and change what happens and has happened in his own life. His decision to make his world a better place by getting a girlfriend turns out to be trickier than you might think.",
            "keywords": "time travel, family bond, marriage, father-son, life lessons, romance",
            "cast": "Domhnall Gleeson, Rachel McAdams, Bill Nighy, Lydia Wilson",
            "director": "Richard Curtis",
            "release_year": 2013,
            "rating": 7.8
        },
        {
            "movie_id": 60,
            "title": "Eternal Sunshine of the Spotless Mind",
            "genre": "Romance, Sci-Fi, Drama",
            "overview": "When their relationship turns sour, a couple undergoes a medical procedure to have each other erased from their memories.",
            "keywords": "memory erasure, subconscious, broken relationship, eccentricity, romance, puzzle",
            "cast": "Jim Carrey, Kate Winslet, Kirsten Dunst, Mark Ruffalo",
            "director": "Michel Gondry",
            "release_year": 2004,
            "rating": 8.3
        },
        # Thriller / Mystery / Crime
        {
            "movie_id": 61,
            "title": "Se7en",
            "genre": "Thriller, Mystery, Crime",
            "overview": "Two detectives, a rookie and a veteran, hunt a serial killer who uses the seven deadly sins as his motives.",
            "keywords": "serial killer, seven deadly sins, detectives, rain, twist ending, dark thriller",
            "cast": "Brad Pitt, Morgan Freeman, Kevin Spacey, Gwyneth Paltrow",
            "director": "David Fincher",
            "release_year": 1995,
            "rating": 8.6
        },
        {
            "movie_id": 62,
            "title": "Shutter Island",
            "genre": "Thriller, Mystery, Drama",
            "overview": "In 1954, a U.S. Marshal investigates the disappearance of a murderer who escaped from a hospital for the criminally insane.",
            "keywords": "mental asylum, island, lighthouse, conspiracy, tragedy, twist ending",
            "cast": "Leonardo DiCaprio, Mark Ruffalo, Ben Kingsley, Max von Sydow",
            "director": "Martin Scorsese",
            "release_year": 2010,
            "rating": 8.2
        },
        {
            "movie_id": 63,
            "title": "The Silence of the Lambs",
            "genre": "Thriller, Mystery, Crime",
            "overview": "A young F.B.I. cadet must receive the help of an incarcerated and manipulative cannibal killer to help catch another serial killer, a madman who skins his victims.",
            "keywords": "cannibalism, serial killer, fbi cadet, mental games, moths, dungeon",
            "cast": "Jodie Foster, Anthony Hopkins, Lawrence A. Bonney, Kasi Lemmons",
            "director": "Jonathan Demme",
            "release_year": 1991,
            "rating": 8.6
        },
        {
            "movie_id": 64,
            "title": "Gone Girl",
            "genre": "Thriller, Mystery, Drama",
            "overview": "With his wife's disappearance having become the focus of an intense media circus, a man sees the spotlight turned on him when it's suspected he may not be innocent.",
            "keywords": "missing wife, toxic marriage, media frenzy, diary, framing, twist",
            "cast": "Ben Affleck, Rosamund Pike, Neil Patrick Harris, Tyler Perry",
            "director": "David Fincher",
            "release_year": 2014,
            "rating": 8.1
        },
        {
            "movie_id": 65,
            "title": "Knives Out",
            "genre": "Thriller, Mystery, Comedy",
            "overview": "A detective investigates the death of a patriarch of an eccentric, combative family.",
            "keywords": "whodunit, detective, mansion, inheritance, eccentric family, suicide or murder",
            "cast": "Daniel Craig, Chris Evans, Ana de Armas, Jamie Lee Curtis",
            "director": "Rian Johnson",
            "release_year": 2019,
            "rating": 7.9
        },
        {
            "movie_id": 66,
            "title": "Zodiac",
            "genre": "Thriller, Mystery, Crime",
            "overview": "Between 1968 and 1983, a San Francisco cartoonist becomes an amateur detective obsessed with tracking down the Zodiac Killer, an unidentified outlaw who terrorizes the Northern California area with a public killing spree.",
            "keywords": "serial killer, cipher, newspaper, obsession, detective, real life mystery",
            "cast": "Jake Gyllenhaal, Robert Downey Jr., Mark Ruffalo, Anthony Edwards",
            "director": "David Fincher",
            "release_year": 2007,
            "rating": 7.7
        },
        {
            "movie_id": 67,
            "title": "Prisoners",
            "genre": "Thriller, Mystery, Drama",
            "overview": "When Keller Dover's daughter and her friend go missing, he takes matters into his own hands as the police pursue multiple leads and the pressure mounts.",
            "keywords": "abduction, vigilante justice, puzzle, detective, maze, dark secrets",
            "cast": "Hugh Jackman, Jake Gyllenhaal, Viola Davis, Maria Bello",
            "director": "Denis Villeneuve",
            "release_year": 2013,
            "rating": 8.1
        },
        {
            "movie_id": 68,
            "title": "The Usual Suspects",
            "genre": "Thriller, Mystery, Crime",
            "overview": "A sole survivor tells of the twisty events leading up to a horrific gun battle on a boat, which began when five criminals met at a seemingly random police lineup.",
            "keywords": "interrogation, mastermind, legendary criminal, heist, lineup, twist ending",
            "cast": "Kevin Spacey, Gabriel Byrne, Chazz Palminteri, Stephen Baldwin",
            "director": "Bryan Singer",
            "release_year": 1995,
            "rating": 8.5
        },
        {
            "movie_id": 69,
            "title": "The Departed",
            "genre": "Thriller, Crime, Drama",
            "overview": "An undercover cop and a mole in the police attempt to identify each other while infiltrating an Irish gang in South Boston.",
            "keywords": "undercover cop, mole, mafia, boston, betrayal, wiretap",
            "cast": "Leonardo DiCaprio, Matt Damon, Jack Nicholson, Mark Wahlberg",
            "director": "Martin Scorsese",
            "release_year": 2006,
            "rating": 8.5
        },
        {
            "movie_id": 70,
            "title": "Heat",
            "genre": "Action, Crime, Thriller",
            "overview": "A group of professional bank robbers start to feel the heat from police when they unknowingly leave a clue at their latest heist.",
            "keywords": "bank robbery, cat and mouse, shootout, detective, professional criminals",
            "cast": "Al Pacino, Robert De Niro, Val Kilmer, Jon Voight",
            "director": "Michael Mann",
            "release_year": 1995,
            "rating": 8.3
        },
        # Comedy / Family / Drama
        {
            "movie_id": 71,
            "title": "The Hangover",
            "genre": "Comedy",
            "overview": "Three buddies wake up from a bachelor party in Las Vegas with no memory of the previous night and the bachelor missing. They make their way around the city in order to find their friend before his wedding.",
            "keywords": "las vegas, bachelor party, memory loss, tiger, wedding, missing person",
            "cast": "Bradley Cooper, Ed Helms, Zach Galifianakis, Justin Bartha",
            "director": "Todd Phillips",
            "release_year": 2009,
            "rating": 7.7
        },
        {
            "movie_id": 72,
            "title": "Superbad",
            "genre": "Comedy",
            "overview": "Two co-dependent high school seniors are forced to deal with separation anxiety after their plan to stage a booze-soaked party goes awry.",
            "keywords": "high school, fake ID, alcohol, party, police officers, friendship",
            "cast": "Jonah Hill, Michael Cera, Christopher Mintz-Plasse, Bill Hader",
            "director": "Greg Mottola",
            "release_year": 2007,
            "rating": 7.6
        },
        {
            "movie_id": 73,
            "title": "Toy Story",
            "genre": "Comedy, Animation, Family",
            "overview": "A cowboy doll is profoundly threatened and jealous when a new spaceman figure supplants him as top toy in a boy's room.",
            "keywords": "toys come to life, rivalry, astronaut, cowboy, friendship, moving day",
            "cast": "Tom Hanks, Tim Allen, Don Rickles, Jim Varney",
            "director": "John Lasseter",
            "release_year": 1995,
            "rating": 8.3
        },
        {
            "movie_id": 74,
            "title": "Finding Nemo",
            "genre": "Adventure, Animation, Family",
            "overview": "After his son is captured in the Great Barrier Reef and taken to Sydney, a timid clownfish embarks on a journey to bring him home.",
            "keywords": "ocean search, dentist office, sharks, memory loss fish, turtle, father-son",
            "cast": "Albert Brooks, Ellen DeGeneres, Alexander Gould, Willem Dafoe",
            "director": "Andrew Stanton",
            "release_year": 2003,
            "rating": 8.2
        },
        {
            "movie_id": 75,
            "title": "Monsters, Inc.",
            "genre": "Comedy, Animation, Family",
            "overview": "In order to power the city, monsters have to scare children so that they scream. However, the monsters are actually terrified of the children.",
            "keywords": "monsters, electricity from screams, little girl, closet door, factory, friendship",
            "cast": "John Goodman, Billy Crystal, Mary Gibbs, Steve Buscemi",
            "director": "Pete Docter",
            "release_year": 2001,
            "rating": 8.1
        },
        {
            "movie_id": 76,
            "title": "Home Alone",
            "genre": "Comedy, Family",
            "overview": "An eight-year-old troublemaker must protect his house from a pair of burglars when he is accidentally left home alone by his family during Christmas vacation.",
            "keywords": "left behind, booby traps, burglars, christmas, house defense, family",
            "cast": "Macaulay Culkin, Joe Pesci, Daniel Stern, John Heard",
            "director": "Chris Columbus",
            "release_year": 1990,
            "rating": 7.7
        },
        {
            "movie_id": 77,
            "title": "Mean Girls",
            "genre": "Comedy",
            "overview": "Cady Heron is a hit with The Plastics, the A-list girl clique at her new school, until she makes the mistake of falling for Aaron Samuels, the ex-boyfriend of alpha Plastic Regina George.",
            "keywords": "high school, female rivalry, clique, burn book, teen popularity, gossip",
            "cast": "Lindsay Lohan, Rachel McAdams, Tina Fey, Amanda Seyfried",
            "director": "Mark Waters",
            "release_year": 2004,
            "rating": 7.1
        },
        {
            "movie_id": 78,
            "title": "Groundhog Day",
            "genre": "Comedy, Fantasy, Romance",
            "overview": "A narcissistic, self-centered weather reporter finds himself in a time loop on Groundhog Day, and the day keeps repeating until he gets it right.",
            "keywords": "time loop, narcissism, repetition, weather reporter, small town, self-improvement",
            "cast": "Bill Murray, Andie MacDowell, Chris Elliott, Stephen Tobolowsky",
            "director": "Harold Ramis",
            "release_year": 1993,
            "rating": 8.0
        },
        {
            "movie_id": 79,
            "title": "The Grand Budapest Hotel",
            "genre": "Comedy, Drama",
            "overview": "A writer relates his adventures at a renowned European resort hotel between the first and second World Wars with a concierge who is wrongly framed for murder.",
            "keywords": "hotel concierge, painting theft, jailbreak, framing, eccentric characters, style",
            "cast": "Ralph Fiennes, F. Murray Abraham, Mathieu Amalric, Adrien Brody",
            "director": "Wes Anderson",
            "release_year": 2014,
            "rating": 8.1
        },
        {
            "movie_id": 80,
            "title": "Up",
            "genre": "Adventure, Animation, Family",
            "overview": "Seventy-eight year old Carl Fredricksen travels to Paradise Falls in his house equipped with balloons, inadvertently taking a young stowaway.",
            "keywords": "flying house, balloons, wilderness explorer, talking dogs, dream travel, friendship",
            "cast": "Edward Asner, Jordan Nagai, John Ratzenberger, Christopher Plummer",
            "director": "Pete Docter",
            "release_year": 2009,
            "rating": 8.3
        },
        # Horror / Supernatural / Thriller
        {
            "movie_id": 81,
            "title": "The Conjuring",
            "genre": "Horror, Mystery, Thriller",
            "overview": "Paranormal investigators Ed and Lorraine Warren work to help a family terrorized by a dark presence in their farmhouse.",
            "keywords": "paranormal investigation, haunted house, exorcism, demon, farmhouse, true story",
            "cast": "Vera Farmiga, Patrick Wilson, Lili Taylor, Ron Livingston",
            "director": "James Wan",
            "release_year": 2013,
            "rating": 7.5
        },
        {
            "movie_id": 82,
            "title": "Get Out",
            "genre": "Horror, Mystery, Thriller",
            "overview": "A young African-American visits his white girlfriend's parents for the weekend, where his simmering uneasiness about their reception eventually reaches a boiling point.",
            "keywords": "racism, hypnosis, family secrets, abduction, survival, horror",
            "cast": "Daniel Kaluuya, Allison Williams, Bradley Whitford, Catherine Keener",
            "director": "Jordan Peele",
            "release_year": 2017,
            "rating": 7.7
        },
        {
            "movie_id": 83,
            "title": "A Quiet Place",
            "genre": "Horror, Sci-Fi, Drama",
            "overview": "In a post-apocalyptic world, a family is forced to live in silence while hiding from monsters with ultra-sensitive hearing.",
            "keywords": "silence, blind monsters, sound, survival, family bond, post-apocalypse",
            "cast": "Emily Blunt, John Krasinski, Millicent Simmonds, Noah Jupe",
            "director": "John Krasinski",
            "release_year": 2018,
            "rating": 7.5
        },
        {
            "movie_id": 84,
            "title": "It",
            "genre": "Horror, Mystery",
            "overview": "In the summer of 1989, a group of bullied kids band together to destroy a shape-shifting monster, which disguises itself as a clown and preys on the children of their small Maine town.",
            "keywords": "clown, shape-shifter, childhood fears, sewer, friendship, stephen king",
            "cast": "Bill Skarsgård, Jaeden Martell, Finn Wolfhard, Sophia Lillis",
            "director": "Andy Muschietti",
            "release_year": 2017,
            "rating": 7.3
        },
        {
            "movie_id": 85,
            "title": "The Shining",
            "genre": "Horror, Drama",
            "overview": "A family heads to an isolated hotel for the winter where a sinister presence influences the father into violence, while his psychic son sees horrific forebodings from both past and future.",
            "keywords": "isolated hotel, psychic powers, madness, maze, axe, winter storm",
            "cast": "Jack Nicholson, Shelley Duvall, Danny Lloyd, Scatman Crothers",
            "director": "Stanley Kubrick",
            "release_year": 1980,
            "rating": 8.4
        },
        {
            "movie_id": 86,
            "title": "Psycho",
            "genre": "Horror, Thriller, Mystery",
            "overview": "A Phoenix secretary embezzles $40,000 from her employer's client, goes on the run, and checks into a remote motel run by a young man under the domination of his mother.",
            "keywords": "motel, shower scene, split personality, embezzled money, taxidermy, classic",
            "cast": "Anthony Perkins, Janet Leigh, Vera Miles, John Gavin",
            "director": "Alfred Hitchcock",
            "release_year": 1960,
            "rating": 8.5
        },
        {
            "movie_id": 87,
            "title": "Hereditary",
            "genre": "Horror, Drama, Mystery",
            "overview": "A grieving family is haunted by tragic and disturbing occurrences after the death of their secretive grandmother.",
            "keywords": "cult, family grief, seance, decapitation, psychological horror, demon",
            "cast": "Toni Collette, Milly Shapiro, Alex Wolff, Gabriel Byrne",
            "director": "Ari Aster",
            "release_year": 2018,
            "rating": 7.3
        },
        {
            "movie_id": 88,
            "title": "Insidious",
            "genre": "Horror, Mystery, Thriller",
            "overview": "A family looks to prevent evil spirits from trapping their comatose child in a realm called The Further.",
            "keywords": "comatose boy, astral projection, ghosts, red demon, psychic medium, jump scares",
            "cast": "Patrick Wilson, Rose Byrne, Ty Simpkins, Lin Shaye",
            "director": "James Wan",
            "release_year": 2010,
            "rating": 6.8
        },
        {
            "movie_id": 89,
            "title": "The Sixth Sense",
            "genre": "Horror, Drama, Mystery",
            "overview": "A child psychologist starts treating a young boy who claims he can see and talk to dead people.",
            "keywords": "ghosts, child psychologist, secret, communication, twist ending, fear",
            "cast": "Bruce Willis, Haley Joel Osment, Toni Collette, Olivia Williams",
            "director": "M. Night Shyamalan",
            "release_year": 1999,
            "rating": 8.2
        },
        {
            "movie_id": 90,
            "title": "The Ring",
            "genre": "Horror, Mystery, Thriller",
            "overview": "A journalist must investigate a mysterious videotape which seems to cause the death of anyone in a week of viewing it.",
            "keywords": "videotape, well, phone call, seven days, journalist, curse",
            "cast": "Naomi Watts, Martin Henderson, David Dorfman, Brian Cox",
            "director": "Gore Verbinski",
            "release_year": 2002,
            "rating": 7.1
        },
        # Action / Heist / Sci-Fi
        {
            "movie_id": 91,
            "title": "Ocean's Eleven",
            "genre": "Action, Crime, Thriller",
            "overview": "Danny Ocean and his eleven accomplices plan to rob three Las Vegas casinos simultaneously.",
            "keywords": "las vegas, casino heist, vault, teamwork, clever plan, robbery",
            "cast": "George Clooney, Brad Pitt, Matt Damon, Julia Roberts",
            "director": "Steven Soderbergh",
            "release_year": 2001,
            "rating": 7.7
        },
        {
            "movie_id": 92,
            "title": "Baby Driver",
            "genre": "Action, Crime, Thriller",
            "overview": "After being coerced into working for a crime boss, a young getaway driver finds himself taking part in a heist doomed to fail.",
            "keywords": "getaway driver, tinnitus, music playlist, bank heist, crime boss, romance",
            "cast": "Ansel Elgort, Jon Bernthal, Jon Hamm, Eiza González",
            "director": "Edgar Wright",
            "release_year": 2017,
            "rating": 7.6
        },
        {
            "movie_id": 93,
            "title": "Django Unchained",
            "genre": "Drama, Western",
            "overview": "With the help of a German bounty-hunter, a freed slave sets out to rescue his wife from a brutal Mississippi plantation owner.",
            "keywords": "freed slave, bounty hunter, plantation, revenge, plantation owner, gunfight",
            "cast": "Jamie Foxx, Christoph Waltz, Leonardo DiCaprio, Kerry Washington",
            "director": "Quentin Tarantino",
            "release_year": 2012,
            "rating": 8.4
        },
        {
            "movie_id": 94,
            "title": "Inglourious Basterds",
            "genre": "Drama, War, Action",
            "overview": "In Nazi-occupied France during World War II, a plan to assassinate Nazi leaders by a group of Jewish U.S. soldiers coincides with a theatre owner's vengeful plans for the same.",
            "keywords": "nazis, occupied france, theatre, assassination plot, soldiers, world war ii",
            "cast": "Brad Pitt, Diane Kruger, Eli Roth, Christoph Waltz",
            "director": "Quentin Tarantino",
            "release_year": 2009,
            "rating": 8.3
        },
        {
            "movie_id": 95,
            "title": "Kill Bill: Vol. 1",
            "genre": "Action, Crime, Thriller",
            "overview": "After waking from a four-year coma, a former assassin wreaks vengeance on the team of assassins who betrayed her.",
            "keywords": "bride, sword fight, martial arts, revenge list, coma, assassin squad",
            "cast": "Uma Thurman, David Carradine, Lucy Liu, Vivica A. Fox",
            "director": "Quentin Tarantino",
            "release_year": 2003,
            "rating": 8.2
        },
        {
            "movie_id": 96,
            "title": "The Lion King",
            "genre": "Adventure, Animation, Family",
            "overview": "A young lion prince is cast out of his pride by his cruel uncle, who claims he caused his father's death. He grows up in exile, only to return and claim his throne.",
            "keywords": "savannah, lion cub, betrayal, uncle, throne, hakuna matata",
            "cast": "Matthew Broderick, Jeremy Irons, James Earl Jones, Whoopi Goldberg",
            "director": "Roger Allers",
            "release_year": 1994,
            "rating": 8.5
        },
        {
            "movie_id": 97,
            "title": "Wall-E",
            "genre": "Sci-Fi, Animation, Family",
            "overview": "In the distant future, a small waste-collecting robot inadvertently embarks on a space journey that will ultimately decide the fate of mankind.",
            "keywords": "robot, earth trash, space cruiser, fat humans, plant, love story",
            "cast": "Ben Burtt, Elissa Knight, Jeff Garlin, Fred Willard",
            "director": "Andrew Stanton",
            "release_year": 2008,
            "rating": 8.4
        },
        {
            "movie_id": 98,
            "title": "The Prestige",
            "genre": "Drama, Mystery, Sci-Fi",
            "overview": "After a tragic accident, two stage magicians in 1890s London engage in a battle to create the ultimate illusion while sacrificing everything they have to outwit each other.",
            "keywords": "magician, rivalry, magic trick, diary, tesla, clone",
            "cast": "Hugh Jackman, Christian Bale, Scarlett Johansson, Michael Caine",
            "director": "Christopher Nolan",
            "release_year": 2006,
            "rating": 8.5
        },
        {
            "movie_id": 99,
            "title": "The Social Network",
            "genre": "Drama, Biography",
            "overview": "As Harvard student Mark Zuckerberg creates the social networking site that would become known as Facebook, he is sued by the twins who claimed he stole their idea, and by the co-founder who was later squeezed out.",
            "keywords": "facebook, harvard, lawsuit, friendship betrayal, coding, social media",
            "cast": "Jesse Eisenberg, Andrew Garfield, Justin Timberlake, Armie Hammer",
            "director": "David Fincher",
            "release_year": 2010,
            "rating": 7.8
        },
        {
            "movie_id": 100,
            "title": "Parasite",
            "genre": "Thriller, Drama, Comedy",
            "overview": "Greed and class discrimination threaten the newly formed symbiotic relationship between the wealthy Park family and the destitute Kim clan.",
            "keywords": "class divide, basement, con artists, wealthy family, heavy rain, tragic comedy",
            "cast": "Song Kang-ho, Lee Sun-kyun, Cho Yeo-jeong, Choi Woo-shik",
            "director": "Bong Joon Ho",
            "release_year": 2019,
            "rating": 8.5
        }
    ]
    return pd.DataFrame(movies_data)

def initialize_dataset():
    """Checks if the movies dataset exists, if not, creates it."""
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
    
    if not os.path.exists(CSV_PATH):
        df = generate_default_movies()
        df.to_csv(CSV_PATH, index=False)
        print(f"Created default dataset with {len(df)} movies at {CSV_PATH}")
    else:
        print(f"Dataset already exists at {CSV_PATH}")

def load_data():
    """Loads the dataset and handles missing values by filling them with empty strings."""
    initialize_dataset()
    df = pd.read_csv(CSV_PATH)
    
    # Fill missing values for the combined features
    fill_cols = ['genre', 'overview', 'keywords', 'cast', 'director']
    for col in fill_cols:
        df[col] = df[col].fillna('')
        
    return df

def get_recommendations_by_title(movie_title, num_recommendations=5, genre_filter=None, min_rating=0.0):
    """
    Given a movie title, recommends similar movies based on content features.
    Supports filtering by genre and rating.
    """
    df = load_data()
    
    # Find matching movie title (case-insensitive)
    matches = df[df['title'].str.lower() == movie_title.lower()]
    if matches.empty:
        return None, "Movie not found. Please select another movie."
        
    selected_idx = matches.index[0]
    selected_movie = df.iloc[selected_idx]
    
    # Step 3: Combine features
    # Standard format: genre + overview + keywords + cast + director
    # Let's clean up strings to combine them
    def combine_row_features(row):
        return f"{row['genre']} {row['overview']} {row['keywords']} {row['cast']} {row['director']}"
        
    df['combined_features'] = df.apply(combine_row_features, axis=1)
    
    # Step 4: Convert text into numerical vectors using TF-IDF Vectorizer
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(df['combined_features'])
    
    # Step 5: Calculate similarity
    similarity_matrix = cosine_similarity(tfidf_matrix)
    
    # Get similarity scores for all movies relative to the selected one
    sim_scores = list(enumerate(similarity_matrix[selected_idx]))
    
    # Create a DataFrame of similarity scores mapped to movie_ids
    sim_df = pd.DataFrame(sim_scores, columns=['index', 'similarity_score'])
    sim_df = sim_df.set_index('index')
    
    # Join scores back to our original DataFrame
    result_df = df.copy()
    result_df['similarity_score'] = sim_df['similarity_score']
    
    # Remove the selected movie from the results
    result_df = result_df.drop(selected_idx)
    
    # Apply genre filter if specified
    if genre_filter and genre_filter.strip() and genre_filter.lower() != 'all':
        genre_filter_clean = genre_filter.strip().lower()
        result_df = result_df[result_df['genre'].str.lower().str.contains(genre_filter_clean)]
        
    # Apply minimum rating filter
    result_df = result_df[result_df['rating'] >= min_rating]
    
    # Sort movies according to similarity score
    result_df = result_df.sort_values(by='similarity_score', ascending=False)
    
    # Get top N results
    top_recommendations = result_df.head(num_recommendations)
    
    # Format the recommendations to a list of dicts
    recommendations = []
    for _, row in top_recommendations.iterrows():
        # Convert similarity score to a clean percentage string
        sim_percentage = int(round(row['similarity_score'] * 100))
        recommendations.append({
            'movie_id': int(row['movie_id']),
            'title': row['title'],
            'genre': row['genre'],
            'release_year': int(row['release_year']),
            'rating': float(row['rating']),
            'overview': row['overview'],
            'similarity_percentage': sim_percentage,
            'director': row['director'],
            'cast': row['cast']
        })
        
    return recommendations, None

if __name__ == "__main__":
    # Test execution
    initialize_dataset()
    recs, err = get_recommendations_by_title("Inception", 5)
    if err:
        print(f"Error: {err}")
    else:
        print("Test Recommendations for 'Inception':")
        for r in recs:
            print(f"- {r['title']} ({r['release_year']}) - Similarity: {r['similarity_percentage']}% - Rating: {r['rating']}")
