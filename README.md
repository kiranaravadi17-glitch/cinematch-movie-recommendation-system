# CineMatch – Movie Recommendation System

CineMatch is a complete, fully functional, beginner-friendly movie recommendation system that suggests movies based on content similarity. It combines a Python Flask backend, a content-based filtering machine learning algorithm (TF-IDF + Cosine Similarity), and a modern, glassmorphic dark-themed user interface.

This project is ready to run and ideal to showcase as a personal project or an internship task.

---

## 🚀 Main Features

- **Home Page**: A beautiful dark cinema theme with gradient text, smooth animations, and clear call-to-actions.
- **Movie Recommendation Page**:
  - Interactive search bar with dynamic autocomplete suggestions as you type.
  - Custom filters (genre, minimum rating, and recommendation counts of 5, 10, or 15).
  - Clean AJAX recommendations loading spinner.
  - Display similarity percentages (e.g. "95% similarity match").
  - Persistent recently searched movies saved in browser `localStorage`.
- **Browse Movies Page**: View the entire database with options to search by title, filter by genre, filter by release year, and sort by rating or alphabetically.
- **Movie Details Page**: Review detailed information including cast tags, keywords, and a "You May Also Like" similar movie carousel section.
- **About Page**: Clean educational page detailing the tech stack, library imports, and how TF-IDF vectorization works.
- **Dynamic Theming**: Support for smooth Dark/Light mode toggle caching user choice inside localStorage.
- **Robust Fallbacks**: CSS-only custom gradient poster fallbacks if actual image assets are not loaded.

---

## 🛠️ Technologies Used

### Backend & Machine Learning
- **Python**: Core programming language.
- **Flask**: Lightweight web framework.
- **Pandas & NumPy**: For loading, formatting, and cleaning the tabular movies dataset.
- **Scikit-learn**: For numerical conversion (`TfidfVectorizer`) and mathematical similarity pairing (`cosine_similarity`).

### Frontend & Styling
- **HTML5 & CSS3**: Modern semantic structure and custom glassmorphism components.
- **JavaScript (ES6)**: Autocomplete, local storage, mobile hamburger navbar, and AJAX fetching.
- **FontAwesome (CDN)**: Modern cinematic and UI iconography.

---

## 📂 Project Folder Structure

```text
cinematch-recommendation-system/
│
├── app.py                     # Flask Web Application & Router
├── recommendation_model.py    # ML core (TF-IDF, Cosine Similarity, data loader, seed generator)
├── requirements.txt           # Python dependency file
├── README.md                  # System Documentation & Run Guide
│
├── data/
│   └── movies.csv             # Target movies dataset (automatically generated on first boot)
│
├── templates/
│   ├── index.html             # Home page UI
│   ├── recommend.html         # Search & Recommendation form page
│   ├── movies.html            # Browse all movies page
│   ├── movie_details.html     # Movie specs & similar recommendations UI
│   └── about.html             # Technical stack information UI
│
└── static/
    ├── css/
    │   └── style.css          # Customized glassmorphism design (Dark & Light theme styles)
    ├── js/
    │   └── script.js          # Client-side dynamic functions, autocomplete, and localStorage
    └── images/                # Images assets folder (unused by default; falls back to CSS artwork)
```

---

## 🧠 How the Machine Learning Model Works

1. **Dataset Loading**: Reads the `movies.csv` file. If the file is not found, a default catalog of 100 popular movies across 6 primary genres (Sci-Fi, Action, Fantasy, Drama, Romance, Horror) is automatically written to seed the directory.
2. **Feature Fusion**: Concatenates text inputs `genre + overview + keywords + cast + director` into a single `combined_features` column per row.
3. **TF-IDF Vectorization**: Fits a Term Frequency-Inverse Document Frequency (TF-IDF) Vectorizer on the text strings, discarding common English stopwords ("the", "is", "a", etc.) and producing numeric vectors representing text weightings.
4. **Similarity Matrix**: Applies Cosine Similarity on the numerical matrices. The resulting matrix scores how close the angles of each pair of vectors are (a score between 0.0 and 1.0).
5. **Recommendation Pipeline**: When a title is requested:
   - Locates the movie in the dataframe.
   - Extracts its row in the similarity matrix.
   - Sorts the scores in descending order.
   - Removes the target movie itself from results.
   - Applies genre and rating filters if specified.
   - Returns the top N most similar matches, outputting similarity percentages (`score * 100`).

---

## ⚙️ Installation & Running the Project

Follow these steps to set up and run the application locally on your machine:

### 1. Open Terminal or PowerShell
Navigate into the project directory:
```bash
cd scratch/cinematch-recommendation-system
```

### 2. Create a Virtual Environment
```bash
python -m venv venv
```

### 3. Activate the Virtual Environment
- **On Windows**:
  ```powershell
  venv\Scripts\activate
  ```
- **On macOS/Linux**:
  ```bash
  source venv/bin/activate
  ```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

### 5. Run the Application
```bash
python app.py
```

### 6. View in Browser
Open your browser and navigate to:
[http://127.0.0.1:5000](http://127.0.0.1:5000)
