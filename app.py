from flask import Flask, render_template, request, jsonify, redirect, url_for
import os
import pandas as pd
from recommendation_model import load_data, get_recommendations_by_title

app = Flask(__name__)

# Ensure dataset is loaded and initialized
try:
    df_init = load_data()
    print(f"Flask successfully loaded dataset. Row count: {len(df_init)}")
except Exception as e:
    print(f"Error loading dataset: {e}")

@app.route('/')
def home():
    """Home page route."""
    return render_template('index.html')

@app.route('/recommend')
def recommend():
    """Recommendation form page."""
    df = load_data()
    # Sort movie titles alphabetically for the dropdown selection
    all_titles = sorted(df['title'].tolist())
    
    # Extract unique genres for the filter dropdown
    unique_genres = set()
    for genre_str in df['genre'].tolist():
        # Split by comma and strip whitespace
        genres = [g.strip() for g in genre_str.split(',') if g.strip()]
        unique_genres.update(genres)
    unique_genres = sorted(list(unique_genres))
    
    return render_template('recommend.html', movie_titles=all_titles, genres=unique_genres)

@app.route('/api/recommend', methods=['GET'])
def api_recommend():
    """API endpoint to process recommendation requests."""
    movie_title = request.args.get('title', '')
    genre_filter = request.args.get('genre', 'All')
    try:
        min_rating = float(request.args.get('rating', '0.0'))
    except ValueError:
        min_rating = 0.0
        
    try:
        num_recommendations = int(request.args.get('count', '5'))
    except ValueError:
        num_recommendations = 5
        
    if not movie_title:
        return jsonify({'success': False, 'message': 'Please provide a movie title.'}), 400
        
    recommendations, error = get_recommendations_by_title(
        movie_title, 
        num_recommendations=num_recommendations, 
        genre_filter=genre_filter, 
        min_rating=min_rating
    )
    
    if error:
        return jsonify({'success': False, 'message': error}), 404
        
    return jsonify({
        'success': True, 
        'recommendations': recommendations
    })

@app.route('/api/search-suggestions', methods=['GET'])
def api_search_suggestions():
    """API endpoint for autocomplete search suggestions."""
    query = request.args.get('q', '').strip().lower()
    if not query:
        return jsonify([])
        
    df = load_data()
    # Filter titles containing query
    matching_titles = df[df['title'].str.lower().str.contains(query)]['title'].head(8).tolist()
    return jsonify(matching_titles)

@app.route('/movies')
def browse_movies():
    """Browse movies page displaying all movies with search, filter, and sort capabilities."""
    df = load_data()
    
    # Retrieve query and filter parameters
    search_query = request.args.get('q', '').strip()
    genre_filter = request.args.get('genre', 'All').strip()
    year_filter = request.args.get('year', 'All').strip()
    sort_by = request.args.get('sort', 'rating_desc').strip()
    
    # Extract unique genres and years for the filtering dropdowns
    unique_genres = set()
    unique_years = set()
    for _, row in df.iterrows():
        genres = [g.strip() for g in str(row['genre']).split(',') if g.strip()]
        unique_genres.update(genres)
        if pd.notna(row['release_year']):
            unique_years.add(int(row['release_year']))
            
    unique_genres = sorted(list(unique_genres))
    unique_years = sorted(list(unique_years), reverse=True)
    
    # Apply search filter
    filtered_df = df.copy()
    if search_query:
        filtered_df = filtered_df[filtered_df['title'].str.lower().str.contains(search_query.lower())]
        
    # Apply genre filter
    if genre_filter and genre_filter != 'All':
        filtered_df = filtered_df[filtered_df['genre'].str.lower().str.contains(genre_filter.lower())]
        
    # Apply year filter
    if year_filter and year_filter != 'All':
        try:
            filtered_df = filtered_df[filtered_df['release_year'] == int(year_filter)]
        except ValueError:
            pass
            
    # Apply sorting
    if sort_by == 'rating_desc':
        filtered_df = filtered_df.sort_values(by='rating', ascending=False)
    elif sort_by == 'title_asc':
        filtered_df = filtered_df.sort_values(by='title', ascending=True)
    elif sort_by == 'title_desc':
        filtered_df = filtered_df.sort_values(by='title', ascending=False)
    elif sort_by == 'year_desc':
        filtered_df = filtered_df.sort_values(by='release_year', ascending=False)
    elif sort_by == 'year_asc':
        filtered_df = filtered_df.sort_values(by='release_year', ascending=True)
        
    # Convert to dictionary lists
    movies_list = filtered_df.to_dict(orient='records')
    
    return render_template(
        'movies.html', 
        movies=movies_list, 
        genres=unique_genres, 
        years=unique_years,
        selected_genre=genre_filter,
        selected_year=year_filter,
        selected_sort=sort_by,
        search_query=search_query
    )

@app.route('/movie/<int:movie_id>')
def movie_details(movie_id):
    """Detailed information page for a specific movie, along with similar recommendations."""
    df = load_data()
    
    # Retrieve the movie details
    movie_row = df[df['movie_id'] == movie_id]
    if movie_row.empty:
        # Redirect if movie is not found to avoid generic error pages
        return redirect(url_for('browse_movies'))
        
    movie = movie_row.iloc[0].to_dict()
    
    # Get 5 recommendations for this movie's title
    recommendations, _ = get_recommendations_by_title(movie['title'], num_recommendations=5)
    if not recommendations:
        recommendations = []
        
    # Clean keywords list for UI tags
    keywords_list = [kw.strip() for kw in str(movie['keywords']).split(',') if kw.strip()]
    cast_list = [c.strip() for c in str(movie['cast']).split(',') if c.strip()]
    
    return render_template(
        'movie_details.html', 
        movie=movie, 
        recommendations=recommendations,
        keywords=keywords_list,
        cast=cast_list
    )

@app.route('/about')
def about():
    """About project page."""
    return render_template('about.html')

if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000)
