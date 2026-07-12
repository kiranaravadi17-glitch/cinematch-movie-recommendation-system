document.addEventListener('DOMContentLoaded', () => {
    // 1. Theme Toggle Logic
    const themeToggleBtn = document.getElementById('themeToggleBtn');
    const themeIcon = themeToggleBtn ? themeToggleBtn.querySelector('i') : null;
    const currentTheme = localStorage.getItem('theme') || 'dark';

    // Apply the saved theme
    document.documentElement.setAttribute('data-theme', currentTheme);
    updateThemeIcon(currentTheme);

    if (themeToggleBtn) {
        themeToggleBtn.addEventListener('click', () => {
            const activeTheme = document.documentElement.getAttribute('data-theme');
            const newTheme = activeTheme === 'dark' ? 'light' : 'dark';
            
            document.documentElement.setAttribute('data-theme', newTheme);
            localStorage.setItem('theme', newTheme);
            updateThemeIcon(newTheme);
        });
    }

    function updateThemeIcon(theme) {
        if (!themeIcon) return;
        if (theme === 'light') {
            themeIcon.className = 'fas fa-moon';
        } else {
            themeIcon.className = 'fas fa-sun';
        }
    }

    // 2. Mobile Menu Toggle
    const mobileMenuBtn = document.getElementById('mobileMenuBtn');
    const navLinks = document.getElementById('navLinks');

    if (mobileMenuBtn && navLinks) {
        mobileMenuBtn.addEventListener('click', () => {
            navLinks.classList.toggle('open');
            const isOpen = navLinks.classList.contains('open');
            mobileMenuBtn.querySelector('i').className = isOpen ? 'fas fa-times' : 'fas fa-bars';
        });
    }

    // 3. Autocomplete Search & Recommendations Form Logic
    const movieInput = document.getElementById('movieInput');
    const suggestionsBox = document.getElementById('suggestionsBox');
    const clearSearchBtn = document.getElementById('clearSearchBtn');
    const recommendForm = document.getElementById('recommendForm');
    const loader = document.getElementById('loader');
    const recommendationsContainer = document.getElementById('recommendationsContainer');
    const emptyState = document.getElementById('emptyState');
    const recentList = document.getElementById('recentList');

    // Autocomplete logic
    if (movieInput) {
        let debounceTimer;
        
        movieInput.addEventListener('input', () => {
            const query = movieInput.value.trim();
            
            // Show/hide clear button
            if (clearSearchBtn) {
                clearSearchBtn.style.display = query ? 'block' : 'none';
            }
            
            clearTimeout(debounceTimer);
            if (!query) {
                closeSuggestions();
                return;
            }

            debounceTimer = setTimeout(() => {
                fetch(`/api/search-suggestions?q=${encodeURIComponent(query)}`)
                    .then(response => response.json())
                    .then(data => {
                        renderSuggestions(data);
                    })
                    .catch(err => console.error('Error fetching search suggestions:', err));
            }, 300);
        });

        // Close suggestions on clicking outside
        document.addEventListener('click', (e) => {
            if (!movieInput.contains(e.target) && !suggestionsBox.contains(e.target)) {
                closeSuggestions();
            }
        });
        
        // Show suggestions on click if not empty
        movieInput.addEventListener('focus', () => {
            const query = movieInput.value.trim();
            if (query) {
                fetch(`/api/search-suggestions?q=${encodeURIComponent(query)}`)
                    .then(response => response.json())
                    .then(data => {
                        renderSuggestions(data);
                    });
            }
        });
    }

    if (clearSearchBtn && movieInput) {
        clearSearchBtn.addEventListener('click', () => {
            movieInput.value = '';
            clearSearchBtn.style.display = 'none';
            closeSuggestions();
            movieInput.focus();
        });
    }

    function renderSuggestions(suggestions) {
        if (!suggestionsBox) return;
        
        if (suggestions.length === 0) {
            closeSuggestions();
            return;
        }

        suggestionsBox.innerHTML = '';
        suggestionsBox.style.display = 'block';

        suggestions.forEach(title => {
            const div = document.createElement('div');
            div.className = 'suggestion-item';
            div.textContent = title;
            div.addEventListener('click', () => {
                movieInput.value = title;
                if (clearSearchBtn) clearSearchBtn.style.display = 'block';
                closeSuggestions();
            });
            suggestionsBox.appendChild(div);
        });
    }

    function closeSuggestions() {
        if (suggestionsBox) {
            suggestionsBox.style.display = 'none';
            suggestionsBox.innerHTML = '';
        }
    }

    // Recent searches management
    const LOCAL_STORAGE_KEY = 'cinematch_recent_searches';

    function getRecentSearches() {
        try {
            return JSON.parse(localStorage.getItem(LOCAL_STORAGE_KEY)) || [];
        } catch {
            return [];
        }
    }

    function addRecentSearch(movieTitle) {
        let searches = getRecentSearches();
        // Remove duplicate if it exists
        searches = searches.filter(item => item.toLowerCase() !== movieTitle.toLowerCase());
        // Put newest at the front
        searches.unshift(movieTitle);
        // Limit to 5
        searches = searches.slice(0, 5);
        localStorage.setItem(LOCAL_STORAGE_KEY, JSON.stringify(searches));
        renderRecentChips();
    }

    function renderRecentChips() {
        if (!recentList) return;
        const searches = getRecentSearches();
        
        if (searches.length === 0) {
            recentList.parentElement.style.display = 'none';
            return;
        }
        
        recentList.parentElement.style.display = 'flex';
        recentList.innerHTML = '';
        
        searches.forEach(title => {
            const chip = document.createElement('span');
            chip.className = 'recent-chip';
            chip.textContent = title;
            chip.addEventListener('click', () => {
                movieInput.value = title;
                if (clearSearchBtn) clearSearchBtn.style.display = 'block';
                // Trigger form submission
                if (recommendForm) {
                    recommendForm.dispatchEvent(new Event('submit', { cancelable: true }));
                }
            });
            recentList.appendChild(chip);
        });
    }

    // Initialize recent search chips on load
    renderRecentChips();

    // 4. Recommendation Form Submission (AJAX)
    if (recommendForm) {
        recommendForm.addEventListener('submit', (e) => {
            e.preventDefault();
            
            const movieTitle = movieInput.value.trim();
            const genre = document.getElementById('genreFilter') ? document.getElementById('genreFilter').value : 'All';
            const rating = document.getElementById('ratingFilter') ? document.getElementById('ratingFilter').value : '0.0';
            const count = document.getElementById('countFilter') ? document.getElementById('countFilter').value : '5';

            if (!movieTitle) {
                alert('Please enter or select a movie title first.');
                return;
            }

            // Show loader, hide results and empty state
            if (loader) loader.style.display = 'flex';
            if (recommendationsContainer) recommendationsContainer.style.display = 'none';
            if (emptyState) emptyState.style.display = 'none';

            // Smooth scroll to loader
            const scrollTarget = loader || recommendationsContainer;
            if (scrollTarget) {
                scrollTarget.scrollIntoView({ behavior: 'smooth', block: 'center' });
            }

            // Call recommendation API
            const apiUrl = `/api/recommend?title=${encodeURIComponent(movieTitle)}&genre=${encodeURIComponent(genre)}&rating=${encodeURIComponent(rating)}&count=${encodeURIComponent(count)}`;
            
            fetch(apiUrl)
                .then(response => response.json())
                .then(data => {
                    // Stop loader
                    if (loader) loader.style.display = 'none';

                    if (data.success && data.recommendations && data.recommendations.length > 0) {
                        // Save in recent search
                        addRecentSearch(movieTitle);
                        // Render recommendations
                        renderRecommendations(data.recommendations);
                    } else {
                        // Show "No recommendations found" or error message
                        showEmptyState(data.message || 'No recommendations found matching your criteria.');
                    }
                })
                .catch(err => {
                    console.error('Error fetching recommendations:', err);
                    if (loader) loader.style.display = 'none';
                    showEmptyState('An unexpected error occurred. Please try again later.');
                });
        });
    }

    function renderRecommendations(movies) {
        if (!recommendationsContainer) return;
        recommendationsContainer.innerHTML = '';
        recommendationsContainer.style.display = 'grid';

        movies.forEach(movie => {
            const card = document.createElement('div');
            card.className = 'movie-card';
            
            // Build the card HTML
            card.innerHTML = `
                <div class="movie-poster-placeholder">
                    <div class="placeholder-header">
                        <span class="placeholder-badge">${movie.genre.split(',')[0]}</span>
                        <span class="placeholder-rating"><i class="fas fa-star"></i> ${movie.rating.toFixed(1)}</span>
                    </div>
                    <div class="placeholder-body">
                        <h4 class="placeholder-title">${movie.title}</h4>
                        <p class="placeholder-genre">${movie.genre}</p>
                    </div>
                </div>
                <div class="movie-card-body">
                    <h4 class="movie-card-title">${movie.title}</h4>
                    <div class="movie-card-meta">
                        <span><i class="fas fa-calendar-alt"></i> ${movie.release_year}</span>
                        <span><i class="fas fa-star" style="color: #eab308;"></i> ${movie.rating.toFixed(1)}/10</span>
                    </div>
                    <p class="movie-card-desc">${movie.overview}</p>
                    <div class="movie-card-similarity">
                        Similarity Score: <span class="similarity-value">${movie.similarity_percentage}%</span>
                    </div>
                    <a href="/movie/${movie.movie_id}" class="btn-primary-custom" style="width: 100%; justify-content: center; font-size: 0.9rem; padding: 0.6rem 1rem;">
                        View Details <i class="fas fa-chevron-right"></i>
                    </a>
                </div>
            `;
            recommendationsContainer.appendChild(card);
        });

        // Smooth scroll to container
        recommendationsContainer.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }

    function showEmptyState(message) {
        if (!emptyState) return;
        const subtitle = emptyState.querySelector('.empty-state-subtitle');
        if (subtitle) subtitle.textContent = message;
        emptyState.style.display = 'flex';
        
        if (recommendationsContainer) {
            recommendationsContainer.style.display = 'none';
        }
    }
});
