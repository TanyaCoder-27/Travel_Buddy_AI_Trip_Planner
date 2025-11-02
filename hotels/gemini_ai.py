import google.generativeai as genai
from django.conf import settings
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError

def discover_models():
    """Return a preferred ordered list of models supporting generateContent for this API key."""
    try:
        models = genai.list_models()
        supported = []
        for m in models:
            methods = getattr(m, "supported_generation_methods", []) or []
            if any(method.lower() == 'generatecontent' for method in methods):
                supported.append(m.name)

        if supported:
            preference = ['1.5-flash', '1.5-pro', '1.0-pro', '2.5-flash']

            def rank(name: str) -> int:
                for i, key in enumerate(preference):
                    if key in name:
                        return i
                return len(preference)

            supported.sort(key=rank)
            return supported
    except Exception as e:
        print(f"Model discovery failed: {e}")

    # Fallback ordering if discovery fails
    return ['gemini-1.5-flash-latest', 'gemini-1.5-pro-latest', 'gemini-1.0-pro', 'gemini-2.5-flash']

def initialize_gemini():
    """Initialize the Gemini AI client with API key from settings."""
    genai.configure(api_key=settings.GEMINI_API_KEY)
    return discover_models()

def generate_trip_plan(destination, duration, activities, companions, start_date, origin_location=None, transportation_mode=None):
    """Generate a personalized trip plan using Gemini AI."""
    model_names = initialize_gemini()
    
    # Format date for display
    from datetime import datetime, timedelta
    start = datetime.strptime(start_date, '%Y-%m-%d')
    end = start + timedelta(days=duration-1)
    end_date = end.strftime('%Y-%m-%d')
    
    # Add travel information to prompt if provided
    travel_info = ""
    if origin_location and transportation_mode:
        travel_info = f"""
        Travel Information:
        - Starting from: {origin_location}
        - Transportation mode: {transportation_mode}
        """
    
    # Create a detailed prompt for Gemini
    prompt = f"""
    Create a personalized {duration}-day trip itinerary for {destination} from {start_date} to {end_date}.
    This is for a {companions} trip focusing on these activities: {activities}.
    
    {travel_info}
    
    Please include:
    1. A brief introduction to {destination} highlighting why it's perfect for this type of trip
    2. A day-by-day itinerary with clear Morning, Afternoon, and Evening sections for each day
    3. At least 3 specific attraction recommendations with brief descriptions
    4. 2-3 restaurant recommendations that match the traveler's interests
    5. 1-2 insider tips that most tourists might not know about
    
    COST ESTIMATION SECTION:
    {f"Detailed travel cost from {origin_location} to {destination} via {transportation_mode}, including:" if origin_location and transportation_mode else ""}
       {f"- Ticket prices for {transportation_mode} (round trip)" if origin_location and transportation_mode else ""}
       {f"- Any additional transportation costs (airport transfers, taxis, etc.)" if origin_location and transportation_mode else ""}
    
    Estimated daily expenses breakdown:
       - Accommodations (options for budget, mid-range, and luxury)
       - Food (average cost per meal and daily total)
       - Activities and attractions (entrance fees, tours, etc.)
       - Local transportation
       - Miscellaneous expenses
    
    Total estimated budget range for the entire trip
    
    Format the response in HTML with the following structure:
    - Use <h1> for the main title
    - Use <h2> for day headers like "Day 1" and section headers
    - Use <h3> for subsections
    - Use <p> for paragraphs
    - Use <ul> or <ol> for lists
    - Each day should have clear Morning, Afternoon, and Evening sections
    - Format restaurant names in bold
    - Prefix insider tips with "Tip: " for easy identification
    - Include a "Cost Estimation" section with detailed breakdown of expenses
    - Use <div class="cost-estimation"> to wrap the cost estimation section
    
    IMPORTANT: Make sure the content is detailed, specific to {destination}, and matches the travel preferences.
    If origin location and transportation mode are provided, include realistic cost estimations for travel between {origin_location} and {destination}.
    """
    
    def call_api(m):
        try:
            return m.generate_content(prompt).text
        except Exception as e:
            print(f"Error calling Gemini API: {str(e)}")
            raise
    
    for model_name in model_names:
        try:
            m = genai.GenerativeModel(model_name)
        except Exception as e:
            print(f"Skipping model {model_name}: {str(e)}")
            continue
        attempts = 0
        backoff = 2
        while attempts < 3:
            with ThreadPoolExecutor() as executor:
                try:
                    future = executor.submit(call_api, m)
                    return future.result(timeout=90)
                except TimeoutError:
                    attempts += 1
                    if attempts >= 3:
                        print("Gemini API call timed out after 90 seconds")
                        break
                    time.sleep(backoff)
                    backoff *= 2
                except Exception as e:
                    msg = str(e).lower()
                    attempts += 1
                    if '404' in msg or 'not found' in msg or 'not supported' in msg:
                        print(f"Model not supported: {model_name}")
                        break
                    if attempts >= 3:
                        print(f"Error in generate_trip_plan with model {model_name}: {str(e)}")
                        break
                    time.sleep(backoff)
                    backoff *= 2
    raise Exception("All AI model attempts failed")