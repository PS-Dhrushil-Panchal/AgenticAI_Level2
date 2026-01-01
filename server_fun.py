# server_fun.py
from mcp.server.fastmcp import FastMCP
from typing import Optional, Dict, Any, List
import requests, html, urllib3

# Suppress insecure request warnings
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

mcp = FastMCP("FunTools")

HEADERS = {
    "User-Agent": "FastMCP-Agent/1.0 (contact@example.com)"
}

# ---- Weather (Open-Meteo) ----
@mcp.tool()
def get_weather(latitude: float, longitude: float) -> Dict[str, Any]:
    """Current weather at coordinates via Open-Meteo."""
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": "temperature_2m,weather_code,wind_speed_10m",
        "timezone": "auto",
    }
    r = requests.get(url, params=params, headers=HEADERS, timeout=20, verify=False)
    r.raise_for_status()
    return r.json().get("current", {})

# ---- Book recs (Open Library) ----
@mcp.tool()
def book_recs(topic: str, limit: int = 5) -> Dict[str, Any]:
    """Simple book suggestions for a topic via Gutendex (Project Gutenberg)."""
    r = requests.get("https://gutendex.com/books",
                     params={"search": topic}, headers=HEADERS, timeout=20, verify=False)
    r.raise_for_status()
    data = r.json()
    # Gutendex returns 'results' list
    books = data.get("results", [])[:limit]
    picks: List[Dict[str, Any]] = []
    for b in books:
        authors = b.get("authors", [])
        author_name = authors[0]["name"] if authors else "Unknown"
        picks.append({
            "title": b.get("title"),
            "author": author_name,
            "year": "Unknown",  # Gutendex focuses on public domain, year often implicit
            "work": str(b.get("id")),
        })
    return {"topic": topic, "results": picks}
# ---- Jokes (JokeAPI) ----
@mcp.tool()
def random_joke() -> Dict[str, Any]:
    """Return a safe, single-line joke."""
    r = requests.get("https://v2.jokeapi.dev/joke/Any?type=single&safe-mode", headers=HEADERS, timeout=20, verify=False)
    r.raise_for_status()
    data = r.json()
    return {"joke": data.get("joke", "No joke found")}

# ---- Dog pic (Dog CEO) ----
@mcp.tool()
def random_dog() -> Dict[str, Any]:
    """Return a random dog image URL."""
    r = requests.get("https://dog.ceo/api/breeds/image/random", headers=HEADERS, timeout=20, verify=False)
    r.raise_for_status()
    return r.json()

# ---- (Optional) Trivia (Open Trivia DB) ----
@mcp.tool()
def trivia() -> Dict[str, Any]:
    """Return one multiple-choice trivia question."""
    r = requests.get("https://opentdb.com/api.php?amount=1&type=multiple", headers=HEADERS, timeout=20, verify=False)
    r.raise_for_status()
    data = r.json().get("results", [])
    if not data: return {"error": "no trivia"}
    q = data[0]
    q["question"] = html.unescape(q["question"])
    q["correct_answer"] = html.unescape(q["correct_answer"])
    q["incorrect_answers"] = [html.unescape(x) for x in q["incorrect_answers"]]
    return q

if __name__ == "__main__":
    mcp.run()  # stdio server
