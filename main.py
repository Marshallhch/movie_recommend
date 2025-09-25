from typing import List, Optional
from fastapi import FastAPI, Query
from resolver import random_items, search_by_title, genres_items

app = FastAPI()

@app.get("/")
async def root():
  return {"message": "hello world"}

@app.get('/all/')
async def all_movies():
  result = random_items()
  return {'result': result}

@app.get("/search/{title}")
async def search_movies(title: str):
  result = search_by_title(title)
  return {'result': result}

@app.get("/genres/{genre}")
async def genre_movies(genre: str):
  result = genres_items(genre)
  return {'result': result}