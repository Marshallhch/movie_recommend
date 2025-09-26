from typing import List, Optional
from fastapi import FastAPI, Query
from resolver import random_items, search_by_title, genres_items
from recommender import item_based_recommendation, user_based_recommendation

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

@app.get("/item-based/{item_id}")
async def item_based(item_id: str):
  result = item_based_recommendation(item_id)
  return {"result": result}

@app.get("/user-based/")
async def user_based(params: Optional[List[str]] = Query(None)): # 예) ["1:3.5", "2:4.0"]
  # {1:3.5, 2:4.0}
  input_rating_dict = dict((int(x.split(":")[0]), float(x.split(":")[1])) for x in params)
  result = user_based_recommendation(input_rating_dict)
  return {"result": result}