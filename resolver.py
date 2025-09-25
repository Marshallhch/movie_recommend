import pandas as pd

item_fname = 'data/movie_final.csv'

# 랜덤 10개 호출
def random_items():
  movie_df = pd.read_csv(item_fname)
  movie_df = movie_df.fillna("") # 공백을 채워준다
  result_items = movie_df.sample(n=10).to_dict('records')
  return result_items

# 제목으로 검색
def search_by_title(title):
  movie_df = pd.read_csv(item_fname)
  movie_df = movie_df.fillna("")
  result_items = movie_df[movie_df['title'].apply(lambda x: title in x.lower())].to_dict('records')
  return result_items

# 장르별 검색
def genres_items(genre):
  movie_df = pd.read_csv(item_fname)
  movie_df = movie_df.fillna("")
  genre_df = movie_df[movie_df['genres'].apply(lambda x: genre in x.lower())]
  result_items = genre_df.sample(n=5).to_dict('records')
  return result_items