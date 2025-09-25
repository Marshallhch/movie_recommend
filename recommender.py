import pickle
import pandas as pd

# 1. 아이템 기반 추천

saved_model_fname = 'model/finalized_model.sav'
data_fname = 'data/ratings.csv'
item_fname = 'data/movie_final.csv'

# 영화 아이디에 대한 추천을 모델로부터 평가
def calculate_item_based(item_id, items):
  loaded_model = pickle.load(open(saved_model_fname, 'rb'))

  # 유사도 검색 함수 적용: itemid - 유사도를 평가할 아이디, N - 반환 개수
  # 유사가도 가장 높은 아이템은 자기 자신이기 때문에 10개 반환 시 +1 추가
  recs = loaded_model.similar_items(itemid=int(item_id), N=11)
  return [str(items[r]) for r in recs[0]]

# 평가된 영화로부터 목록(movie_final)에서 조회하여 추천
def item_based_recommendation(item_id):
  ratings_df = pd.read_csv(data_fname)
  ratings_df["userId"] = ratings_df["userId"].astype("category")
  ratings_df["movieId"] = ratings_df["movieId"].astype("category")
  movie_df = pd.read_csv(item_fname) # final

  # cat.categories : 카테고리의 목록을 반환
  # astype("category")를 사용하여 특정 열을 카테고리형으로 변환할 수 있음
  # enumerate() 함수는 반복 가능한 객체(여기서는 movieId의 카테고리 리스트)에 인덱스를 추가
  # dict() 함수는 키-값 쌍을 딕셔너리로 변환

  # 예시 데이터프레임
  # ratings_df = pd.DataFrame({
  #     'movieId': [100, 200, 100, 300, 200, 100]
  # })
  # ratings_df['movieId'] = ratings_df['movieId'].astype('category')

  # enumerate 사용 예시
  # print(dict(enumerate(ratings_df["movieId"].cat.categories)))

  # 출력 결과
  # {0: 100, 1: 200, 2: 300}

  items = dict(enumerate(ratings_df["movieId"].cat.categories))

  try:
    # cat.categories.get_loc() : 카테고리의 위치를 반환
    # item_id를 int로 변환하여 get_loc() 함수에 전달
    # get_loc() 함수는 해당 아이템의 위치를 반환
    parsed_id = ratings_df["movieId"].cat.categories.get_loc(int(item_id))
    result = calculate_item_based(parsed_id, items)
  except KeyError as e:
    result = []
  
  # result 리스트 내의 값과 item_id의 타입이 다를 수 있으므로, 조건문에서 타입을 맞춘 후 비교
  # 즉, int(x) 가 아닌 x로 비교하면 item_id와 같은 아이템이 추천 결과에 포함될 수 있음
  result = [int(x) for x in result if int(x) != int(item_id)]

  # isin(result)는 result 리스트에 포함된 영화 ID들만 선택하는 필터링 조건. 즉, result에 포함된 영화 ID가 movies_df의 movieId 열에 있는지 여부를 확인하고, 일치하는 행만 필터링.
  result_items = movie_df[movie_df["movieId"].isin(result)]
  result_items = result_items.fillna("") # NaN 값을 빈 문자열로 채움
  return result_items.to_dict('records')

  # 데이터를 이용해 행렬 위치를 반환

# 2. 사용자 기반 추천