import pickle
import pandas as pd
from scipy.sparse import coo_matrix

# 1. 아이템 기반 추천

saved_model_fname = 'model/finalized_model.sav'
data_fname = 'data/ratings.csv'
item_fname = 'data/movie_final.csv'
weight = 10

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

# 이 추천 알고리즘은 협업 필터링(Collaborative Filtering) 기반으로 동작하며, 특히 사용자 기반 협업 필터링(User-Based Collaborative Filtering) 방식을 사용. 
# 1번 키(영화 ID)에 대해 4.5의 평점을 입력하면, 해당 사용자와 비슷한 평가 패턴을 가진 다른 사용자들의 정보를 기반으로 추천을 제공.

# 입력 평점 정보 처리:

# 사용자가 특정 아이템(여기서는 영화)에 대해 평점을 입력하면, 그 평점이 input_rating_dict로 전달. 
# 예를 들어, input_rating_dict = {1: 4.5, 2: 3.0}는 사용자가 영화 ID 1에 대해 4.5점을, 영화 ID 2에 대해 3.0점을 줬다는 것을 의미.

# 유사 사용자 찾기:

# 1. calculate_user_based() 함수는 사전에 학습된 추천 모델을 사용하여, 사용자가 입력한 평점 데이터를 기반으로 유사한 사용자들을 검색. 
# 이 유사도는 사용자가 특정 영화에 대해 비슷한 평가를 한 다른 사용자들과의 유사성(코사인 유사도, 피어슨 상관계수 등)을 계산.
# user_items에는 현재 사용자의 평점 정보가 들어가고, 이 정보를 바탕으로 유사한 사용자들이 계산.

def calculate_user_based(user_items, items):
  """
  Args:
    user_items: 사용자가 평가한 아이템 정보를 포함하는 희소 행렬
    items: 아이템 아이디를 키로 가지는 딕셔너리 예) {1: '영화1', 2: '영화2'}
  Return:
    list: 추천된 아이템 목록
  """
  # 모델 호출
  loaded_model = pickle.load(open(saved_model_fname, 'rb'))

  # loaded_model.recommend() 함수 파라미터:
  # userid=0 : 이 파라미터는 추천을 받을 사용자 ID. userid=0은 현재 추천을 요청하는 사용자가 "가상의 사용자"임을 나타낸다.
  # userid가 0인 경우, 사용자의 정보가 새롭게 주어졌을 때, 그 사용자의 특성을 다시 계산
  # 사용자가 평가한 데이터를 기반으로 해당 사용자를 모델에 추가하는 방식으로 동작

  ### 입력한 평점 -> 사용자 벡터 생성 -> 추천 Top-N

  # user_items : 사용자가 평가한 아이템 정보를 포함하는 희소 행렬
  # user_items 행렬에서 사용자가 평가한 아이템의 위치에 해당하는 데이터. 예를 들어, 사용자가 영화 1과 영화 5에 평점을 부여했을 경우, 해당 위치에 사용자의 평점이 기록된 행렬이 전달

  # recalculate_user=True : 사용자의 정보가 새롭게 주어졌을 때, 그 사용자의 특성을 다시 계산할지를 결정
  # 새로운 사용자나 현재까지 모델에 포함되지 않은 사용자에게 추천을 제공하기 위해 사용자의 특징 벡터를 새롭게 계산
  # 이 설정은 사용자의 기존 데이터를 학습한 모델에 반영하는 것이 아니라, 주어진 평가 정보(user_items)를 사용하여 그 사용자의 잠재적 특성을 즉시 추정하는 방식
  # 새로 추가된 사용자의 평가 데이터를 기반으로 모델이 해당 사용자의 잠재적 선호도를 추정하고, 이에 기반하여 추천을 생성
  recs = loaded_model.recommend(userid=0, user_items=user_items, N=3, recalculate_user=True)
  return [str(items[r]) for r in recs[0]]

# 사용자-아이템 행렬 구성:

# 2. build_matrix_input() 함수는 입력된 평점을 기반으로 사용자-아이템 행렬을 리턴. 
# 이 행렬은 희소 행렬로, 사용자가 평가한 아이템의 위치에 그 평점이 들어가고, 다른 위치는 0으로 채워짐.
# 이 과정에서 coo_matrix로 희소 행렬을 생성하여 사용자의 평가 정보를 벡터 형태로 변환.

def build_matrix_input(input_rating_dict, items):
  """
  Args:
    input_rating_dict: 입력된 평점을 포함하는 딕셔너리 {1: 4.0, 5: 3.5}
    items: 아이템 아이디를 키로 가지는 딕셔너리 {0: 1, 1: 5, 2: 3, ...}
  Return
    사용자-아이템 행렬
  """
  # 모델 호출: 모델의 실제 차원을 사용하기 위해 필요
  model = pickle.load(open(saved_model_fname, 'rb'))

  # 아이템 아이디를 인덱스로 변환하는 딕셔너리
  item_ids = {r: i for i, r in items.items()}

  # input_rating_dict에서 item_ids에 있는 아이템만 필터링
  filtered_ratings = {s: input_rating_dict[s] for s in input_rating_dict if s in item_ids}

  # 필터링된 데이터를 인덱스로 변환하고 가중치를 적용하여 데이터 생성
  # 아이템 아이디를 인덱서로 변환
  mapped_idx = [item_ids[s] for s in filtered_ratings.keys()]
  # 가중치를 적용하여 데이터 생성
  data = [weight * float(x) for x in filtered_ratings.values()]

  # user_items 메트릭스를 생성 - (사용자, 전체 아이템)
  # 사용자는 0으로 고정
  user_ids = [0] * len(mapped_idx)
  shape = (1, model.item_factors.shape[0])

  # 쿠 메트릭스를 생성후 리턴
  result_matrix = coo_matrix((data, (user_ids, mapped_idx)), shape=shape).tocsr()

  return result_matrix

# 추천 계산:

# 유사한 사용자들을 기반으로 추천. 
# 즉, 유사한 사용자들이 평점을 높게 준 영화들을 현재 사용자에게 추천.
# 이 과정에서 loaded_model.recommend() 함수가 사용되며, N개의 추천 영화를 반환. 
# 이 함수는 일반적으로 협업 필터링 알고리즘을 기반으로 학습된 모델을 사용하여, 사용자가 아직 평가하지 않은 아이템들 중에서 유사한 사용자들이 선호한 아이템들을 추천.

# 결과 반환:

# 추천된 영화 목록은 아이템(영화) ID로 변환된 후, 다시 movie_df에서 해당 영화의 상세 정보를 조회하여 최종적으로 사용자에게 반환.

# 예시:
# 1번 키(영화 ID 1)에 대한 평점이 4.5인 경우 추천 방식:
# 사용자가 영화 ID 1에 대해 4.5점을 준 경우, 알고리즘은 이 영화를 선호하는 다른 사용자들과의 유사도를 계산.
# 이 영화와 비슷한 취향을 가진 다른 사용자들이 어떤 영화를 높게 평가했는지를 분석하여, 그 영화들을 추천.
# 만약 영화 ID 1을 좋아하는 다른 사용자들이 영화 ID 10과 영화 ID 15에 대해서도 높은 평점을 준 경우, 해당 영화들이 추천 목록에 포함될 가능성이 높음.

def user_based_recommendation(input_rating_dict):
  """
  Args:
    input_rating_dict: 입력된 평점을 포함하는 딕셔너리
  Return:
    dict: 추천된 아이템 목록
  """
  # 입력 파라미터 편집: {"1": 3.5} -> {1: 3.5}
  input_rating_dict = {int(k): v for k, v in input_rating_dict.items()}

  ratings_df = pd.read_csv(data_fname)
  movie_df = pd.read_csv(item_fname)
  ratings_df['userId'] = ratings_df["userId"].astype("category")
  ratings_df['movieId'] = ratings_df["movieId"].astype("category")

  # 모델 학습 형태와 동일한 매핑 방식 적용
  movie_to_idx = dict(zip(ratings_df["movieId"].cat.categories, range(len(ratings_df["movieId"].cat.categories))))

  # items 형태 변경: {index: movieId}
  items = {v: k for k, v in movie_to_idx.items()}

  input_matrix = build_matrix_input(input_rating_dict, items)
  result = calculate_user_based(input_matrix, items)

  # 결과값을 수치형으로 변경
  result = [int(x) for x in result]

  # 추천된 아이템 목록을 영화 데이터프레임(final)에서 조회하여 최종 결과 반환
  result_items = movie_df[movie_df["movieId"].isin(result)].to_dict('records')

  return result_items




# ======= calculate_user_based, build_matrix_input 테스트 =======

# ratings_df = pd.read_csv(data_fname)

# # 데이터 카테고리로 변경
# ratings_df['userId'] = ratings_df["userId"].astype("category")
# ratings_df['movieId'] = ratings_df["movieId"].astype("category")

# # items 생성 = {내부 인덱스: 실제 아이템 아이디}
# items = dict(enumerate(ratings_df["movieId"].cat.categories))

# # print(items[5])

# # 사용자가 입력한 더미 평점
# input_rating_dict = {
#   1: 5,
#   5: 3.5,
#   20: 4
# }

# # 사용자-아이템 벡터 생성
# user_items = build_matrix_input(input_rating_dict, items)
# # print(user_items)

# # 추천 실행
# rec_ids = calculate_user_based(user_items, items)
# print(rec_ids)