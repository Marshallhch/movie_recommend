import pandas as pd
import numpy as np

from scipy.sparse import coo_matrix
from implicit.als import AlternatingLeastSquares # 협업 필터링 알고리즘 중 ALS 사용 모듈

# Python에서 실행되는 과학 계산 라이브러리들이 사용하는 다중 스레드(multithreading)를 제어하기 위한 함수 호출
# threadpool_limits(1, "blas")는 blas 라이브러리가 사용할 수 있는 스레드 수를 1로 제한한다는 의미. 이렇게 하면 병렬 처리 대신 단일 스레드로 작업을 처리하게 된다.
# 병렬화된 연산이 오히려 성능을 저하시킬 수 있는 상황에서, 다중 스레드를 제한하여 더 나은 성능을 기대할 수 있다.
import pickle, threadpoolctl

threadpoolctl.threadpool_limits(1, "blas")

# sav 파일은 데이터 저장용 이진 파일 포멧이다.
# 행과 열 등의 데이터 구조를 주로 저장하며, 내부 구조에는 데이터값(숫자, 문자 등), 변수 정보(변수 이름, 라벨, 타입 등), 메타 데이터(결측치 코드, 측정 단위, 값 라벨 등)가 포함된다.
saved_model_fname = 'model/finalized_model.sav'
data_fname = 'data/ratings.csv'
item_fname = 'data/movie_final.csv'
weight = 10 # 사용자 평점을 가중치로 사용하여 모델 학습

#####################################
# 평점이 높을수록 신뢰도(중요도)가 큰 관측치로 취급된다(ALS 관심/선호 강도)
# 높은 평점으로 함께 소비된(같은 유저가 시청한) 아이템의 잠재벡터가 서로 더 가깝게 학습된다.
# 유사도에 높은 영향을 주는 요인
# - 높은 평점/동일 시청자 시청 이력이 많은 쌍
#####################################

def model_train():
  ratings_df = pd.read_csv(data_fname)

  ratings_df["userId"] = ratings_df["userId"].astype('category')
  ratings_df["movieId"] = ratings_df["movieId"].astype('category')

  # 희소 값(coo_matrix) 형식으로 데이터 변환
  # implicit 라이브러리에서는 (user, item) 순서로 매트릭스를 구성해야 함
  rating_matrix = coo_matrix(
    (ratings_df["rating"].astype(np.float32),
    (
      ratings_df["userId"].cat.codes.copy(),
      ratings_df["movieId"].cat.codes.copy(),
    ),)
  )

  # userid와 movieid를 category 형태로 변환
  # 어떤 유저가 어떤 영화에 얼마의 평점을 주었는지 행렬 형태로 표현해 주는 함수
  # coo.txt 참조

  # factors : 숫자가 클수록 기존 데이터에 대한 정확도는 높아지지만, 과적합의 위험이 있음. 이 경우 결과는 정확하지만, 새로운 데이터에 대한 예측력은 떨어질 수 있음.
  # 과적합 참조 : https://kimmaadata.tistory.com/31

  # regularization : 과적합을 방지하기 위한 정규화 항. 값이 클수록 정규화가 강해지고, 과적합이 줄어듦. 하지만, 값이 너무 크면 정확도가 떨어질 수 있음.

  # dtype : 데이터 타입. 기본값은 np.float64
  # float64로 설정하면 정확도가 높아지지만, 메모리 사용량이 늘어남.

  # iterations : 반복 횟수. 값이 클수록 정확도는 높아지지만, 시간이 오래 걸림.
  als_model = AlternatingLeastSquares(factors=50, regularization=0.01, iterations=50, dtype=np.float64)

  # csr_matrix 형식으로 변환
  # coo matrix는 row, col, value 3 쌍만 지정되어 생성이 쉽고 직관적이다. 하지만 행 단위로 처리 시 훈련할 때마다 매번 스캔해야 한다.
  # 또한 coo는 같은 좌표를 여러번 허용한다. 이에 반해 csr은 자동으로 합쳐지는 처리가 된다.
  # csr은 이 외에도 행 단위 연산이 최적화 되어 있고 행렬-벡터 곱, 행렬-행렬 곱이 효율적이다.
  rating_matrix_csr = rating_matrix.tocsr()

  # 모델 학습
  als_model.fit(weight * rating_matrix_csr)

  # 모델 추출
  pickle.dump(als_model, open(saved_model_fname, 'wb'))

  print("="*50)
  print("모델 학습 완료!")
  print(f"모델 저장 위치: {saved_model_fname}")
  print(f"Item factors shape: {als_model.item_factors.shape}")
  print(f"User factors shape: {als_model.user_factors.shape}")
  print(f"학습된 아이템 수: {als_model.item_factors.shape[0]}")
  print(f"학습된 사용자 수: {als_model.user_factors.shape[0]}")
  print(f"Factor 차원: {als_model.item_factors.shape[1]}")
  print("="*50)

  return als_model

if __name__ == "__main__":
  model_train()