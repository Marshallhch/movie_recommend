import pandas as pd
import numpy as np

from scipy.sparse import coo_matrix
from implicit.als import AlternatingLeastSquares # 협업 필터링 알고리즘 중 ALS 사용 모듈

# Python에서 실행되는 과학 계산 라이브러리들이 사용하는 다중 스레드(multithreading)를 제어하기 위한 함수 호출
# threadpool_limits(1, "blas")는 blas 라이브러리가 사용할 수 있는 스레드 수를 1로 제한한다는 의미. 이렇게 하면 병렬 처리 대신 단일 스레드로 작업을 처리하게 된다.
# 병렬화된 연산이 오히려 성능을 저하시킬 수 있는 상황에서, 다중 스레드를 제한하여 더 나은 성능을 기대할 수 있다.
import pickle, threadpoolctl

threadpoolctl.threadpool_limits(1, "blas")