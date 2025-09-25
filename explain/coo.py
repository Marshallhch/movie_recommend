import numpy as np
from scipy.sparse import coo_matrix

# COO matrix: 희소 행렬을 표현하는 방식 중 하나
# Coordinate List format을 줄임말

# 일반 행렬의 경우 원소가 0일때도 모든 값을 메모리에 저장하기 때문에 낭비가 심하다
# 이때 0이 아닌 원소만 저장하는 방법 중 하나가 COO 형식이다

# 행렬은 3개의 배열로 나눠서 표현한다
# 1. row: 0이 아닌 값의 행 인덱스
# 2. col: 0이 아닌 값의 열 인덱스
# 3. data: 0이 아닌 실제 값

# A = [
#   [0 0 3],
#   [4 0 0],
#   [0 5 0]
# ]

# A[0, 2] = 3
# A[1, 0] = 4
# A[2, 1] = 5

# row = [0, 1, 2]
# col = [2, 0, 1]
# data = [3, 4, 5]

A = np.array([[0, 0, 3], [4, 0, 0], [0, 5, 0]])
coo = coo_matrix(A)

print('row indices: ', coo.row)
print('column indices: ', coo.col)
print('data: ', coo.data)