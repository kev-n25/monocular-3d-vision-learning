import numpy as np
x = np.array([1,2,3,4,5],[2,3,4,5,6])
y_actual = np.array([35,45,55,65,75])

print(x)
print(y_actual)

print("Shape: ", x.shape)
print("Dimensions: ", x.ndim)
print("First Element: ", x[0])
print("Slice: ", x[1:4])

print(x*2)