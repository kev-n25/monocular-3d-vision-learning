import numpy as np
import matplotlib.pyplot as plt
x=np.array([1,2,3,4,5])
y_actual = np.array([35,45,55,65,75])
w=1
b=1
learning_rate = 0.01
total_loss=0
loss_history = []
for epoch in range(10000):
    y = w*x+b
    gradient_sum = np.sum(x*(y_actual-y))
    error_sum = np.sum(y_actual-y)
    total_loss = np.sum((y_actual - y)**2)
    g_w = ((-2)*(gradient_sum))/len(x)
    g_b = ((-2)*(error_sum))/len(x)
    w -= (learning_rate*g_w)
    b -= (learning_rate*g_b)
    mse = total_loss/len(x)
    loss_history.append(mse)
y_predicted = w*x+b
total_loss = np.sum((y_actual - y_predicted)**2)
mse = total_loss/len(x)
#Actual Line
plt.plot(x,y_actual, label="Actual Data", color="Blue")
#plt.scatter(x,y_actual, label = "A data", color = "Black", marker = "o")
#Predicted Line
plt.plot(x,y_predicted, label="Predicted Data", color = "Red")
plt.xlabel("X")
plt.ylabel("Y")
plt.title("Linear Regression Using Gradient Descent")
plt.legend()
plt.show()

plt.plot(loss_history)
plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.title("Loss curve during gradient descent")
plt.show()

print("Final Error: ", total_loss)
print("Final w: ", w)
print("Final b: ", b)
print("Final MSE: ", mse)