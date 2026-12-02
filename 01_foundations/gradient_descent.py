x=[1,2,3,4,5]
y_actual = [35,45,55,65,75]
w=1
b=1
learning_rate = 0.01
best_mse = float("inf")
previous_mse = float("inf")
tolerance = 0.000001
for epoch in range(10000000):
    total_loss=0
    gradient_sum = 0
    error_sum = 0
    for i in range(len(x)):
        y = w*x[i]+b
        gradient_sum = gradient_sum +(x[i]*(y_actual[i]-y))
        error_sum = error_sum + (y_actual[i]-y)
        loss = (y_actual[i] - y)**2
        total_loss+=loss
    mse = total_loss/len(x)
    improvement = abs(previous_mse - mse)
    if(improvement < tolerance):
        break
    previous_mse = mse
    if(mse<best_mse):
        best_mse = mse
        best_w = w
        best_b = b
    g_w = ((-2)*(gradient_sum))/len(x)
    g_b = ((-2)*(error_sum))/len(x)
    w -= (learning_rate*g_w)
    b -= (learning_rate*g_b)
print("Converged at epoch: ",epoch)
print("Best MSE : '",best_mse,"' at W: '",best_w,"' and B: '",best_b,"'")

