x = [1,2,3,4,5]
y_actual = [35,45,55,65,75]
b = 1
best_b = float("inf")
best_mse = float("inf")
best_w = float("inf")
while b<41:
    w=1
    while w<21:
        total_loss = 0
        for i in range(len(x)):
            y = w*x[i] + b
            loss = (y_actual[i]-y)**2
            total_loss+=loss
        mse = total_loss/len(x)
        print("MSE: ", mse)
        w+=1
        if(mse<best_mse):
            best_mse = mse
            best_w = w-1
            best_b = b
    b+=1
print("Best MSE is '", best_mse, "' at w='",best_w, "' and b='",best_b,"'")
