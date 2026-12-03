data = [[1,1],[1,0],[0,1],[0,0]]

result = [0,1,1,0]


w11 = .5
w21 = 0
bias1 = 1
w12 = .7
w22 = 0
bias2 = 0
w13 =1
w23 = 1
bias3 = 1
learning = 10
totalError = 0


e = 2.718281828

def h(z):
    return 1/(1+e**(-z))

for j in range(10000):
    totalError = 0
    for i in range(len(data)):
        z1 = w11*data[i][0]+w21*data[i][1]+bias1
        z2 = w12*data[i][0]+w22*data[i][1]+bias2
        h1 = h(z1)
        h2 = h(z2)
        pred = h(w13*h1+w23*h2+bias3)
        error = (result[i]-pred)*(pred)*(1-pred)
        gate1blame = error*w13*h1*(1-h1)
        gate2blame = error*w23*h2*(1-h2)
        w13 += error*h1*learning
        w23 += error*h2*learning
        bias3 += error*learning
        w11 += gate1blame * data[i][0]*learning
        w21 += gate1blame * data[i][1]*learning
        bias1 += gate1blame*learning
        w12 += gate2blame * data[i][0]*learning
        w22 += gate2blame * data[i][1]*learning
        bias2 += gate2blame*learning
        totalError += abs(result[i]-pred)
    print(totalError)
    if abs(totalError/4) <0.01:
        break


final_pred = []

for i in range(len(data)):
        z1 = w11*data[i][0]+w21*data[i][1]+bias1
        z2 = w12*data[i][0]+w22*data[i][1]+bias2
        h1 = h(z1)
        h2 = h(z2)
        pred = h(w13*h1+w23*h2+bias3)
        if pred>0.5:
            pred = 1
        else:
            pred = 0
        final_pred.append(pred)
print(final_pred)
