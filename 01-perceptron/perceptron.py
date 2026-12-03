data = [[1,1],[1,0],[0,1],[0,0]]

result = [1,0,0,0]


weight1 = 1
weight2 = 1
bias = 1

for run in range(100):

    for i in range(len(data)):
        input1 = data[i][0]
        input2 = data[i][1]
        prediction = input1+input2+bias

        if prediction > 0:
            if result[i] != 1:
                weight1 += (prediction-result[i])*input1
                weight2 += (prediction-result[i])*input2
                bias += (prediction-result[i])

print(weight1,weight2,bias)
