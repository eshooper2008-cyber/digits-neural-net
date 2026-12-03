def NAND(in1,in2):
    weights = [3 ,5 ,-7]
    if in1*weights[0]+in2*weights[1]+weights[2] > 0:
        return 0
    return 1
def OR(in1,in2):
    weights = [1,1,0]
    if in1*weights[0]+in2*weights[1]+weights[2] > 0:
        return 1
    return 0


data = [[1,1],[1,0],[0,1],[0,0]]

result = [0,1,1,0]


weight1 = 1
weight2 = 1
bias = 1

for run in range(10000):

    for i in range(len(data)):
        input1 = OR(data[i][0], data[i][1])
        input2 = NAND(data[i][0], data[i][1])
        prediction = weight1*input1+weight2*input2+bias

        if prediction > 0:
            if result[i] != 1:
                weight1 += (-prediction+result[i])*input1
                weight2 += (-prediction+result[i])*input2
                bias += (-prediction+result[i])
        else:
            if result[i]!= 0:
                weight1 += (-prediction+result[i])*input1
                weight2 += (-prediction+result[i])*input2
                bias += (-prediction+result[i])


print(weight1,weight2,bias)
