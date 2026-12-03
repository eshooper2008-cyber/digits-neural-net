import random
from sklearn.datasets import load_digits


digits = load_digits()

# digits.data[0][0] first pixel in first image [0][63] is last
# digits.target[0] label for first 64 pixels [100] is label for 100th


weights = []

bias = []
learning = 0.1
h_vals = []
finalW = []
finalW_under = []
final_bias = []
output = []
final_error = []
under_error = []

e = 2.718281828

def testing():
    test_correct = 0
    for test in range(len(digits.data)-400,len(digits.data)):
            highest = 0
            z_val = 0
            for node in range(len(weights)):
                z_val = 0
                for data in range(len(digits.data[test])):
                    z_val += weights[node][data]*digits.data[test][data]
                h_vals[node] = h(z_val+bias[node])
            for i in range(10):
                z_val = 0
                for j in range(16):
                    z_val += h_vals[j]*finalW[i][j]
                output[i] = h(z_val+final_bias[i])
            for i in range(10):
                if output[i]>output[highest]:
                    highest = i
            for j in range(10):
                if j==digits.target[test]:
                    if j==highest:
                        test_correct += 1
    print(round((test_correct/400)*100))


def h(z):
    return 1/(1+e**(-z))

def setup():
    for i in range(16):
        weights_under = []
        for j in range(64):
            weights_under.append( random.uniform(-0.01,0.01))
        weights.append(weights_under)

    for i in range(16):
        bias.append( random.uniform(-0.01,0.01))
        under_error.append(0)
    for i in range(16):
        h_vals.append(0)
    for i in range(10):
        finalW_under = []
        for j in range(16):
            finalW_under.append(random.uniform(-0.01,0.01))
        finalW.append(finalW_under)
    for i in range(10):
        output.append(0)
        final_bias.append(random.uniform(-0.01,0.01))
        final_error.append(0)


highest = 0
correct = 0
setup()
for i in range(30):
    testing()
    correct = 0
    for trials in range(len(digits.data)-400):
        highest = 0
        z_val = 0
        for node in range(len(weights)):
            z_val = 0
            for data in range(len(digits.data[trials])):
                z_val += weights[node][data]*digits.data[trials][data]
            h_vals[node] = h(z_val+bias[node])
        for i in range(10):
            z_val = 0
            for j in range(16):
                z_val += h_vals[j]*finalW[i][j]
            output[i] = h(z_val+final_bias[i])
        for i in range(10):
            if output[i]>output[highest]:
                highest = i
        for j in range(10):
            if j==digits.target[trials]:
                final_error[j] = (1-output[j])*(output[j])*(1-output[j])
                if j==highest:
                    correct += 1
            else:
                final_error[j] = (0-output[j])*(output[j])*(1-output[j])

        for i in range(16):
            total = 0
            for m in range(10):
                total += final_error[m]*finalW[m][i]
            under_error[i] = total*h_vals[i]*(1-h_vals[i])
        for i in range(len(finalW)):
            for j in range(len(finalW[i])):
                finalW[i][j] += learning*final_error[i]*h_vals[j]
        for i in range(len(final_bias)):
            final_bias[i] += learning*final_error[i]
        for i in range(16):
            for j in range(64):
                weights[i][j] += learning*under_error[i]*digits.data[trials][j]
            bias[i] += learning*under_error[i]
