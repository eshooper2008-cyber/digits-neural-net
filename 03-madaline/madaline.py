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

ogh1 = 0
ogh2 = 0


swapped = 0 # if 0 swapped h2 if 1 h1 is swapped

for run in range(100):

    for i in range(len(data)):
        h1 = w11*data[i][0]+w21*data[i][1]+bias1
        z1 = abs(h1)
        if h1 >0:
            h1 = 1
        else:
            h1 = 0
        h2 = w12*data[i][0]+w22*data[i][1]+bias2
        z2 = abs(h2)
        if h2 >0:
            h2 = 1
        else:
            h2 = 0
        ogh1 = h1
        ogh2 = h2

        pred = h1*w13+h2*w23+bias3
        if pred >0:
            pred = 1
        else:
            pred = 0
        if pred != result[i]: # first test
            if z1<=z2:
                if h1 == 1:
                    h1=0
                else:
                    h1 = 1
                swapped = 0
            else:
                if h2 ==1:
                    h2 = 0
                else:
                    h2 = 1
                swapped = 1
            pred = h1*w13+h2*w23+bias3
            if pred >0:
                pred = 1
            else:
                pred = 0

            if pred != result[i]:  # second test
                if h2 ==1:         # swap bits
                    h2 = 0
                else:
                    h2 = 1
                if h1 == 1:
                    h1=0
                else:
                    h1 = 1
                pred = h1*w13+h2*w23+bias3
                if pred >0:
                    pred = 1
                else:
                    pred = 0
                if pred != result[i]:# third test
                    if not(swapped):      # need to retrain top model
                        if h1 == 1:
                            h1=0
                        else:
                            h1 = 1
                    else:
                        if h2 ==1:
                            h2 = 0
                        else:
                            h2 = 1
                    h1 = w11*data[i][0]+w21*data[i][1]+bias1
                    if h1 >0:
                        h1 = 1
                    else:
                        h1 = 0
                    h2 = w12*data[i][0]+w22*data[i][1]+bias2
                    if h2 >0:
                        h2 = 1
                    else:
                        h2 = 0
                    pred = h1*w13+h2*w23+bias3
                    w13 += (result[i]-pred)*h1
                    w23 += (result[i]-pred)*h2
                    bias3 += (result[i]-pred)
                else:#second model is wrong
                    if swapped == 0:
                        w12 += (h2-ogh2)*data[i][0]
                        w22 += (h2-ogh2)*data[i][1]
                        bias2 += (h2-ogh2)
                    else:

                        w11 += (h1-ogh1)*data[i][0]
                        w21 += (h1-ogh1)*data[i][1]
                        bias1 += (h1-ogh1)
            else:   # first model was wrong
                if swapped == 0:
                    w12 += (h2-ogh2)*data[i][0]
                    w22 += (h2-ogh2)*data[i][1]
                    bias2 += (h2-ogh2)
                else:

                    w11 += (h1-ogh1)*data[i][0]
                    w21 += (h1-ogh1)*data[i][1]
                    bias1 += (h1-ogh1)
