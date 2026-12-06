import math
import numpy

rng = numpy.random.default_rng()
count = 100
learningRate = 0.5
weight = 0
bias = 0

def sigmoid(x):
    return 1/(1+(math.e**(-x)))

def neuronCalc(input, w, b):
    neuron = (input * w) + b
    return sigmoid(neuron)

def lossCalc(check, output):
    return (check - output)**2

def dL_dwCalc(A, N, x):
    return -2 * (A-N) * N * (1-N) * x

def dL_dbCalc(A, N):
    return -2 * (A-N) * N * (1-N)



allData = rng.random(size = count)
rng.shuffle(allData)

cutoff = 4*count//5
trainingData = allData[:cutoff]
testingData = allData[cutoff:]

ansTrainingData = (trainingData > 0.5).astype(int)
ansTestingData = (testingData > 0.5).astype(int)


for i in range(0, cutoff):
    input = trainingData[i]
    neuron = neuronCalc(input, weight, bias)
    answer = ansTrainingData[i]

    # Work out dL/dw
    dL_dw = dL_dwCalc(answer, neuron, input)

    # Work out dL_db
    dL_db = dL_dbCalc(answer, neuron)

    weight = weight + (learningRate * -dL_dw)
    bias = bias + (learningRate * -dL_db)

testResults = neuronCalc(testingData, weight, bias)
scoreArray = 1-(abs(ansTestingData-testResults))
sum = 0
score = 0
for i in scoreArray:
    sum = sum + i
score = (sum/len(testResults))*100

print(testingData)
print(testResults)
print(score)