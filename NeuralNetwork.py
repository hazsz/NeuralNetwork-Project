import math
import numpy

rng = numpy.random.default_rng()
count = 100
learningRate = 0.5
h = 0.01
weight = 0
bias = 0
testResults = []

def sigmoid(x):
    return 1/(1+(math.e**(-x)))

def neuronCalc(input, w, b):
    neuron = (input * w) + b
    return sigmoid(neuron)

def lossCalc(check, output):
    return (check - output)**2



allData = rng.random(size = count)
rng.shuffle(allData)

cutoff = 4*count//5
trainingData = allData[:cutoff]
testingData = allData[cutoff:]

ansTrainingData = (trainingData > 0.5).astype(int)
ansTestingData = (testingData > 0.5).astype(int)

for i in range(0,cutoff):
    input = trainingData[i]
    check = ansTrainingData[i]

    output = neuronCalc(input, weight, bias)
    loss = lossCalc(check, output)

    # Find dL/dw
    weightH = weight + h
    outputH = neuronCalc(input, weightH, bias)
    lossH = lossCalc(check, outputH)
    dL_dw = (lossH - loss)/h

    # Find dL/db
    biasH = bias + h
    outputH = neuronCalc(input, weight, biasH)
    lossH = lossCalc(check, outputH)
    dL_db = (lossH - loss)/h

    weight = weight + (learningRate*(-dL_dw))
    bias = bias + (learningRate*(-dL_db))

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
print(weight)
print(bias)

