import math
import numpy

rng = numpy.random.default_rng()
count = 100
weight = 0
bias = 0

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


for i in range(0, cutoff):
    input = trainingData[i]
    neuron = sigmoid(neuronCalc(input, weight, bias))
    