import math
import numpy

rng = numpy.random.default_rng()
numOfPoints = 100000
numOfNeurons = 5
learningRate = -0.3

L1weights = rng.uniform(-1, 1, (numOfNeurons, 2))
L2weights = rng.uniform(-1, 1, (1, numOfNeurons))
L1bias = numpy.zeros((numOfNeurons, 1))
L2bias = 0

def sigmoid(x):
    return 1/(1+(math.e**(-x)))

def neuronsCalc(inputs, weights, bias):
    return sigmoid((weights @ inputs) + bias)

def lossCalc(check, output):
    return (check - output)**2

def dL_dwRow(A, N, x):
    return ((-2 * (A-N) * N * (1-N)) * x).T

def dL_dbCalc(A, N):
    return -2 * (A-N) * N * (1-N)

def dL_dlastN_Column(A, N, w):
    return (-2 * (A-N) * N * (1-N)) * (w.T)

def dN_dw_Matrix(dL_dlastN, N, x):
    return dL_dlastN * N * (1-N) @ (x.T)

def dN_db_Column(dL_dlastN, N):
    return dL_dlastN * N * (1-N)

allData = rng.uniform(-5, 5, (2,numOfPoints))
Xs = allData[0, :]
Ys = allData[1, :]
answers = (((Xs**2)+(Ys**2)) <= 16).astype(int)

cutoff = 4*numOfPoints//5
trainingData = allData[:,:cutoff]
testingData = allData[:,cutoff:]
ansTrainingData = answers[:cutoff]
ansTestingData = answers[cutoff:]

# Train

for i in range(cutoff):
    x_y = trainingData[:, i:i+1]
    answer = ansTrainingData[i]
    L1neurons = neuronsCalc(x_y, L1weights, L1bias)
    output = neuronsCalc(L1neurons, L2weights, L2bias)

    # Work out dL/dw for L2 weights
    dL_dL2weights = dL_dwRow(answer, output, L1neurons)

    # Work out dL/db for last bias
    dL_dL2bias = dL_dbCalc(answer, output)

    # Work out dL/d(N-1) so we know what to change previous neuron weights and biases by
    dL_dLastN = dL_dlastN_Column(answer, output, L2weights)

    # Work out dL/dw for L1 weights
    dL_dL1weights =  dN_dw_Matrix(dL_dLastN, L1neurons, x_y)

    # Work out dL/db for L1 biases
    dL_dL1bias = dN_db_Column(dL_dLastN, L1neurons)

    # Change all weights and biases
    L1weights = L1weights + (learningRate * dL_dL1weights)
    L1bias = L1bias + (learningRate * dL_dL1bias)
    L2weights = L2weights + (learningRate * dL_dL2weights)
    L2bias = L2bias + (learningRate * dL_dL2bias)

# Test

networkAnswers = neuronsCalc(neuronsCalc(testingData, L1weights, L1bias), L2weights, L2bias)
scoreArray = 1 - abs(ansTestingData - networkAnswers)
sum = 0
score = 0
score = numpy.mean(scoreArray) * 100

print(ansTestingData)
print(networkAnswers)
print(score)