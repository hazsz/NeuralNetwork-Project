import math
import numpy

rng = numpy.random.default_rng()
numOfPoints = 20000
networkStructure = [2, 80, 1]
learningRate = -0.4
batchSize = 4

weights = []
biases = []
i = 0
while i + 1 < len(networkStructure):
    weights.append(rng.uniform(-1, 1, (networkStructure[i+1], networkStructure[i])))
    biases.append(numpy.zeros((networkStructure[i+1], 1)))
    i = i + 1

def sigmoid(x):
    return 1/(1+(math.e**(-x)))

def neuronsCalc(inputs, weights, bias):
    return sigmoid((weights @ inputs) + bias)

def lossCalc(check, output):
    return (check - output)**2

# Compute all derivative functions
# Format dX_dY_return type

# Don't use (Intermediate differentials)
#---------------------------------------------------------------------------
def dL_dN_Column(A, N):
    return -2 * (A-N)
#---------------------------------------------------------------------------
def dN_da_Column(N):
    return N * (1-N)
#---------------------------------------------------------------------------
def da_dw_Matrix(lastN):
    return lastN.T

def da_db_Column():
    return 1

def da_dlastN_Matrix(w):
    return w

# Do use (Chain these differentials)
#---------------------------------------------------------------------------
def dN_dw_Matrix(N, lastN):
    return dN_da_Column(N) * da_dw_Matrix(lastN)

def dN_db_Column(N):
    return dN_da_Column(N) * da_db_Column()

def dN_dlastN_Matrix(N, w):
    return dN_da_Column(N) * da_dlastN_Matrix(w)
#---------------------------------------------------------------------------
def dL_dw_Matrix(A, N, lastN):
    return dL_dN_Column(A, N) * dN_dw_Matrix(N, lastN)

def dL_db_Column(A, N):
    return dL_dN_Column(A, N) * dN_db_Column(N)

def dL_dlastN_Column(A, N, w):
    return (dN_dlastN_Matrix(N, w).T) @ dL_dN_Column(A, N)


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

i = 0
while i < cutoff:
    n = 0
    dL_dweights = [0] * len(weights)
    dL_dbiases = [0] * len(biases)

    while (n < batchSize) and (i < cutoff):
        x_y = trainingData[:, i:i+1]
        answer = ansTrainingData[i]
        neurons = [x_y]
        t = 1
        while t < len(networkStructure):
            neurons.append(neuronsCalc(neurons[t-1], weights[t-1], biases[t-1]))
            t = t + 1

        # Run Backpropogation
        # Accumalators (reset every batch)
        t = t - 1
        while t > 0:
            if t == len(networkStructure) - 1:
                dL_dweights[-1] += dL_dw_Matrix(answer, neurons[-1], neurons[-2])
                dL_dbiases[-1] += dL_db_Column(answer, neurons[-1])
                dL_dlastN = dL_dlastN_Column(answer, neurons[-1], weights[-1])
            else:
                dL_dweights[t-1] += dN_dw_Matrix(neurons[t], neurons[t-1]) * dL_dlastN
                dL_dbiases[t-1] += dN_db_Column(neurons[t]) * dL_dlastN
                dL_dlastN = (dN_dlastN_Matrix(neurons[t], weights[t-1]).T) @ dL_dlastN
            t = t - 1

        n = n + 1
        i = i + 1

    # Change all weights and biases
    for a in range(len(weights)):
        weights[a] = weights[a] + (learningRate * (dL_dweights[a]/n))
        biases[a] = biases[a] + (learningRate * (dL_dbiases[a]/n))

# Test

i = 0
neurons = [testingData]
while i < len(networkStructure)-1:
    neurons.append(neuronsCalc(neurons[i], weights[i], biases[i]))
    i = i + 1
networkAnswers = neurons[-1]
scoreArray = 1 - abs(ansTestingData - networkAnswers)
sum = 0
score = 0
score = numpy.mean(scoreArray) * 100

print(ansTestingData)
print(networkAnswers)
print(score)