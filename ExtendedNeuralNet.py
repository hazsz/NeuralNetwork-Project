import math
import numpy

rng = numpy.random.default_rng()
numOfPoints = 20000
numOfNeurons = 80
learningRate = -0.5
batchSize = 4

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
    dL_dL2weights = 0
    dL_dL2bias = 0
    dL_dL1weights = 0
    dL_dL1bias = 0

    while (n < batchSize) and (i < cutoff):
        x_y = trainingData[:, i:i+1]
        answer = ansTrainingData[i]
        L1neurons = neuronsCalc(x_y, L1weights, L1bias)
        output = neuronsCalc(L1neurons, L2weights, L2bias)

        # Accumalators (reset every batch)
        # Work out dL/dw for L2 weights
        dL_dL2weights += dL_dw_Matrix(answer, output, L1neurons)

        # Work out dL/db for last bias
        dL_dL2bias += dL_db_Column(answer, output)

        # Work out dL/d(N-1) so we know what to change previous neuron weights and biases by
        dL_dLastN = dL_dlastN_Column(answer, output, L2weights)

        # Work out dL/dw for L1 weights
        dL_dL1weights +=  (dN_dw_Matrix(L1neurons, x_y) * dL_dLastN)

        # Work out dL/db for L1 biases
        dL_dL1bias += (dN_db_Column(L1neurons) * dL_dLastN)

        n = n + 1
        i = i + 1

    # Change all weights and biases
    L1weights = L1weights + (learningRate * (dL_dL1weights/n))
    L1bias = L1bias + (learningRate * (dL_dL1bias/n))
    L2weights = L2weights + (learningRate * (dL_dL2weights/n))
    L2bias = L2bias + (learningRate * (dL_dL2bias/n))

# Test

networkAnswers = neuronsCalc(neuronsCalc(testingData, L1weights, L1bias), L2weights, L2bias)
scoreArray = 1 - abs(ansTestingData - networkAnswers)
sum = 0
score = 0
score = numpy.mean(scoreArray) * 100

print(ansTestingData)
print(networkAnswers)
print(score)